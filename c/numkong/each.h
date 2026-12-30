/**
 *  @file c/numkong/each.h
 *  @author Ash Vardanian
 *  @date October 16, 2024
 *  @brief SIMD-accelerated elementwise arithmetic.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  Contains following element-wise operations:
 *
 *  - Scale (Multiply) with shift: result[i] = α · a[i] + β
 *  - Sum (Add): result[i] = a[i] + b[i]
 *  - Blend: result[i] = α · a[i] + β · b[i]
 *  - FMA (Fused Multiply-Add): result[i] = α · a[i] · b[i] + β · c[i]
 *
 *  And the row-wise operations of neural networks:
 *
 *  - SwiGLU and grouped RMSNorm, with their gradients
 *  - RMSCast, the RMSNorm of dot products back into the type they multiplied
 *  - Softmax cross-entropy with its gradient
 *
 *  Beyond their obvious usecases, those can be reused for vector-scalar math and other operations:
 *
 *  - Scale with β = 0 for a pure multiply.
 *  - Sum is equivalent to WSum with α = β = 1.
 *  - Average is WSum with α = β = 0.5.
 *  - Elementwise multiply is FMA with β = 0.
 *
 *  For dtypes:
 *
 *  - f64c: 64-bit complex × 64-bit complex scales
 *  - f32c: 32-bit complex × 32-bit complex scales
 *  - f64: 64-bit IEEE floating point × 64-bit scales
 *  - f32: 32-bit IEEE floating point × 32-bit scales
 *  - f16: 16-bit IEEE floating point × 32-bit scales
 *  - bf16: 16-bit brain floating point × 32-bit scales
 *  - e4m3: 8-bit e4m3 floating point × 32-bit scales
 *  - e5m2: 8-bit e5m2 floating point × 32-bit scales
 *  - e2m3: 8-bit e2m3 floating point (MX) × 32-bit scales
 *  - e3m2: 8-bit e3m2 floating point (MX) × 32-bit scales
 *  - i8/u8: 8-bit integers × 32-bit scales
 *  - i16/u16: 16-bit integers × 32-bit scales
 *  - i32/u32: 32-bit integers × 64-bit scales
 *  - i64/u64: 64-bit integers × 64-bit scales
 *  - block-scaled NVFP4 and the MX formats, as RMSCast outputs
 *
 *  For hardware architectures:
 *
 *  - Arm: NEON, NEON+F16, NEON+FHM, NEON+BF16
 *  - x86: Haswell, Skylake, Ice Lake, Genoa, Sapphire Rapids
 *  - RISC-V: RVV
 *  - WASM: V128, V128Relaxed
 *  - NVIDIA: the CUDA baseline on every device, Ampere, Ada
 *  - AMD: the ROCm baseline on every device
 *  - Apple: the Metal baseline on every device
 *
 *  @section each_numerical_stability Numerical Stability
 *
 *  Integer sum is elementwise a[i]+b[i], clamped to the type's range. Serial widens to i64 and
 *  clamps on store, while NEON uses hardware saturating adds, SQADD/UQADD. An f16/bf16/FP8 sum is
 *  promoted to f32, added, and truncated back, so double rounding is possible. Scale/blend/fma use
 *  float alpha/beta arithmetic, round to nearest with ties to even, then clamp. f32/f64 operations
 *  are native precision with no widening.
 *
 *  @section each_x86_instructions Relevant x86 Instructions
 *
 *  FP16 conversions, VCVTPH2PS/VCVTPS2PH, serve f16 scale/sum/blend/fma operations, converting to
 *  f32 for arithmetic and back. The 6-7 cycle latency is amortized over vector-width elements.
 *  Saturating integer adds, VPADDSW/VPADDUSW, protect i16/u16 sums from overflow without branching.
 *  FMA, VFMADD231PS, is the workhorse for scale (alpha*x+beta) and blend (alpha*a+beta*b).
 *
 *  @verbatim
 *  Intrinsic               Instruction                  Icelake      Genoa
 *  _mm512_cvtph_ps         VCVTPH2PS (ZMM, YMM)         7cy @ p0+p5  6cy @ p12+p23
 *  _mm512_cvtps_ph         VCVTPS2PH (YMM, ZMM, I8)     7cy @ p0+p5  7cy @ p12+p23
 *  _mm256_adds_epi16       VPADDSW (YMM, YMM, YMM)      1cy @ p01    n/a
 *  _mm256_adds_epu16       VPADDUSW (YMM, YMM, YMM)     1cy @ p01    n/a
 *  _mm512_fpclass_ps_mask  VFPCLASSPS (K, ZMM, I8)      3cy @ p5     5cy @ p01
 *  _mm256_fmadd_ps         VFMADD231PS (YMM, YMM, YMM)  4cy @ p01    4cy @ p01
 *  @endverbatim
 *
 *  @section each_arm_instructions Relevant ARM NEON/SVE Instructions
 *
 *  On ARM, i8/u8 and f16 scale/blend/fma widen to f32 intermediates, as f16 ones would round where
 *  the serial kernels do not. Saturating adds (SQADD/UQADD) handle integer overflow. FMLA provides
 *  fused multiply-add for floating-point scale/blend/fma.
 *
 *  @verbatim
 *  Intrinsic       Instruction   M1 Firestorm  Graviton 3   Graviton 4
 *  vfmaq_f32       FMLA.S (vec)  4cy @ V0123   4cy @ V0123  4cy @ V0123
 *  vqaddq_s16      SQADD (vec)   3cy @ V0123   2cy @ V0123  2cy @ V0123
 *  vqaddq_u16      UQADD (vec)   3cy @ V0123   2cy @ V0123  2cy @ V0123
 *  vcvtq_f32_s32   SCVTF (vec)   3cy @ V0123   3cy @ V01    3cy @ V01
 *  vcvtnq_s32_f32  FCVTNS (vec)  3cy @ V0123   3cy @ V01    3cy @ V01
 *  @endverbatim
 *
 *  @section each_references References
 *
 *  @see x86 intrinsics: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
 *  @see Arm intrinsics: https://developer.arm.com/architectures/instruction-sets/intrinsics/
 *
 */
#ifndef NUMKONG_EACH_H
#define NUMKONG_EACH_H

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/**
 *  @brief Element-wise scale with shift: result[i] = alpha * a[i] + beta.
 *
 *  @param[in] a The input vector.
 *  @param[in] n The number of elements in the vector.
 *  @param[in] alpha Pointer to the scaling factor (type depends on input precision).
 *  @param[in] beta Pointer to the shift (bias) value (type depends on input precision).
 *  @param[out] result The output vector.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_scale_f64_best(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32_best(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f16_best(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_best(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_bf16_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i8_best(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u8_best(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i16_best(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u16_best(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i32_best(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u32_best(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_best(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_best(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_best(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_best(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_e2m3_best(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_e3m2_best(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_best(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_best(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream);

/**
 *  @brief Element-wise sum: result[i] = a[i] + b[i].
 *
 *  @param[in] a The first input vector.
 *  @param[in] b The second input vector.
 *  @param[in] n The number of elements in the vectors.
 *  @param[out] result The output vector.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_add_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Weighted sum: result[i] = alpha * a[i] + beta * b[i].
 *
 *  @param[in] a The first input vector.
 *  @param[in] b The second input vector.
 *  @param[in] n The number of elements in the vectors.
 *  @param[in] alpha Pointer to the first weight (type depends on input precision).
 *  @param[in] beta Pointer to the second weight (type depends on input precision).
 *  @param[out] result The output vector.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_blend_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Fused multiply-add: result[i] = alpha * a[i] * b[i] + beta * c[i].
 *
 *  @param[in] a The first input vector.
 *  @param[in] b The second input vector.
 *  @param[in] c The third input vector.
 *  @param[in] n The number of elements in the vectors.
 *  @param[in] alpha Pointer to the scaling factor for a[i] * b[i] (type depends
 *      on input precision).
 *  @param[in] beta Pointer to the scaling factor for c[i] (type depends on input precision).
 *  @param[out] result The output vector.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_fma_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Fused SwiGLU: y = silu(gate) × up, with a scale on the gate and on the output.
 *
 *  SiLU is not linear, so FP8 codes need @p gate_scale to reach true values first, while the up and
 *  output scales of FP8 tensors fold into @p output_scale as <tt>up_scale / y_scale</tt>.
 *
 *  @param[in] gate The gate input matrix of shape @p rows by @p columns.
 *  @param[in] up The up input matrix, same shape as @p gate; NULL collapses to plain SiLU.
 *  @param[out] y The output matrix, same shape and dtype as the inputs; may alias @p gate.
 *  @param[in] rows The number of rows in each matrix.
 *  @param[in] columns The number of columns in each matrix.
 *  @param[in] gate_stride The row stride of @p gate in bytes.
 *  @param[in] up_stride The row stride of @p up in bytes.
 *  @param[in] y_stride The row stride of @p y in bytes.
 *  @param[in] gate_scale Multiplies every gate element before the SiLU; 1 for unscaled inputs.
 *  @param[in] output_scale Multiplies every result before the store; 1 for unscaled inputs.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand or stride on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_swiglu_f32_best(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_best(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_best(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_best(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_capability_t capabilities,
                                                 nk_stream_t stream);

/**
 *  @brief Gradients of the fused SwiGLU of @c nk_each_swiglu_f32_best, in F32, from its inputs.
 *
 *  With z = @p gate_scale × @p gate, σ = 1 / (1 + e⁻ᶻ) and t = @p output_scale × @p y_gradient,
 *  @p up_gradient receives t × z × σ and @p gate_gradient receives t × up × @p gate_scale × σ ×
 *  (1 + z × (1 − σ)), where 1 − σ is taken as e⁻ᶻ × σ, so it does not cancel. A NULL @p up is
 *  plain SiLU with a unit up, and leaves @p up_gradient unwritten.
 *
 *  @param[in] gate The gate input matrix of shape @p rows by @p columns.
 *  @param[in] up The up input matrix, same shape as @p gate; NULL for plain SiLU.
 *  @param[in] y_gradient The F32 gradient of the forward's output, same shape as @p gate.
 *  @param[out] gate_gradient The F32 gradient of @p gate, same shape.
 *  @param[out] up_gradient The F32 gradient of @p up, same shape; NULL when @p up is.
 *  @param[in] rows The number of rows in each matrix.
 *  @param[in] columns The number of columns in each matrix.
 *  @param[in] gate_stride The row stride of @p gate in bytes.
 *  @param[in] up_stride The row stride of @p up in bytes.
 *  @param[in] y_gradient_stride The row stride of @p y_gradient in bytes.
 *  @param[in] gate_gradient_stride The row stride of @p gate_gradient in bytes.
 *  @param[in] up_gradient_stride The row stride of @p up_gradient in bytes.
 *  @param[in] gate_scale The gate scale the forward multiplied every gate element by.
 *  @param[in] output_scale The output scale the forward multiplied every result by.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_best(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_best(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_best(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Grouped RMSNorm: y = x × rsqrt(mean(x²) + epsilon) × gamma.
 *
 *  Scaling x leaves y unchanged but for @p epsilon, so FP8 codes need no input scale: pass epsilon
 *  in units of the codes squared, and fold the output scale of FP8 y into @p gamma.
 *
 *  Types narrower than F32 stay in F32 throughout: the sum of squares, its mean, epsilon, the
 *  inverse root and the products with x and gamma, so rows whose squares overflow F32 normalize to
 *  zeros. F32 rows sum their squares and take the inverse root in F64, then multiply in F32 through
 *  a power of two that keeps tiny and huge rows in range.
 *
 *  @param[in] x Input matrix; each row holds @p groups separately normalized @p columns-vectors.
 *  @param[in] gamma Per-column gain, length @p columns, shared by groups and rows; NULL is unit.
 *  @param[out] y Output matrix, same shape and dtype as @p x; may alias @p x for in-place use.
 *  @param[in] rows Number of rows in the input and output matrices.
 *  @param[in] groups Number of independent normalization groups per row.
 *  @param[in] columns Number of columns per group.
 *  @param[in] x_stride Row stride of @p x in bytes; groups pack @p columns apart.
 *  @param[in] y_stride Row stride of @p y in bytes.
 *  @param[in] epsilon Variance epsilon added before the reciprocal square root.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand or stride on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_best(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_best(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_best(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Gradients of the grouped RMSNorm of @c nk_each_rmsnorm_f32_best, in F32, from its input.
 *
 *  With s = rsqrt(mean(x²) + epsilon) per group and g = gamma ⊙ dy for dy = @p y_gradient, the
 *  input's gradient @p x_gradient is s × g − x × s³ × Σ(g × x) / columns, and @p gamma_gradient
 *  receives the sum of dy × x × s over every row and group of the call, overwriting what it held.
 *  Both sums of a group run in F64 for F32 inputs and in F32 otherwise.
 *
 *  Threads that each take 256 rows into a @p gamma_gradient row of their own, then fold those rows
 *  in order with @c nk_each_add_f32_best, hold the same error bound on any thread count.
 *
 *  @param[in] x The forward's input; each row holds @p groups separately normalized vectors.
 *  @param[in] gamma Per-column gain, length @p columns, shared by groups and rows; NULL is unit.
 *  @param[in] y_gradient The F32 gradient of the forward's output, the shape of @p x.
 *  @param[out] x_gradient The F32 gradient of @p x, the shape of @p x.
 *  @param[out] gamma_gradient The F32 gradient of @p gamma over this call's rows, or NULL.
 *  @param[in] rows Number of rows in the matrices.
 *  @param[in] groups Number of independent normalization groups per row.
 *  @param[in] columns Number of columns per group.
 *  @param[in] x_stride Row stride of @p x in bytes; groups pack @p columns apart.
 *  @param[in] y_gradient_stride Row stride of @p y_gradient in bytes.
 *  @param[in] x_gradient_stride Row stride of @p x_gradient in bytes.
 *  @param[in] epsilon The forward's variance epsilon.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_capability_t capabilities,
                                                           nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_best(nk_f16_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_capability_t capabilities,
                                                           nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_best(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                            nk_size_t columns, nk_size_t x_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                            nk_f32_t epsilon, nk_capability_t capabilities,
                                                            nk_stream_t stream);

/**
 *  @brief Grouped RMSNorm of dot products back into the type they multiplied:
 *      y = x × rsqrt(mean(x²) + epsilon) × gamma.
 *
 *  Reads what @c nk_dot_output_dtype names for the output type, F32 for BF16, F16, E4M3, E5M2,
 *  E2M3 and E3M2, F64 for F32, I32 for I8 and U32 for U8, normalizes it like
 *  @c nk_each_rmsnorm_f32_best, and rounds every output like @c nk_cast of that pair, NaN payloads
 *  included, so a GEMM output becomes the next GEMM's input in one pass. Epsilon adds to mean(x²)
 *  of the raw input. Integer outputs are saturate(round_to_nearest_even(x / rms(x) × gamma)), where
 *  gamma carries the output quantization scale, and U8 suits only non-negative activations.
 *
 *  NVFP4 and the MX formats read F32 and take @p y as a reference to their codes and block scales,
 *  encoding every block of a vector like @c nk_cast, so @p columns and @p y_stride, in bytes of
 *  codes, cover whole blocks. NVFP4 reads its positive tensor scale, a null one reading as 1.
 *
 *  F32 inputs stay in F32 throughout, like the RMSNorm of types narrower than F32. F64 inputs stay
 *  in F64, from a sum of squares rescaled where squares leave its range through the products with
 *  gamma, rounding once into F32. I32 and U32 inputs sum in F64 and round their mean square to F32,
 *  where epsilon adds and everything after runs.
 *
 *  @param[in] x Input matrix of the wider type; each row holds @p groups separate vectors.
 *  @param[in] gamma Per-column gain, length @p columns, shared by groups and rows; NULL is unit.
 *  @param[out] y Output matrix, the shape of @p x in the type the kernel names.
 *  @param[in] rows Number of rows in the input and output matrices.
 *  @param[in] groups Number of independent normalization groups per row.
 *  @param[in] columns Number of columns per group.
 *  @param[in] x_stride Row stride of @p x in bytes; groups pack @p columns apart.
 *  @param[in] y_stride Row stride of @p y in bytes.
 *  @param[in] epsilon Variance epsilon added before the reciprocal square root.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k A block-scaled @p columns or @p y_stride covers part of a block.
 *  - @c nk_misaligned_k A misaligned operand or stride on a GPU.
 */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f16_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e2m3_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e3m2_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_best(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_i8_best(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_u8_best(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxint8_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Softmax cross-entropy of each row of logits against its target class, with the gradient.
 *
 *  Each row streams once through chunks of 256 logits, keeping lane-wise running maxima and sums
 *  rescaled once per chunk, for @p log_sum_exp = log Σ exp(logits) and loss = @p log_sum_exp −
 *  logits[target]. The gradient, scale × (softmax(logits) − one_hot(target)) for the scale
 *  @p gradient_scale, is written while the row is still in cache. Targets not below @p classes are
 *  ignored, with a zero loss and a zero gradient row. Rows whose logits are all −∞ give a loss of
 *  +∞, a log-sum-exp of −∞ and a gradient of minus the scale at the target alone, and a NaN logit
 *  makes all three NaN.
 *
 *  @param[in] logits The logits matrix of shape @p rows by @p classes.
 *  @param[in] targets The target class of each row, @p rows of them.
 *  @param[out] losses The loss of each row, @p rows of them, or NULL.
 *  @param[out] log_sum_exp The log-sum-exp of each row, @p rows of them, or NULL.
 *  @param[out] logits_gradient The F32 gradient of @p logits, its shape; may alias F32 @p logits,
 *      or be NULL.
 *  @param[in] rows The number of rows.
 *  @param[in] classes The number of logits in each row.
 *  @param[in] logits_stride The row stride of @p logits in bytes.
 *  @param[in] logits_gradient_stride The row stride of @p logits_gradient in bytes.
 *  @param[in] gradient_scale Multiplies every gradient, like 1 / rows for the mean loss.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_each_crossentropy_f32_best(nk_f32_t const *logits, nk_u32_t const *targets, nk_f32_t *losses,
                                                      nk_f32_t *log_sum_exp, nk_f32_t *logits_gradient, nk_size_t rows,
                                                      nk_size_t classes, nk_size_t logits_stride,
                                                      nk_size_t logits_gradient_stride, nk_f32_t gradient_scale,
                                                      nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_bf16_best(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                       nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                       nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                       nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                       nk_f32_t gradient_scale, nk_capability_t capabilities,
                                                       nk_stream_t stream);

/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_serial(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                 nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32_serial(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f16_serial(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_serial(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i8_serial(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u8_serial(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i16_serial(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u16_serial(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i32_serial(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                 nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u32_serial(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                 nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_serial(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                 nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_serial(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                 nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);

/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f32_serial(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f16_serial(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i8_serial(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u8_serial(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i16_serial(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u16_serial(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i32_serial(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u32_serial(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_i64_serial(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_u64_serial(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                               nk_stream_t stream);

/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                 nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32_serial(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f16_serial(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i8_serial(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u8_serial(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i16_serial(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u16_serial(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i32_serial(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n,
                                                 nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u32_serial(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n,
                                                 nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_i64_serial(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n,
                                                 nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_u64_serial(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n,
                                                 nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                                 nk_stream_t stream);

/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                               nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32_serial(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f16_serial(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_serial(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i8_serial(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u8_serial(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i16_serial(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u16_serial(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i32_serial(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                               nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u32_serial(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                               nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_serial(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                               nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_serial(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                               nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                               nk_stream_t stream);

/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_serial(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_serial(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_serial(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_serial(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_serial(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_serial(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_serial(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_serial(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_stream_t stream);

/** @copydoc nk_each_add_e2m3_best */
NUMKONG_API nk_status_t nk_each_add_e2m3_serial(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_e3m2_best */
NUMKONG_API nk_status_t nk_each_add_e3m2_serial(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_e2m3_best */
NUMKONG_API nk_status_t nk_each_scale_e2m3_serial(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e3m2_best */
NUMKONG_API nk_status_t nk_each_scale_e3m2_serial(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e2m3_best */
NUMKONG_API nk_status_t nk_each_blend_e2m3_serial(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_e3m2_best */
NUMKONG_API nk_status_t nk_each_blend_e3m2_serial(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_fma_e2m3_best */
NUMKONG_API nk_status_t nk_each_fma_e2m3_serial(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_e3m2_best */
NUMKONG_API nk_status_t nk_each_fma_e3m2_serial(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_stream_t stream);

/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_serial(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                  nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_serial(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                  nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                  nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                  nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_serial(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_serial(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_stream_t stream);

#if NUMKONG_TARGET_NEON
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_neon(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_neon(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_neon(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i32_best */
NUMKONG_API nk_status_t nk_each_scale_i32_neon(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u32_best */
NUMKONG_API nk_status_t nk_each_scale_u32_neon(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_neon(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_neon(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);

/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_neon(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_neon(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_neon(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_neon(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i64_best */
NUMKONG_API nk_status_t nk_each_add_i64_neon(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u64_best */
NUMKONG_API nk_status_t nk_each_add_u64_neon(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);

/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_neon(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_neon(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_neon(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i32_best */
NUMKONG_API nk_status_t nk_each_fma_i32_neon(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u32_best */
NUMKONG_API nk_status_t nk_each_fma_u32_neon(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_neon(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_neon(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_neon(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_neon(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_neon(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_neon(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_neon(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_neon(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_stream_t stream);

/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_neon(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_neon(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_neon(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_neon(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_neon(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_neon(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_neon(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_neon(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_stream_t stream);

/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_neon(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_neon(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);

/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_neon(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_f16_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_neon(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_bf16_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_neon(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_e4m3_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_neon(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f16_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_neon(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_bf16_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_neon(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_e4m3_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_neon(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f16_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_neon(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_neon(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);

/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_neon(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_neon(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_e2m3_best */
NUMKONG_API nk_status_t nk_each_add_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_e2m3_best */
NUMKONG_API nk_status_t nk_each_scale_e2m3_neon(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e2m3_best */
NUMKONG_API nk_status_t nk_each_blend_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_e2m3_best */
NUMKONG_API nk_status_t nk_each_fma_e2m3_neon(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e3m2_best */
NUMKONG_API nk_status_t nk_each_add_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_e3m2_best */
NUMKONG_API nk_status_t nk_each_scale_e3m2_neon(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e3m2_best */
NUMKONG_API nk_status_t nk_each_blend_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_e3m2_best */
NUMKONG_API nk_status_t nk_each_fma_e3m2_neon(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_neon(nk_f32_t const *gate, nk_f32_t const *up,
                                                          nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                          nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t gate_stride, nk_size_t up_stride,
                                                          nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                          nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                          nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_neon(nk_f16_t const *gate, nk_f16_t const *up,
                                                          nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                          nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                          nk_size_t gate_stride, nk_size_t up_stride,
                                                          nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                          nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                          nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_neon(nk_bf16_t const *gate, nk_bf16_t const *up,
                                                           nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                           nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                           nk_size_t gate_stride, nk_size_t up_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                           nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                           nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_neon(nk_f32_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_neon(nk_f16_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_neon(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                            nk_size_t columns, nk_size_t x_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                            nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_f32_neon(nk_f32_t const *logits, nk_u32_t const *targets, nk_f32_t *losses,
                                                      nk_f32_t *log_sum_exp, nk_f32_t *logits_gradient, nk_size_t rows,
                                                      nk_size_t classes, nk_size_t logits_stride,
                                                      nk_size_t logits_gradient_stride, nk_f32_t gradient_scale,
                                                      nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_bf16_neon(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                       nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                       nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                       nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                       nk_f32_t gradient_scale, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONFHM
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_neonfhm(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_neonfhm(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_neonfhm(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_neonfhm(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_neonfhm(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e5m2_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONBFDOT
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_neonbfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_neonbfdot(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                     nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_neonbfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                     nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                     nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_neonbfdot(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c,
                                                   nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                   nk_bf16_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONHALF
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_neonhalf(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                                 nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONHALF

#if NUMKONG_TARGET_V128
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_v128(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_v128(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_v128(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_v128(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_stream_t stream);
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_V128RELAXED
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_v128relaxed(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                      nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                      nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                      nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c,
                                                    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                    nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                                    nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_v128relaxed(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                      nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                      nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                      nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c,
                                                    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                    nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_v128relaxed(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                       nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                       nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                       nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c,
                                                     nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                     nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_v128relaxed(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                     nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n,
                                                     nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                                     nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_v128relaxed(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                     nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n,
                                                     nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                                     nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                                   nk_stream_t stream);
#endif // NUMKONG_TARGET_V128RELAXED

/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_serial(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                  nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                  nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                  nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_serial(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                  nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                  nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                  nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_serial(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_serial(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_serial(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_serial(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_serial(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f16_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e2m3_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e3m2_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_serial(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_i8_serial(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                  nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_u8_serial(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                  nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_serial(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                         nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                         nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                         nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                         nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                         nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                         nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                         nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                         nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                         nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                         nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                         nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                         nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxint8_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                      nk_mxint8_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                      nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                      nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_serial(nk_f32_t const *gate, nk_f32_t const *up,
                                                            nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                            nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t gate_stride, nk_size_t up_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                            nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                            nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_serial(nk_f16_t const *gate, nk_f16_t const *up,
                                                            nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
                                                            nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns,
                                                            nk_size_t gate_stride, nk_size_t up_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride,
                                                            nk_size_t up_gradient_stride, nk_f32_t gate_scale,
                                                            nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_serial(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_serial(nk_f32_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                             nk_size_t columns, nk_size_t x_stride,
                                                             nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                             nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_serial(nk_f16_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                             nk_size_t columns, nk_size_t x_stride,
                                                             nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                             nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_serial(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_f32_serial(nk_f32_t const *logits, nk_u32_t const *targets,
                                                        nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                        nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                        nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                        nk_f32_t gradient_scale, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_bf16_serial(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                         nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                         nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                         nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                         nk_f32_t gradient_scale, nk_stream_t stream);

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_haswell(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_haswell(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_haswell(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_haswell(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_haswell(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_haswell(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_haswell(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_haswell(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_haswell(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_haswell(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_haswell(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_haswell(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_haswell(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_haswell(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_haswell(nk_f32_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_haswell(nk_f16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_haswell(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                               nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                               nk_f32_t *gamma_gradient, nk_size_t rows,
                                                               nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                               nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                               nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_f32_haswell(nk_f32_t const *logits, nk_u32_t const *targets,
                                                         nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                         nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                         nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                         nk_f32_t gradient_scale, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_bf16_haswell(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                          nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                          nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                          nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                          nk_f32_t gradient_scale, nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_skylake(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_skylake(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_skylake(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_skylake(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                    nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                    nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_skylake(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_skylake(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_skylake(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_skylake(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_skylake(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_skylake(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_skylake(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_skylake(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_skylake(nk_f32_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_skylake(nk_f16_t const *x, nk_f32_t const *gamma,
                                                              nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                              nk_f32_t *gamma_gradient, nk_size_t rows,
                                                              nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                              nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                              nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_skylake(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                               nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                               nk_f32_t *gamma_gradient, nk_size_t rows,
                                                               nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                               nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                               nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_f32_skylake(nk_f32_t const *logits, nk_u32_t const *targets,
                                                         nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                         nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                         nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                         nk_f32_t gradient_scale, nk_stream_t stream);
/** @copydoc nk_each_crossentropy_f32_best */
NUMKONG_API nk_status_t nk_each_crossentropy_bf16_skylake(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                          nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                          nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                          nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                          nk_f32_t gradient_scale, nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_GENOA
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_genoa(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_genoa(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_gradients_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_genoa(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                             nk_size_t columns, nk_size_t x_stride,
                                                             nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                             nk_f32_t epsilon, nk_stream_t stream);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_haswell(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_haswell(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_haswell(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_haswell(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_haswell(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_haswell(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_haswell(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_haswell(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i32_best */
NUMKONG_API nk_status_t nk_each_scale_i32_haswell(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u32_best */
NUMKONG_API nk_status_t nk_each_scale_u32_haswell(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);

/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_haswell(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_haswell(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_haswell(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_haswell(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                                nk_stream_t stream);

/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                  nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);

/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_haswell(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_haswell(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_i32_best */
NUMKONG_API nk_status_t nk_each_fma_i32_haswell(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_u32_best */
NUMKONG_API nk_status_t nk_each_fma_u32_haswell(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                                nk_stream_t stream);

/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_haswell(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_haswell(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e5m2_t *result, nk_stream_t stream);

/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_haswell(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                   nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_haswell(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                   nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_haswell(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                   nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_haswell(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                   nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_haswell(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c,
                                                 nk_size_t n, nk_f32c_t const *alpha, nk_f32c_t const *beta,
                                                 nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_haswell(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c,
                                                 nk_size_t n, nk_f64c_t const *alpha, nk_f64c_t const *beta,
                                                 nk_f64c_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_skylake(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_skylake(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_skylake(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_skylake(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_skylake(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_skylake(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_skylake(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_skylake(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i32_best */
NUMKONG_API nk_status_t nk_each_scale_i32_skylake(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u32_best */
NUMKONG_API nk_status_t nk_each_scale_u32_skylake(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_skylake(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_skylake(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                                  nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);

/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_skylake(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                                 nk_stream_t stream);

/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                  nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_skylake(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_skylake(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_skylake(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);

/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_skylake(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_skylake(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_skylake(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_skylake(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_skylake(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_i32_best */
NUMKONG_API nk_status_t nk_each_fma_i32_skylake(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_u32_best */
NUMKONG_API nk_status_t nk_each_fma_u32_skylake(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_i64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_skylake(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_u64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_skylake(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                                nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_skylake(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_skylake(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                   nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                   nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_skylake(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_skylake(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c,
                                                 nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                                 nk_e5m2_t *result, nk_stream_t stream);

/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_skylake(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                   nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_skylake(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                   nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                   nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                   nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                   nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c,
                                                 nk_size_t n, nk_f32c_t const *alpha, nk_f32c_t const *beta,
                                                 nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c,
                                                 nk_size_t n, nk_f64c_t const *alpha, nk_f64c_t const *beta,
                                                 nk_f64c_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_icelake(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_icelake(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_icelake(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_icelake(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_icelake(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_icelake(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_i64_best */
NUMKONG_API nk_status_t nk_each_add_i64_icelake(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_add_u64_best */
NUMKONG_API nk_status_t nk_each_add_u64_icelake(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                                nk_stream_t stream);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_SAPPHIRE
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_sapphire(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_sapphire(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                  nk_e4m3_t *result, nk_stream_t stream);
#endif // NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_RVV
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_rvv(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_rvv(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_rvv(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_rvv(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_i64_best */
NUMKONG_API nk_status_t nk_each_add_i64_rvv(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u64_best */
NUMKONG_API nk_status_t nk_each_add_u64_rvv(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                             nk_stream_t stream);

/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_rvv(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_rvv(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_rvv(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_rvv(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_rvv(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                             nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_rvv(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta,
                                             nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_rvv(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_rvv(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i32_best */
NUMKONG_API nk_status_t nk_each_scale_i32_rvv(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u32_best */
NUMKONG_API nk_status_t nk_each_scale_u32_rvv(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_rvv(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_rvv(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_rvv(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_rvv(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);

/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                              nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                             nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                             nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                               nk_stream_t stream);

/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_rvv(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_rvv(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_rvv(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_rvv(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_rvv(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                           nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_rvv(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                           nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                           nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_rvv(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_rvv(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_i32_best */
NUMKONG_API nk_status_t nk_each_fma_i32_rvv(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_u32_best */
NUMKONG_API nk_status_t nk_each_fma_u32_rvv(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_i64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_rvv(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_u64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_rvv(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                            nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_rvv(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_rvv(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_scale_f32c_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_rvv(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                               nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64c_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_rvv(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                               nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32c_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_rvv(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                               nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_f64c_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_rvv(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                               nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_f32c_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_rvv(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                             nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f64c_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_rvv(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                             nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                             nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

/*  GPU kernels take their CPU counterparts' arguments and return without waiting on the device;
 *  every operand is device memory of the vendor their capability names. */
#if NUMKONG_TARGET_CUDA
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_cuda(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_cuda(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_cuda(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_cuda(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_cuda(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_cuda(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e2m3_best */
NUMKONG_API nk_status_t nk_each_add_e2m3_cuda(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e3m2_best */
NUMKONG_API nk_status_t nk_each_add_e3m2_cuda(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_cuda(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_cuda(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_cuda(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_cuda(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_cuda(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_cuda(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i64_best */
NUMKONG_API nk_status_t nk_each_add_i64_cuda(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u64_best */
NUMKONG_API nk_status_t nk_each_add_u64_cuda(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_f32c_best */
NUMKONG_API nk_status_t nk_each_add_f32c_cuda(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f64c_best */
NUMKONG_API nk_status_t nk_each_add_f64c_cuda(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_cuda(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_cuda(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_cuda(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_cuda(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_cuda(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_cuda(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e2m3_best */
NUMKONG_API nk_status_t nk_each_scale_e2m3_cuda(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e3m2_best */
NUMKONG_API nk_status_t nk_each_scale_e3m2_cuda(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_cuda(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_cuda(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_cuda(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_cuda(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i32_best */
NUMKONG_API nk_status_t nk_each_scale_i32_cuda(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u32_best */
NUMKONG_API nk_status_t nk_each_scale_u32_cuda(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_cuda(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_cuda(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32c_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_cuda(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64c_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_cuda(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_cuda(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_cuda(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_cuda(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_cuda(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_cuda(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_cuda(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e2m3_best */
NUMKONG_API nk_status_t nk_each_blend_e2m3_cuda(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e3m2_best */
NUMKONG_API nk_status_t nk_each_blend_e3m2_cuda(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_cuda(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_cuda(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i16_best */
NUMKONG_API nk_status_t nk_each_blend_i16_cuda(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u16_best */
NUMKONG_API nk_status_t nk_each_blend_u16_cuda(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i32_best */
NUMKONG_API nk_status_t nk_each_blend_i32_cuda(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u32_best */
NUMKONG_API nk_status_t nk_each_blend_u32_cuda(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i64_best */
NUMKONG_API nk_status_t nk_each_blend_i64_cuda(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u64_best */
NUMKONG_API nk_status_t nk_each_blend_u64_cuda(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32c_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_cuda(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_f64c_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_cuda(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_cuda(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_cuda(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_cuda(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_cuda(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_cuda(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_cuda(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e2m3_best */
NUMKONG_API nk_status_t nk_each_fma_e2m3_cuda(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e3m2_best */
NUMKONG_API nk_status_t nk_each_fma_e3m2_cuda(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_cuda(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_cuda(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_cuda(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_cuda(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i32_best */
NUMKONG_API nk_status_t nk_each_fma_i32_cuda(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u32_best */
NUMKONG_API nk_status_t nk_each_fma_u32_cuda(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_cuda(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_cuda(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f32c_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_cuda(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f64c_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_cuda(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_cuda(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_f16_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_cuda(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_bf16_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_cuda(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_e4m3_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_cuda(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_cuda(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_cuda(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_cuda(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f16_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e2m3_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e3m2_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_cuda(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_i8_cuda(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_u8_cuda(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_cuda(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_cuda(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_cuda(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_cuda(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxint8_cuda(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_AMPERE
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_ampere(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_ampere(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                  nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_ampere(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                  nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                  nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_ampere(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_bf16_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_ampere(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                   nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                   nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_ampere(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_ampere(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_ADA
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_ada(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_ada(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_ada(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_ada(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_ada(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_ada(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_ada(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_ada(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_swiglu_e4m3_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_ada(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_ada(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                 nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                 nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_ada(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_ada(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
#endif // NUMKONG_TARGET_ADA

#if NUMKONG_TARGET_ROCM
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_rocm(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_rocm(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_rocm(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f64_best */
NUMKONG_API nk_status_t nk_each_add_f64_rocm(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_rocm(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_rocm(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e2m3_best */
NUMKONG_API nk_status_t nk_each_add_e2m3_rocm(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_e3m2_best */
NUMKONG_API nk_status_t nk_each_add_e3m2_rocm(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_rocm(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_rocm(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_rocm(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_rocm(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_rocm(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_rocm(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i64_best */
NUMKONG_API nk_status_t nk_each_add_i64_rocm(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u64_best */
NUMKONG_API nk_status_t nk_each_add_u64_rocm(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_f32c_best */
NUMKONG_API nk_status_t nk_each_add_f32c_rocm(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f64c_best */
NUMKONG_API nk_status_t nk_each_add_f64c_rocm(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_scale_f64_best */
NUMKONG_API nk_status_t nk_each_scale_f64_rocm(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_rocm(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_rocm(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_rocm(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_rocm(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_rocm(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e2m3_best */
NUMKONG_API nk_status_t nk_each_scale_e2m3_rocm(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e3m2_best */
NUMKONG_API nk_status_t nk_each_scale_e3m2_rocm(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_rocm(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_rocm(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_rocm(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_rocm(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i32_best */
NUMKONG_API nk_status_t nk_each_scale_i32_rocm(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u32_best */
NUMKONG_API nk_status_t nk_each_scale_u32_rocm(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i64_best */
NUMKONG_API nk_status_t nk_each_scale_i64_rocm(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u64_best */
NUMKONG_API nk_status_t nk_each_scale_u64_rocm(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32c_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_rocm(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f64c_best */
NUMKONG_API nk_status_t nk_each_scale_f64c_rocm(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f64_best */
NUMKONG_API nk_status_t nk_each_blend_f64_rocm(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_rocm(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_rocm(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_rocm(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_rocm(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_rocm(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e2m3_best */
NUMKONG_API nk_status_t nk_each_blend_e2m3_rocm(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_e3m2_best */
NUMKONG_API nk_status_t nk_each_blend_e3m2_rocm(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_rocm(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_rocm(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i16_best */
NUMKONG_API nk_status_t nk_each_blend_i16_rocm(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u16_best */
NUMKONG_API nk_status_t nk_each_blend_u16_rocm(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i32_best */
NUMKONG_API nk_status_t nk_each_blend_i32_rocm(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u32_best */
NUMKONG_API nk_status_t nk_each_blend_u32_rocm(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i64_best */
NUMKONG_API nk_status_t nk_each_blend_i64_rocm(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u64_best */
NUMKONG_API nk_status_t nk_each_blend_u64_rocm(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32c_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_rocm(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_f64c_best */
NUMKONG_API nk_status_t nk_each_blend_f64c_rocm(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_fma_f64_best */
NUMKONG_API nk_status_t nk_each_fma_f64_rocm(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_rocm(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_rocm(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_rocm(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_rocm(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_rocm(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e2m3_best */
NUMKONG_API nk_status_t nk_each_fma_e2m3_rocm(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_e3m2_best */
NUMKONG_API nk_status_t nk_each_fma_e3m2_rocm(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_rocm(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_rocm(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_rocm(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_rocm(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i32_best */
NUMKONG_API nk_status_t nk_each_fma_i32_rocm(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u32_best */
NUMKONG_API nk_status_t nk_each_fma_u32_rocm(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i64_best */
NUMKONG_API nk_status_t nk_each_fma_i64_rocm(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u64_best */
NUMKONG_API nk_status_t nk_each_fma_u64_rocm(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_f32c_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_rocm(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f64c_best */
NUMKONG_API nk_status_t nk_each_fma_f64c_rocm(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_rocm(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_f16_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_rocm(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_stream_t stream);
/** @copydoc nk_each_swiglu_bf16_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_rocm(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_e4m3_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_rocm(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f32_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_rocm(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_rocm(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f32_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_rocm(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f16_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e2m3_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e3m2_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f32_rocm(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_i8_rocm(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_u8_rocm(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_rocm(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_rocm(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_rocm(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_rocm(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxint8_rocm(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_METAL
/** @copydoc nk_each_add_f32_best */
NUMKONG_API nk_status_t nk_each_add_f32_metal(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f16_best */
NUMKONG_API nk_status_t nk_each_add_f16_metal(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_bf16_best */
NUMKONG_API nk_status_t nk_each_add_bf16_metal(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_e4m3_best */
NUMKONG_API nk_status_t nk_each_add_e4m3_metal(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_e5m2_best */
NUMKONG_API nk_status_t nk_each_add_e5m2_metal(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_e2m3_best */
NUMKONG_API nk_status_t nk_each_add_e2m3_metal(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_e3m2_best */
NUMKONG_API nk_status_t nk_each_add_e3m2_metal(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_add_i8_best */
NUMKONG_API nk_status_t nk_each_add_i8_metal(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_u8_best */
NUMKONG_API nk_status_t nk_each_add_u8_metal(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_add_i16_best */
NUMKONG_API nk_status_t nk_each_add_i16_metal(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_u16_best */
NUMKONG_API nk_status_t nk_each_add_u16_metal(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_i32_best */
NUMKONG_API nk_status_t nk_each_add_i32_metal(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_u32_best */
NUMKONG_API nk_status_t nk_each_add_u32_metal(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_i64_best */
NUMKONG_API nk_status_t nk_each_add_i64_metal(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_u64_best */
NUMKONG_API nk_status_t nk_each_add_u64_metal(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_add_f32c_best */
NUMKONG_API nk_status_t nk_each_add_f32c_metal(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_scale_f32_best */
NUMKONG_API nk_status_t nk_each_scale_f32_metal(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f16_best */
NUMKONG_API nk_status_t nk_each_scale_f16_metal(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_bf16_best */
NUMKONG_API nk_status_t nk_each_scale_bf16_metal(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e4m3_best */
NUMKONG_API nk_status_t nk_each_scale_e4m3_metal(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e5m2_best */
NUMKONG_API nk_status_t nk_each_scale_e5m2_metal(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e2m3_best */
NUMKONG_API nk_status_t nk_each_scale_e2m3_metal(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_e3m2_best */
NUMKONG_API nk_status_t nk_each_scale_e3m2_metal(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i8_best */
NUMKONG_API nk_status_t nk_each_scale_i8_metal(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u8_best */
NUMKONG_API nk_status_t nk_each_scale_u8_metal(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_i16_best */
NUMKONG_API nk_status_t nk_each_scale_i16_metal(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_u16_best */
NUMKONG_API nk_status_t nk_each_scale_u16_metal(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream);
/** @copydoc nk_each_scale_f32c_best */
NUMKONG_API nk_status_t nk_each_scale_f32c_metal(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                 nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_f32_best */
NUMKONG_API nk_status_t nk_each_blend_f32_metal(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_f16_best */
NUMKONG_API nk_status_t nk_each_blend_f16_metal(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_bf16_best */
NUMKONG_API nk_status_t nk_each_blend_bf16_metal(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_e4m3_best */
NUMKONG_API nk_status_t nk_each_blend_e4m3_metal(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_e5m2_best */
NUMKONG_API nk_status_t nk_each_blend_e5m2_metal(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_e2m3_best */
NUMKONG_API nk_status_t nk_each_blend_e2m3_metal(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_e3m2_best */
NUMKONG_API nk_status_t nk_each_blend_e3m2_metal(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_blend_i8_best */
NUMKONG_API nk_status_t nk_each_blend_i8_metal(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_u8_best */
NUMKONG_API nk_status_t nk_each_blend_u8_metal(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream);
/** @copydoc nk_each_blend_i16_best */
NUMKONG_API nk_status_t nk_each_blend_i16_metal(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_u16_best */
NUMKONG_API nk_status_t nk_each_blend_u16_metal(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                                nk_stream_t stream);
/** @copydoc nk_each_blend_f32c_best */
NUMKONG_API nk_status_t nk_each_blend_f32c_metal(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                 nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                 nk_stream_t stream);
/** @copydoc nk_each_fma_f32_best */
NUMKONG_API nk_status_t nk_each_fma_f32_metal(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f16_best */
NUMKONG_API nk_status_t nk_each_fma_f16_metal(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_bf16_best */
NUMKONG_API nk_status_t nk_each_fma_bf16_metal(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_e4m3_best */
NUMKONG_API nk_status_t nk_each_fma_e4m3_metal(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_e5m2_best */
NUMKONG_API nk_status_t nk_each_fma_e5m2_metal(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_e2m3_best */
NUMKONG_API nk_status_t nk_each_fma_e2m3_metal(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_e3m2_best */
NUMKONG_API nk_status_t nk_each_fma_e3m2_metal(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_fma_i8_best */
NUMKONG_API nk_status_t nk_each_fma_i8_metal(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_u8_best */
NUMKONG_API nk_status_t nk_each_fma_u8_metal(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                             nk_stream_t stream);
/** @copydoc nk_each_fma_i16_best */
NUMKONG_API nk_status_t nk_each_fma_i16_metal(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_u16_best */
NUMKONG_API nk_status_t nk_each_fma_u16_metal(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                              nk_stream_t stream);
/** @copydoc nk_each_fma_f32c_best */
NUMKONG_API nk_status_t nk_each_fma_f32c_metal(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                               nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                               nk_stream_t stream);
/** @copydoc nk_each_swiglu_f32_best */
NUMKONG_API nk_status_t nk_each_swiglu_f32_metal(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                 nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                 nk_stream_t stream);
/** @copydoc nk_each_swiglu_f16_best */
NUMKONG_API nk_status_t nk_each_swiglu_f16_metal(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                 nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                 nk_stream_t stream);
/** @copydoc nk_each_swiglu_bf16_best */
NUMKONG_API nk_status_t nk_each_swiglu_bf16_metal(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                  nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                  nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_swiglu_e4m3_best */
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_metal(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                  nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                  nk_f32_t output_scale, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_f16_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_metal(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                  nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_bf16_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_metal(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmsnorm_e4m3_best */
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_metal(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_bf16_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_f16_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                  nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e2m3_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_e3m2_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_i8_metal(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_u8_metal(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream);
/** @copydoc nk_each_rmscast_bf16_best */
NUMKONG_API nk_status_t nk_each_rmscast_mxint8_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_METAL

/** Returns the scalar parameter dtype for elementwise scale/blend/fma operations. */
NUMKONG_INLINE nk_dtype_t nk_each_scale_input_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64c_k: return nk_f64c_k;
    case nk_f32c_k: return nk_f32c_k;
    case nk_f64_k: return nk_f64_k;
    case nk_f32_k: return nk_f32_k;
    case nk_f16_k: return nk_f32_k;
    case nk_bf16_k: return nk_f32_k;
    case nk_i64_k: return nk_f64_k;
    case nk_u64_k: return nk_f64_k;
    case nk_i32_k: return nk_f64_k;
    case nk_u32_k: return nk_f64_k;
    case nk_i16_k: return nk_f32_k;
    case nk_u16_k: return nk_f32_k;
    case nk_i8_k: return nk_f32_k;
    case nk_u8_k: return nk_f32_k;
    case nk_e4m3_k: return nk_f32_k;
    case nk_e5m2_k: return nk_f32_k;
    case nk_e2m3_k: return nk_f32_k;
    case nk_e3m2_k: return nk_f32_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the error bound of elementwise scale, blend and FMA before their results round into
 *  @p dtype, per @c nk_accumulation_error_bound of their coefficients: up to 2 roundings of each
 *  product they sum, and one of the sum. Integers accumulate in those coefficients too, so they
 *  round from anywhere within the same bound. */
NUMKONG_INLINE nk_error_bound_t nk_each_error_bound(nk_dtype_t dtype) {
    nk_f64_t const unit = nk_accumulation_error_bound(nk_each_scale_input_dtype(dtype));
    nk_error_bound_t const bound = {unit, 2 * unit, 0};
    return bound;
}

/** Returns the type RMSNorm and RMSCast reduce in, never compensated: one tier above the narrower
 *  of @p input_dtype and @p output_dtype, a block-scaled one by its elements, F64 when both are at
 *  least 32 bits and F32 otherwise. */
NUMKONG_CONSTEXPR nk_dtype_t nk_each_rmsnorm_reduction_dtype(nk_dtype_t input_dtype, nk_dtype_t output_dtype) {
    nk_size_t const output_bits = nk_dtype_bits(nk_block_scaled_format_of_dtype(output_dtype).element_dtype);
    nk_size_t const narrower_bits = nk_dtype_bits(input_dtype) < output_bits ? nk_dtype_bits(input_dtype) : output_bits;
    return narrower_bits >= 32 ? nk_f64_k : nk_f32_k;
}

/** Returns the RMSNorm and RMSCast error bound relative to each output: @p columns positive squares
 *  sum within @p columns unit roundoffs, halved by the inverse root into eighths of the tier bound,
 *  plus 3 per tier. */
NUMKONG_INLINE nk_error_bound_t nk_each_rmsnorm_error_bound(nk_dtype_t input_dtype, nk_dtype_t output_dtype,
                                                            nk_size_t columns) {
    nk_dtype_t const reduction_dtype = nk_each_rmsnorm_reduction_dtype(input_dtype, output_dtype);
    nk_error_bound_t const bound = {(columns / 8.0 + 3) * nk_accumulation_error_bound(reduction_dtype) +
                                        3 * nk_accumulation_error_bound(nk_each_scale_input_dtype(input_dtype)),
                                    0, 0};
    return bound;
}

/** Returns the error bound of SwiGLU outputs before they round into @p dtype: 5 roundings, through
 *  both descales, the exponent, the division and the product with the up value, each per
 *  @c nk_accumulation_error_bound of the coefficients. */
NUMKONG_INLINE nk_error_bound_t nk_each_swiglu_error_bound(nk_dtype_t dtype) {
    nk_error_bound_t const bound = {5 * nk_accumulation_error_bound(nk_each_scale_input_dtype(dtype)), 0, 0};
    return bound;
}

/** Returns the error bound of the SwiGLU gradients, against the sum of their terms' magnitudes:
 *  10 roundings, each per @c nk_each_error_bound of @p dtype. */
NUMKONG_INLINE nk_f64_t nk_each_swiglu_gradients_error_bound(nk_dtype_t dtype) {
    return 10 * nk_each_error_bound(dtype).relative;
}

/** Returns the error bound of the RMSNorm gradients of @p dtype inputs, against the sum of their
 *  terms' magnitudes: @p columns terms per sum within eighths of the reduction's bound, plus 6, and
 *  4 F32 roundings after. */
NUMKONG_INLINE nk_f64_t nk_each_rmsnorm_gradients_error_bound(nk_dtype_t dtype, nk_size_t columns) {
    return (columns / 8.0 + 6) * nk_accumulation_error_bound(nk_each_rmsnorm_reduction_dtype(dtype, nk_f32_k)) +
           4 * nk_accumulation_error_bound(nk_f32_k);
}

/** Returns the cross-entropy error bound over @p classes logits, which each gradient scales by
 *  1 + |logit − log_sum_exp|: 16 F32 lanes summing the exponentials, plus 8 roundings. */
NUMKONG_INLINE nk_f64_t nk_each_crossentropy_error_bound(nk_size_t classes) {
    return (classes / 16.0 + 8) * nk_accumulation_error_bound(nk_f32_k);
}

/**
 *  @brief Finds the each kernel of @p kind for @p dtype, from the best of @p capabilities.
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
NUMKONG_API nk_status_t nk_each_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/each/serial.h"      // `nk_each_add_f64_serial`
#include "numkong/each/neon.h"        // `nk_each_add_f32_neon`
#include "numkong/each/neonhalf.h"    // `nk_each_add_f16_neonhalf`
#include "numkong/each/neonbfdot.h"   // `nk_each_add_bf16_neonbfdot`
#include "numkong/each/neonfhm.h"     // `nk_each_fma_f16_neonfhm`
#include "numkong/each/sme.h"         // `nk_exp2_split_f32x_sme_`
#include "numkong/each/haswell.h"     // `nk_each_add_f32_haswell`
#include "numkong/each/skylake.h"     // `nk_each_add_f64_skylake`
#include "numkong/each/icelake.h"     // `nk_each_add_i8_icelake`
#include "numkong/each/genoa.h"       // `nk_each_rmsnorm_gradients_bf16_genoa`
#include "numkong/each/sapphire.h"    // `nk_each_add_f16_sapphire`
#include "numkong/each/rvv.h"         // `nk_each_add_f64_rvv`
#include "numkong/each/v128.h"        // `nk_each_add_f32_v128`
#include "numkong/each/v128relaxed.h" // `nk_each_scale_f32_v128relaxed`
#include "numkong/each/cuda.cuh"      // `nk_define_each_scale_entries_simt_`
#include "numkong/each/rocm.cuh"      // `nk_define_each_scale_entries_simt_`
#include "numkong/each/ampere.cuh"    // `nk_define_each_rmsnorm_simt_`
#include "numkong/each/ada.cuh"       // `nk_define_each_rmsnorm_simt_`
#include "numkong/each/metal.h"       // `nk_each_add_f32_metal`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API nk_status_t nk_each_scale_f64_best(nk_f64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_f64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64_best(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_f64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32_best(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32_best(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f32_best(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y), nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(rows),
        nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride), nk_unused_(y_stride),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f32_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_bf16_best(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_bf16_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_best(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_f16_best(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y), nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(rows),
        nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride), nk_unused_(y_stride),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}
NUMKONG_API nk_status_t nk_each_swiglu_bf16_best(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y), nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(rows),
        nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride), nk_unused_(y_stride),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_f16_best(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_best(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_best(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_f16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_best(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_e5m2_best(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e5m2_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_e5m2_best(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_e4m3_best(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e4m3_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_e4m3_best(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_e4m3_best(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                 nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                 nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                 nk_f32_t output_scale, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y), nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(rows),
        nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride), nk_unused_(y_stride),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_best(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_bf16_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f16_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e4m3_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e5m2_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e2m3_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_e3m2_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                  nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                  nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_f32_best(nk_f64_t const *x, nk_f32_t const *gamma, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_i8_best(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_u8_best(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                nk_size_t y_stride, nk_f32_t epsilon, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                       nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                       nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_f32_t epsilon, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmscast_mxint8_best(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y), nk_unused_(rows), nk_unused_(groups), nk_unused_(columns),
        nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_e3m2_best(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e3m2_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_e3m2_best(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_e2m3_best(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_e2m3_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_e2m3_best(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_i64_best(nk_i64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_i64_best(nk_i64_t const *a, nk_i64_t const *b, nk_i64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_i32_best(nk_i32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_i32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_i32_best(nk_i32_t const *a, nk_i32_t const *b, nk_i32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_i32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_i16_best(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_i16_best(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_i8_best(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_i8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_best(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_u64_best(nk_u64_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u64_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_u64_best(nk_u64_t const *a, nk_u64_t const *b, nk_u64_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u64_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_u32_best(nk_u32_t const *a, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                               nk_f64_t const *beta, nk_u32_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_u32_best(nk_u32_t const *a, nk_u32_t const *b, nk_u32_t const *c, nk_size_t n,
                                             nk_f64_t const *alpha, nk_f64_t const *beta, nk_u32_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_u16_best(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u16_t *result, nk_capability_t capabilities,
                                               nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_u16_best(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                             nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_u8_best(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                              nk_f32_t const *beta, nk_u8_t *result, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_best(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                            nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                            nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_f64c_best(nk_f64c_t const *a, nk_size_t n, nk_f64c_t const *alpha,
                                                nk_f64c_t const *beta, nk_f64c_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n,
                                                nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_f64c_best(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c, nk_size_t n,
                                              nk_f64c_t const *alpha, nk_f64c_t const *beta, nk_f64c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_scale_f32c_best(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                nk_f32c_t const *beta, nk_f32c_t *result, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(a), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_add_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(result), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32c_best(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                              nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                              nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a), nk_unused_(b), nk_unused_(c), nk_unused_(n), nk_unused_(alpha), nk_unused_(beta), nk_unused_(result),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f32_best(
    nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y_gradient), nk_unused_(gate_gradient), nk_unused_(up_gradient),
        nk_unused_(rows), nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride),
        nk_unused_(y_gradient_stride), nk_unused_(gate_gradient_stride), nk_unused_(up_gradient_stride),
        nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_f16_best(
    nk_f16_t const *gate, nk_f16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y_gradient), nk_unused_(gate_gradient), nk_unused_(up_gradient),
        nk_unused_(rows), nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride),
        nk_unused_(y_gradient_stride), nk_unused_(gate_gradient_stride), nk_unused_(up_gradient_stride),
        nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_swiglu_gradients_bf16_best(
    nk_bf16_t const *gate, nk_bf16_t const *up, nk_f32_t const *y_gradient, nk_f32_t *gate_gradient,
    nk_f32_t *up_gradient, nk_size_t rows, nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
    nk_size_t y_gradient_stride, nk_size_t gate_gradient_stride, nk_size_t up_gradient_stride, nk_f32_t gate_scale,
    nk_f32_t output_scale, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(gate), nk_unused_(up), nk_unused_(y_gradient), nk_unused_(gate_gradient), nk_unused_(up_gradient),
        nk_unused_(rows), nk_unused_(columns), nk_unused_(gate_stride), nk_unused_(up_stride),
        nk_unused_(y_gradient_stride), nk_unused_(gate_gradient_stride), nk_unused_(up_gradient_stride),
        nk_unused_(gate_scale), nk_unused_(output_scale), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f32_best(nk_f32_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y_gradient), nk_unused_(x_gradient), nk_unused_(gamma_gradient),
        nk_unused_(rows), nk_unused_(groups), nk_unused_(columns), nk_unused_(x_stride), nk_unused_(y_gradient_stride),
        nk_unused_(x_gradient_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_f16_best(nk_f16_t const *x, nk_f32_t const *gamma,
                                                           nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                           nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                           nk_size_t columns, nk_size_t x_stride,
                                                           nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                           nk_f32_t epsilon, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y_gradient), nk_unused_(x_gradient), nk_unused_(gamma_gradient),
        nk_unused_(rows), nk_unused_(groups), nk_unused_(columns), nk_unused_(x_stride), nk_unused_(y_gradient_stride),
        nk_unused_(x_gradient_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_best(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                            nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                            nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                            nk_size_t columns, nk_size_t x_stride,
                                                            nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                            nk_f32_t epsilon, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_unused_(x), nk_unused_(gamma), nk_unused_(y_gradient), nk_unused_(x_gradient), nk_unused_(gamma_gradient),
        nk_unused_(rows), nk_unused_(groups), nk_unused_(columns), nk_unused_(x_stride), nk_unused_(y_gradient_stride),
        nk_unused_(x_gradient_stride), nk_unused_(epsilon), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_f32_best(nk_f32_t const *logits, nk_u32_t const *targets, nk_f32_t *losses,
                                                      nk_f32_t *log_sum_exp, nk_f32_t *logits_gradient, nk_size_t rows,
                                                      nk_size_t classes, nk_size_t logits_stride,
                                                      nk_size_t logits_gradient_stride, nk_f32_t gradient_scale,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(logits), nk_unused_(targets), nk_unused_(losses), nk_unused_(log_sum_exp), nk_unused_(logits_gradient),
        nk_unused_(rows), nk_unused_(classes), nk_unused_(logits_stride), nk_unused_(logits_gradient_stride),
        nk_unused_(gradient_scale), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_crossentropy_bf16_best(nk_bf16_t const *logits, nk_u32_t const *targets,
                                                       nk_f32_t *losses, nk_f32_t *log_sum_exp,
                                                       nk_f32_t *logits_gradient, nk_size_t rows, nk_size_t classes,
                                                       nk_size_t logits_stride, nk_size_t logits_gradient_stride,
                                                       nk_f32_t gradient_scale, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(logits), nk_unused_(targets), nk_unused_(losses), nk_unused_(log_sum_exp), nk_unused_(logits_gradient),
        nk_unused_(rows), nk_unused_(classes), nk_unused_(logits_stride), nk_unused_(logits_gradient_stride),
        nk_unused_(gradient_scale), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_each_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = (nk_kernel_punned_t)NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif // NUMKONG_EACH_H
