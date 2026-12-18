/**
 *  @file c/numkong/cast.h
 *  @author Ash Vardanian
 *  @date October 8, 2023
 *  @brief SIMD-accelerated Type Conversions.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  This file focuses on numeric types not uniformly supported across platforms, prioritizing:
 *
 *  - @c e5m2 & @c e4m3 ↔ @c f16 & @c bf16 - used for low-precision dot-products on modern CPUs,
 *  - @c e5m2 & @c e4m3 ↔ @c f32 - used for low-precision dot-products on older CPUs,
 *  - @c f16 & @c bf16 ↔ @c f32 - often used for half-precision dot-products on older CPUs,
 *
 *  Unlike most operation classes in NumKong, these are dependent on two input types: "from" & "to".
 *  It contains scalar helpers named like @c nk_f16_to_f32_serial as well as buffer-to-buffer
 *  vectorized operations akin to @c memcpy, such as @c nk_cast_best with @c nk_cast_serial,
 *  @c nk_cast_neon, @c nk_cast_skylake, and other platform-specific variants.
 *
 *  It also includes "partial load" and "partial store" type-punned helpers for IO between memory
 *  and registers, extensively reused in reductions, elementwise operations, and dot-products.
 *
 *  Float-format narrowing uses round-to-nearest, ties-to-even. Float-to-integer narrowing follows
 *  the same tie rule, saturates infinities, and maps NaNs to zero.
 *
 *  Given the breadth and sparsity of our type system, not all conversions carry equal weight: with
 *  24 plain numeric types, a dense matrix would need 24×24 = 576 conversions for:
 *
 *  @verbatim
 *          e2m1    e4m3    e5m2    bf16    f16     f32     f64
 *                  e2m3    e3m2    bf16c   f16c    f32c    f64c
 *          i4      i8                      i16     i32     i64
 *  u1      u4      u8                      u16     u32     u64
 *  @endverbatim
 *
 *  To keep the design simple and broadly applicable to AI workloads, we route most conversions
 *  through a slower @b "hub-and-spoke" design, via an intermediate type such as @c f64 or @c i64.
 *
 */
#ifndef NUMKONG_CAST_H
#define NUMKONG_CAST_H

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/** Scalar conversion kernels of one shape, cast back from @c nk_kernel_punned_t by their dispatch
 *  points; the FP8 and FP6 codes share the byte shape. */
typedef void (*nk_f16_to_f32_punned_t)(nk_f16_t const *, nk_f32_t *);
typedef void (*nk_bf16_to_f32_punned_t)(nk_bf16_t const *, nk_f32_t *);
typedef void (*nk_u8_to_f32_punned_t)(nk_u8_t const *, nk_f32_t *);
typedef void (*nk_f32_to_f16_punned_t)(nk_f32_t const *, nk_f16_t *);
typedef void (*nk_f32_to_bf16_punned_t)(nk_f32_t const *, nk_bf16_t *);
typedef void (*nk_f32_to_u8_punned_t)(nk_f32_t const *, nk_u8_t *);
typedef void (*nk_nvfp4_to_f32x16_punned_t)(nk_nvfp4_t const *, nk_f32_t, nk_f32_t *);
typedef void (*nk_f32x16_to_nvfp4_punned_t)(nk_f32_t const *, nk_f32_t, nk_nvfp4_t *);
typedef void (*nk_mxfp4_to_f32x32_punned_t)(nk_mxfp4_t const *, nk_f32_t *);
typedef void (*nk_f32x32_to_mxfp4_punned_t)(nk_f32_t const *, nk_mxfp4_t *);
typedef void (*nk_mxfp6e2m3_to_f32x32_punned_t)(nk_mxfp6e2m3_t const *, nk_f32_t *);
typedef void (*nk_f32x32_to_mxfp6e2m3_punned_t)(nk_f32_t const *, nk_mxfp6e2m3_t *);
typedef void (*nk_mxfp6e3m2_to_f32x32_punned_t)(nk_mxfp6e3m2_t const *, nk_f32_t *);
typedef void (*nk_f32x32_to_mxfp6e3m2_punned_t)(nk_f32_t const *, nk_mxfp6e3m2_t *);
typedef void (*nk_mxfp8e4m3_to_f32x32_punned_t)(nk_mxfp8e4m3_t const *, nk_f32_t *);
typedef void (*nk_f32x32_to_mxfp8e4m3_punned_t)(nk_f32_t const *, nk_mxfp8e4m3_t *);
typedef void (*nk_mxfp8e5m2_to_f32x32_punned_t)(nk_mxfp8e5m2_t const *, nk_f32_t *);
typedef void (*nk_f32x32_to_mxfp8e5m2_punned_t)(nk_f32_t const *, nk_mxfp8e5m2_t *);
typedef void (*nk_mxint8_to_f32x32_punned_t)(nk_mxint8_t const *, nk_f32_t *);
typedef void (*nk_f32x32_to_mxint8_punned_t)(nk_f32_t const *, nk_mxint8_t *);

/**
 *  @brief Elementwise type-casting for arrays of entries, plain or block-scaled.
 *
 *  A block-scaled dtype is one of the composites, like @c nk_mxfp8e4m3_k or @c nk_nvfp4_k, whose
 *  element dtype, scale dtype and block size @c nk_block_scaled_format_of_dtype derives:
 *
 *  @verbatim
 *      Source          Destination     Action
 *      plain           plain           elementwise conversion
 *      plain           block-scaled    encodes: per-block amax, derived scale, quantization
 *      block-scaled    plain           decodes: reads the scale, dequantizes to the plain dtype
 *      block-scaled    block-scaled    transcodes: decode → encode
 *  @endverbatim
 *
 *  @param[in] from The @p count source elements, or an @c nk_<format>_cref_t if block-scaled.
 *  @param[in] from_dtype The type of elements in the immutable source array.
 *  @param[out] to The @p count target elements, or an @c nk_<format>_ref_t if block-scaled.
 *  @param[in] to_dtype The type of elements in the mutable target array.
 *  @param[in] count Logical elements, a multiple of both block sizes if either is block-scaled.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  Codes and scales are contiguous runs. A destination NVFP4 @c tensor_scale holding a non-zero
 *  value is applied as is; holding zero, it receives the tensor scale that the kernel derives from
 *  the source data it encodes.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned operand on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_cast_best(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                     nk_size_t count, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @copydoc nk_cast_best
 *
 *  The serial reference runs one loop for every direction, and reuses the element codec for every
 *  element dtype, packed E2M1 included:
 *
 *  @verbatim
 *      for each chunk of lcm(from_block, to_block) elements:
 *          decode the chunk into an f32 scratch buffer, applying source scales if block-scaled
 *          encode the scratch buffer into the destination, deriving amax and scales if block-scaled
 *  @endverbatim
 */
NUMKONG_API nk_status_t nk_cast_serial(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                       nk_size_t count, nk_stream_t stream);

/**
 *  @brief Scalar conversion from @c f16 to @c f32, covering every IEEE 754 edge case.
 *
 *  @verbatim
 *      Input        F16 Hex   F32 Hex       Description
 *      +0           0x0000    0x00000000    Positive zero
 *      -0           0x8000    0x80000000    Negative zero
 *      +inf         0x7C00    0x7F800000    Positive infinity
 *      -inf         0xFC00    0xFF800000    Negative infinity
 *      NaN          0x7E00    0x7FC00000    Quiet NaN, payload preserved
 *      Min normal   0x0400    0x38800000    2⁻¹⁴
 *      Max normal   0x7BFF    0x477FE000    65504
 *      Min denorm   0x0001    0x33800000    2⁻²⁴
 *      Max denorm   0x03FF    0x387FC000    2⁻¹⁴ - 2⁻²⁴
 *  @endverbatim
 *
 *  @see Stack Overflow on half-precision conversion: https://stackoverflow.com/a/60047308
 *  @see Half-float conversion gist: https://gist.github.com/milhidaka/95863906fe828198f47991c813dbe233
 *  @see Libcanard float16 codec: https://github.com/OpenCyphal/libcanard/blob/636795f4bc395f56af8d2c61d3757b5e762bb9e5/canard.c#L811-L834
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f16_to_f32_best(nk_f16_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c bf16 to @c f32.
 *
 *  @see Stack Overflow on f32 and bf16 conversion: https://stackoverflow.com/questions/55253233/convert-fp32-to-bfloat16-in-c/55254307#55254307
 *  @see Bfloat16 on Cloud TPUs: https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_bf16_to_f32_best(nk_bf16_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from FP8 @c e4m3 to @c f32.
 *
 *  E4M3 has 1 sign bit, 4 exponent bits biased by 7, and 3 mantissa bits. It spans [-448, +448]
 *  with no infinities and only two NaN encodings, 0x7F and 0xFF. Subnormals decode to the value
 *  (-1)ˢ × mantissa × 2⁻⁹, which is mantissa / 512.
 *
 *  @verbatim
 *      Input        E4M3 Hex  F32 Hex       Description
 *      +0           0x00      0x00000000    Positive zero
 *      -0           0x80      0x80000000    Negative zero
 *      +NaN         0x7F      0x7FC00000    Quiet NaN, exp = 15, mant ≠ 0
 *      -NaN         0xFF      0xFFC00000    Quiet NaN, signed
 *      +448 (max)   0x7E      0x43E00000    Max normal = 448
 *      -448         0xFE      0xC3E00000    Min normal = -448
 *      1.0          0x38      0x3F800000    Normal, exp = 7, mant = 0
 *      Min denorm   0x01      0x3B000000    1/512 = 2⁻⁹
 *      Max denorm   0x07      0x3BE00000    7/512 = 7 × 2⁻⁹
 *  @endverbatim
 *
 *  @see FP8 Formats for Deep Learning: https://arxiv.org/pdf/2209.05433
 *  @see OCP 8-bit Floating Point Specification: https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1
 *  @see ONNX Float8 types: https://onnx.ai/onnx/technical/float8.html
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_e4m3_to_f32_best(nk_e4m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from FP8 @c e5m2 to @c f32.
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_e5m2_to_f32_best(nk_e5m2_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from FP6 @c e2m3 to @c f32.
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_e2m3_to_f32_best(nk_e2m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from FP6 @c e3m2 to @c f32.
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_e3m2_to_f32_best(nk_e3m2_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c f32 to @c f16, rounding to nearest, for all IEEE 754 inputs.
 *
 *  @verbatim
 *      Input           F32 Hex       F16 Hex   Description
 *      +0              0x00000000    0x0000    Positive zero
 *      -0              0x80000000    0x8000    Negative zero
 *      +inf            0x7F800000    0x7C00    Positive infinity
 *      -inf            0xFF800000    0xFC00    Negative infinity
 *      NaN             0x7FC00000    0x7E00    Quiet NaN, payload truncated
 *      1.0             0x3F800000    0x3C00    Normal number
 *      65504           0x477FE000    0x7BFF    Max f16 normal
 *      65520+          >0x477FE000   0x7C00    Overflow → infinity
 *      2⁻¹⁴            0x38800000    0x0400    Min f16 normal
 *      2⁻²⁴            0x33800000    0x0001    Min f16 denormal
 *      <2⁻²⁵           <0x33000000   0x0000    Underflow → zero
 *  @endverbatim
 *
 *  @see Stack Overflow on half-precision conversion: https://stackoverflow.com/a/60047308
 *  @see Half-float conversion gist: https://gist.github.com/milhidaka/95863906fe828198f47991c813dbe233
 *  @see Libcanard float16 codec: https://github.com/OpenCyphal/libcanard/blob/636795f4bc395f56af8d2c61d3757b5e762bb9e5/canard.c#L811-L834
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_f16_best(nk_f32_t const *src, nk_f16_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c f32 to @c bf16.
 *
 *  @see Stack Overflow on f32 and bf16 conversion: https://stackoverflow.com/questions/55253233/convert-fp32-to-bfloat16-in-c/55254307#55254307
 *  @see Bfloat16 on Cloud TPUs: https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_bf16_best(nk_f32_t const *src, nk_bf16_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c f32 to FP8 @c e4m3, rounding to nearest even per IEEE 754 and
 *      the OCP FP8 specification.
 *
 *  E4M3 has 1 sign bit, 4 exponent bits biased by 7, and 3 mantissa bits. It spans [-448, +448]
 *  with no infinities and only two NaN encodings. Values with |x| < 2⁻⁶ are encoded as subnormals.
 *
 *  @verbatim
 *      Input        F32 Hex       E4M3 Hex  Description
 *      +0           0x00000000    0x00      Positive zero
 *      -0           0x80000000    0x80      Negative zero
 *      +inf         0x7F800000    0x7E      Saturates to max, +448
 *      -inf         0xFF800000    0xFE      Saturates to min, -448
 *      NaN          0x7FC00000    0x7F      Quiet NaN
 *      1.0          0x3F800000    0x38      Normal, exp = 7, mant = 0
 *      448+         >0x43E00000   0x7E      Overflow → max
 *      2⁻⁶          0x3E800000    0x08      Min normal
 *      ≤2⁻¹⁰        ≤0x3A800000   0x00      Underflow → zero, RNE boundary
 *  @endverbatim
 *
 *  @see FP8 Formats for Deep Learning: https://arxiv.org/pdf/2209.05433
 *  @see OCP 8-bit Floating Point Specification: https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1
 *  @see ONNX Float8 types: https://onnx.ai/onnx/technical/float8.html
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_e4m3_best(nk_f32_t const *src, nk_e4m3_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c f32 to FP8 @c e5m2, rounding to nearest even per IEEE 754 and
 *      the OCP FP8 specification.
 *
 *  E5M2 has 1 sign bit, 5 exponent bits biased by 15, and 2 mantissa bits. Its range is ±57344, and
 *  it keeps IEEE 754 infinities and NaNs. Values with |x| < 2⁻¹⁴ are encoded as subnormals.
 *
 *  @verbatim
 *      Input        F32 Hex       E5M2 Hex  Description
 *      +0           0x00000000    0x00      Positive zero
 *      -0           0x80000000    0x80      Negative zero
 *      +inf         0x7F800000    0x7C      Positive infinity
 *      -inf         0xFF800000    0xFC      Negative infinity
 *      NaN          0x7FC00000    0x7D      Quiet NaN
 *      1.0          0x3F800000    0x3C      Normal, exp = 15, mant = 0
 *      57344+       >0x47600000   0x7C      Overflow → infinity
 *      2⁻¹⁴         0x38800000    0x04      Min normal
 *      ≤2⁻¹⁷        ≤0x37000000   0x00      Underflow → zero, RNE boundary
 *  @endverbatim
 *
 *  @see FP8 Formats for Deep Learning: https://arxiv.org/pdf/2209.05433
 *  @see OCP 8-bit Floating Point Specification: https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1
 *  @see ONNX Float8 types: https://onnx.ai/onnx/technical/float8.html
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_e5m2_best(nk_f32_t const *src, nk_e5m2_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c f32 to FP6 @c e2m3, rounding to nearest even per IEEE 754.
 *
 *  E2M3FN has 1 sign bit, 2 exponent bits biased by 1, and 3 mantissa bits. It spans [-7.5, +7.5]
 *  with no infinities or NaNs, and saturates to the maximum on overflow. Values with |x| < 0.5 are
 *  encoded as subnormals.
 *
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_e2m3_best(nk_f32_t const *src, nk_e2m3_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion from @c f32 to FP6 @c e3m2, rounding to nearest even per IEEE 754.
 *
 *  E3M2FN has 1 sign bit, 3 exponent bits biased by 3, and 2 mantissa bits. It spans [-28, +28]
 *  with no infinities or NaNs, and saturates to the maximum on overflow. Values with |x| < 0.25
 *  are encoded as subnormals.
 *
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_e3m2_best(nk_f32_t const *src, nk_e3m2_t *dest, nk_capability_t capabilities);

/**
 *  @brief Converts a UE8M0 power-of-two scale byte, as used by OCP MX, to f32.
 *
 *  A zero byte decodes to 0, 0xFF to NaN as the block-NaN sentinel, and any other v to 2^(v - 127).
 *
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_ue8m0_to_f32_best(nk_ue8m0_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Converts an f32 magnitude to a UE8M0 power-of-two scale byte.
 *
 *  Rounds to the nearest power of two, ties to even in log2 space, per the OCP MX, NVIDIA and AMD
 *  convention. Plain ceil or floor biases the block's dynamic range, as floor underestimates it, so
 *  the split sits at the geometric midpoint √2 × 2^e. NaN maps to 0xFF as the block-NaN sentinel,
 *  zero and subnormals map to 0x00, and overflow saturates to 0xFE.
 *
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_ue8m0_best(nk_f32_t const *src, nk_ue8m0_t *dest, nk_capability_t capabilities);

/**
 *  @brief Converts a UE4M3 byte to f32: the NVFP4 scale, an E4M3 with its sign bit forced to 0.
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_ue4m3_to_f32_best(nk_ue4m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Converts an f32 magnitude to a UE4M3 NVFP4 scale byte.
 *
 *  Takes the absolute value first, as the sign bit is not representable, then rounds to nearest
 *  even like the underlying E4M3 encoder, matching the NVFP4 and OCP scale convention. NaN maps to
 *  the E4M3 NaN code 0x7F.
 *
 *  @param[in] src The scalar to convert.
 *  @param[out] dest Receives the converted scalar.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32_to_ue4m3_best(nk_f32_t const *src, nk_ue4m3_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion of a byte of two @c e2m1 nibbles to two @c f32: the low nibble lands in
 *      <tt>dest[0]</tt> and the high one in <tt>dest[1]</tt>, as in @c nk_i4x2_t and @c nk_u4x2_t.
 *  @param[in] src The byte of two nibbles to convert.
 *  @param[out] dest Receives the two converted scalars.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_e2m1x2_to_f32x2_best(nk_e2m1x2_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Scalar conversion of two @c f32 to a byte of two @c e2m1 nibbles: <tt>src[0]</tt> becomes
 *      the low nibble and <tt>src[1]</tt> the high one, each the nearest of the eight magnitudes with
 *      ties to even, while NaN and magnitudes from 6 up saturate to ±6, as FP4 holds neither.
 *  @param[in] src The two scalars to convert.
 *  @param[out] dest Receives the byte of two nibbles.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x2_to_e2m1x2_best(nk_f32_t const *src, nk_e2m1x2_t *dest, nk_capability_t capabilities);

/**
 *  @brief Decode one NVFP4 block (16 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[in] tensor_scale The per-tensor multiplier.
 *  @param[out] dest Receives the 16 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_nvfp4_to_f32x16_best(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest,
                                         nk_capability_t capabilities);

/**
 *  @brief Encode 16 f32 values into one NVFP4 block, deriving a UE4M3 scale via per-block amax.
 *  @param[in] src The 16 values to encode.
 *  @param[in] tensor_scale The per-tensor multiplier, divided out before the block scale.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x16_to_nvfp4_best(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest,
                                         nk_capability_t capabilities);

/**
 *  @brief Decode one MXFP4 block (32 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[out] dest Receives the 32 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_mxfp4_to_f32x32_best(nk_mxfp4_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Encode 32 f32 values into one MXFP4 block, deriving a UE8M0 scale.
 *  @param[in] src The 32 values to encode.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x32_to_mxfp4_best(nk_f32_t const *src, nk_mxfp4_t *dest, nk_capability_t capabilities);

/**
 *  @brief Decode one MXFP6 E2M3 block (32 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[out] dest Receives the 32 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_best(nk_mxfp6e2m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Encode 32 f32 values into one MXFP6 E2M3 block.
 *  @param[in] src The 32 values to encode.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_best(nk_f32_t const *src, nk_mxfp6e2m3_t *dest, nk_capability_t capabilities);

/**
 *  @brief Decode one MXFP6 E3M2 block (32 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[out] dest Receives the 32 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_best(nk_mxfp6e3m2_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Encode 32 f32 values into one MXFP6 E3M2 block.
 *  @param[in] src The 32 values to encode.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_best(nk_f32_t const *src, nk_mxfp6e3m2_t *dest, nk_capability_t capabilities);

/**
 *  @brief Decode one MXFP8 E4M3 block (32 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[out] dest Receives the 32 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_best(nk_mxfp8e4m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Encode 32 f32 values into one MXFP8 E4M3 block.
 *  @param[in] src The 32 values to encode.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_best(nk_f32_t const *src, nk_mxfp8e4m3_t *dest, nk_capability_t capabilities);

/**
 *  @brief Decode one MXFP8 E5M2 block (32 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[out] dest Receives the 32 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_best(nk_mxfp8e5m2_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Encode 32 f32 values into one MXFP8 E5M2 block.
 *  @param[in] src The 32 values to encode.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_best(nk_f32_t const *src, nk_mxfp8e5m2_t *dest, nk_capability_t capabilities);

/**
 *  @brief Decode one MXINT8 block (32 elements) to f32.
 *  @param[in] src The block to decode.
 *  @param[out] dest Receives the 32 values.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_mxint8_to_f32x32_best(nk_mxint8_t const *src, nk_f32_t *dest, nk_capability_t capabilities);

/**
 *  @brief Encode 32 f32 values into one MXINT8 block.
 *  @param[in] src The 32 values to encode.
 *  @param[out] dest Receives the block.
 *  @param[in] capabilities The CPU's capabilities, like @c nk_capabilities_enabled_cpu reports;
 *      serial always stays.
 */
NUMKONG_API void nk_f32x32_to_mxint8_best(nk_f32_t const *src, nk_mxint8_t *dest, nk_capability_t capabilities);

/** @copydoc nk_f16_to_f32_best */
NUMKONG_API void nk_f16_to_f32_serial(nk_f16_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_f16_best */
NUMKONG_API void nk_f32_to_f16_serial(nk_f32_t const *src, nk_f16_t *dest);

/** @copydoc nk_bf16_to_f32_best
 *
 *  Uses the compiler's native @c __bf16 type when present, or widens the bits by hand otherwise. */
NUMKONG_API void nk_bf16_to_f32_serial(nk_bf16_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_bf16_best */
NUMKONG_API void nk_f32_to_bf16_serial(nk_f32_t const *src, nk_bf16_t *dest);
/** @copydoc nk_e4m3_to_f32_best */
NUMKONG_API void nk_e4m3_to_f32_serial(nk_e4m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_e4m3_best */
NUMKONG_API void nk_f32_to_e4m3_serial(nk_f32_t const *src, nk_e4m3_t *dest);
/** @copydoc nk_e5m2_to_f32_best */
NUMKONG_API void nk_e5m2_to_f32_serial(nk_e5m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_e5m2_best */
NUMKONG_API void nk_f32_to_e5m2_serial(nk_f32_t const *src, nk_e5m2_t *dest);
/** @copydoc nk_e2m3_to_f32_best */
NUMKONG_API void nk_e2m3_to_f32_serial(nk_e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_e2m3_best */
NUMKONG_API void nk_f32_to_e2m3_serial(nk_f32_t const *src, nk_e2m3_t *dest);
/** @copydoc nk_e3m2_to_f32_best */
NUMKONG_API void nk_e3m2_to_f32_serial(nk_e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_e3m2_best */
NUMKONG_API void nk_f32_to_e3m2_serial(nk_f32_t const *src, nk_e3m2_t *dest);

/** @copydoc nk_e2m1x2_to_f32x2_best */
NUMKONG_API void nk_e2m1x2_to_f32x2_serial(nk_e2m1x2_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x2_to_e2m1x2_best */
NUMKONG_API void nk_f32x2_to_e2m1x2_serial(nk_f32_t const *src, nk_e2m1x2_t *dest);

/** @copydoc nk_ue8m0_to_f32_best */
NUMKONG_API void nk_ue8m0_to_f32_serial(nk_ue8m0_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32_to_ue8m0_best */
NUMKONG_API void nk_f32_to_ue8m0_serial(nk_f32_t const *src, nk_ue8m0_t *dest);

/** @copydoc nk_ue4m3_to_f32_best */
NUMKONG_API void nk_ue4m3_to_f32_serial(nk_ue4m3_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32_to_ue4m3_best */
NUMKONG_API void nk_f32_to_ue4m3_serial(nk_f32_t const *src, nk_ue4m3_t *dest);

/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_serial(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);

/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_serial(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);

/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_serial(nk_mxfp4_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_serial(nk_f32_t const *src, nk_mxfp4_t *dest);

/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_serial(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x32_to_mxfp6e2m3_best */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_serial(nk_f32_t const *src, nk_mxfp6e2m3_t *dest);

/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_serial(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x32_to_mxfp6e3m2_best */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_serial(nk_f32_t const *src, nk_mxfp6e3m2_t *dest);

/** @copydoc nk_mxfp8e4m3_to_f32x32_best */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_serial(nk_mxfp8e4m3_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x32_to_mxfp8e4m3_best */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_serial(nk_f32_t const *src, nk_mxfp8e4m3_t *dest);

/** @copydoc nk_mxfp8e5m2_to_f32x32_best */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_serial(nk_mxfp8e5m2_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x32_to_mxfp8e5m2_best */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_serial(nk_f32_t const *src, nk_mxfp8e5m2_t *dest);

/** @copydoc nk_mxint8_to_f32x32_best */
NUMKONG_API void nk_mxint8_to_f32x32_serial(nk_mxint8_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32x32_to_mxint8_best */
NUMKONG_API void nk_f32x32_to_mxint8_serial(nk_f32_t const *src, nk_mxint8_t *dest);

/**
 *  @brief Converts one scalar through the @c f64c hub, a complex source dropping its imaginary part
 *      into a real target.
 *
 *  @param[in] source The scalar to convert.
 *  @param[in] source_dtype The dtype @p source holds.
 *  @param[out] target Receives the converted scalar; may be @p source for in-place conversion.
 *  @param[in] target_dtype The dtype to convert to.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k A sub-byte, block-scaled or unknown dtype on either side.
 */
NUMKONG_API nk_status_t nk_scalar_buffer_cast(nk_scalar_buffer_t const *source, nk_dtype_t source_dtype,
                                              nk_scalar_buffer_t *target, nk_dtype_t target_dtype);

/** Number of element storage bytes needed for @p count logical elements of @p format. */
NUMKONG_API nk_size_t nk_block_scaled_elements_size(nk_size_t count, nk_block_scaled_format_t format);

/** Number of scale storage bytes needed for @p count logical elements of @p format. */
NUMKONG_API nk_size_t nk_block_scaled_scales_size(nk_size_t count, nk_block_scaled_format_t format);

#if NUMKONG_TARGET_NEON
/** @copydoc nk_f16_to_f32_best */
NUMKONG_API void nk_f16_to_f32_neon(nk_f16_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_f16_best */
NUMKONG_API void nk_f32_to_f16_neon(nk_f32_t const *src, nk_f16_t *dest);
/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_neon(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);
/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_neon(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);
/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_neon(nk_mxfp4_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_neon(nk_f32_t const *src, nk_mxfp4_t *dest);
/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_neon(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e2m3_best */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_neon(nk_f32_t const *src, nk_mxfp6e2m3_t *dest);
/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_neon(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e3m2_best */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_neon(nk_f32_t const *src, nk_mxfp6e3m2_t *dest);
/** @copydoc nk_mxfp8e4m3_to_f32x32_best */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_neon(nk_mxfp8e4m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e4m3_best */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_neon(nk_f32_t const *src, nk_mxfp8e4m3_t *dest);
/** @copydoc nk_mxfp8e5m2_to_f32x32_best */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_neon(nk_mxfp8e5m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e5m2_best */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_neon(nk_f32_t const *src, nk_mxfp8e5m2_t *dest);
/** @copydoc nk_mxint8_to_f32x32_best */
NUMKONG_API void nk_mxint8_to_f32x32_neon(nk_mxint8_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxint8_best */
NUMKONG_API void nk_f32x32_to_mxint8_neon(nk_f32_t const *src, nk_mxint8_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_neon(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                     nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_f16_to_f32_best */
NUMKONG_API void nk_f16_to_f32_haswell(nk_f16_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_f16_best */
NUMKONG_API void nk_f32_to_f16_haswell(nk_f32_t const *src, nk_f16_t *dest);
/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_haswell(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);
/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_haswell(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);
/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_haswell(nk_mxfp4_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_haswell(nk_f32_t const *src, nk_mxfp4_t *dest);
/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_haswell(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e2m3_best */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_haswell(nk_f32_t const *src, nk_mxfp6e2m3_t *dest);
/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_haswell(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e3m2_best */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_haswell(nk_f32_t const *src, nk_mxfp6e3m2_t *dest);
/** @copydoc nk_mxfp8e4m3_to_f32x32_best */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_haswell(nk_mxfp8e4m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e4m3_best */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_haswell(nk_f32_t const *src, nk_mxfp8e4m3_t *dest);
/** @copydoc nk_mxfp8e5m2_to_f32x32_best */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_haswell(nk_mxfp8e5m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e5m2_best */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_haswell(nk_f32_t const *src, nk_mxfp8e5m2_t *dest);
/** @copydoc nk_mxint8_to_f32x32_best */
NUMKONG_API void nk_mxint8_to_f32x32_haswell(nk_mxint8_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxint8_best */
NUMKONG_API void nk_f32x32_to_mxint8_haswell(nk_f32_t const *src, nk_mxint8_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_haswell(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                        nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_skylake(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);
/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_skylake(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);
/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_skylake(nk_mxfp4_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_skylake(nk_f32_t const *src, nk_mxfp4_t *dest);
/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_skylake(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e2m3_best */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_skylake(nk_f32_t const *src, nk_mxfp6e2m3_t *dest);
/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_skylake(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e3m2_best */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_skylake(nk_f32_t const *src, nk_mxfp6e3m2_t *dest);
/** @copydoc nk_mxfp8e4m3_to_f32x32_best */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_skylake(nk_mxfp8e4m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e4m3_best */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_skylake(nk_f32_t const *src, nk_mxfp8e4m3_t *dest);
/** @copydoc nk_mxfp8e5m2_to_f32x32_best */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_skylake(nk_mxfp8e5m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e5m2_best */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_skylake(nk_f32_t const *src, nk_mxfp8e5m2_t *dest);
/** @copydoc nk_mxint8_to_f32x32_best */
NUMKONG_API void nk_mxint8_to_f32x32_skylake(nk_mxint8_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxint8_best */
NUMKONG_API void nk_f32x32_to_mxint8_skylake(nk_f32_t const *src, nk_mxint8_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_skylake(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                        nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_icelake(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);
/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_icelake(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);
/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_icelake(nk_mxfp4_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_icelake(nk_f32_t const *src, nk_mxfp4_t *dest);
/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_icelake(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_icelake(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_icelake(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                        nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_SAPPHIRE
/** @copydoc nk_f16_to_f32_best */
NUMKONG_API void nk_f16_to_f32_sapphire(nk_f16_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32_to_f16_best */
NUMKONG_API void nk_f32_to_f16_sapphire(nk_f32_t const *src, nk_f16_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_sapphire(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                         nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_RVV
/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_rvv(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);
/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_rvv(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);
/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_rvv(nk_mxfp4_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_rvv(nk_f32_t const *src, nk_mxfp4_t *dest);
/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_rvv(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e2m3_best */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_rvv(nk_f32_t const *src, nk_mxfp6e2m3_t *dest);
/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_rvv(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e3m2_best */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_rvv(nk_f32_t const *src, nk_mxfp6e3m2_t *dest);
/** @copydoc nk_mxfp8e4m3_to_f32x32_best */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_rvv(nk_mxfp8e4m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e4m3_best */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_rvv(nk_f32_t const *src, nk_mxfp8e4m3_t *dest);
/** @copydoc nk_mxfp8e5m2_to_f32x32_best */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_rvv(nk_mxfp8e5m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e5m2_best */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_rvv(nk_f32_t const *src, nk_mxfp8e5m2_t *dest);
/** @copydoc nk_mxint8_to_f32x32_best */
NUMKONG_API void nk_mxint8_to_f32x32_rvv(nk_mxint8_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxint8_best */
NUMKONG_API void nk_f32x32_to_mxint8_rvv(nk_f32_t const *src, nk_mxint8_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_rvv(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                    nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_POWERVSX

/** @copydoc nk_f16_to_f32_best
 *
 *  Converts through the POWER9 vector unit with @c xvcvhpsp. */
NUMKONG_API void nk_f16_to_f32_powervsx(nk_f16_t const *src, nk_f32_t *dest);

/** @copydoc nk_f32_to_f16_best
 *
 *  Converts through the POWER9 vector unit with @c xvcvsphp. */
NUMKONG_API void nk_f32_to_f16_powervsx(nk_f32_t const *src, nk_f16_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_powervsx(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                         nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_V128RELAXED
/** @copydoc nk_nvfp4_to_f32x16_best */
NUMKONG_API void nk_nvfp4_to_f32x16_v128relaxed(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest);
/** @copydoc nk_f32x16_to_nvfp4_best */
NUMKONG_API void nk_f32x16_to_nvfp4_v128relaxed(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest);
/** @copydoc nk_mxfp4_to_f32x32_best */
NUMKONG_API void nk_mxfp4_to_f32x32_v128relaxed(nk_mxfp4_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp4_best */
NUMKONG_API void nk_f32x32_to_mxfp4_v128relaxed(nk_f32_t const *src, nk_mxfp4_t *dest);
/** @copydoc nk_mxfp6e2m3_to_f32x32_best */
NUMKONG_API void nk_mxfp6e2m3_to_f32x32_v128relaxed(nk_mxfp6e2m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e2m3_best */
NUMKONG_API void nk_f32x32_to_mxfp6e2m3_v128relaxed(nk_f32_t const *src, nk_mxfp6e2m3_t *dest);
/** @copydoc nk_mxfp6e3m2_to_f32x32_best */
NUMKONG_API void nk_mxfp6e3m2_to_f32x32_v128relaxed(nk_mxfp6e3m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp6e3m2_best */
NUMKONG_API void nk_f32x32_to_mxfp6e3m2_v128relaxed(nk_f32_t const *src, nk_mxfp6e3m2_t *dest);
/** @copydoc nk_mxfp8e4m3_to_f32x32_best */
NUMKONG_API void nk_mxfp8e4m3_to_f32x32_v128relaxed(nk_mxfp8e4m3_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e4m3_best */
NUMKONG_API void nk_f32x32_to_mxfp8e4m3_v128relaxed(nk_f32_t const *src, nk_mxfp8e4m3_t *dest);
/** @copydoc nk_mxfp8e5m2_to_f32x32_best */
NUMKONG_API void nk_mxfp8e5m2_to_f32x32_v128relaxed(nk_mxfp8e5m2_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxfp8e5m2_best */
NUMKONG_API void nk_f32x32_to_mxfp8e5m2_v128relaxed(nk_f32_t const *src, nk_mxfp8e5m2_t *dest);
/** @copydoc nk_mxint8_to_f32x32_best */
NUMKONG_API void nk_mxint8_to_f32x32_v128relaxed(nk_mxint8_t const *src, nk_f32_t *dest);
/** @copydoc nk_f32x32_to_mxint8_best */
NUMKONG_API void nk_f32x32_to_mxint8_v128relaxed(nk_f32_t const *src, nk_mxint8_t *dest);
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_v128relaxed(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                            nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_V128RELAXED

/*  GPU kernels take their CPU counterparts' arguments and return without waiting on the device;
 *  every operand is device memory of the vendor their capability names. */
#if NUMKONG_TARGET_CUDA
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_cuda(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                     nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_AMPERE
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_ampere(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                       nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_ADA
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_ada(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                    nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_ADA

#if NUMKONG_TARGET_ROCM
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_rocm(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                     nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_METAL
/** @copydoc nk_cast_best */
NUMKONG_API nk_status_t nk_cast_metal(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                      nk_size_t count, nk_stream_t stream);
#endif // NUMKONG_TARGET_METAL

/**
 *  @brief Finds the cast kernel of @p kind for @p dtype, from the best of @p capabilities.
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
NUMKONG_API nk_status_t nk_cast_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/cast/serial.h"      // `nk_f16_to_f32_serial`
#include "numkong/cast/neon.h"        // `nk_f16_to_f32_neon`
#include "numkong/cast/haswell.h"     // `nk_f32_to_f16_haswell`
#include "numkong/cast/skylake.h"     // `nk_nvfp4_to_f32x16_skylake`
#include "numkong/cast/icelake.h"     // `nk_nvfp4_to_f32x16_icelake`
#include "numkong/cast/sapphire.h"    // `nk_f32_to_f16_sapphire`
#include "numkong/cast/rvv.h"         // `nk_nvfp4_to_f32x16_rvv`
#include "numkong/cast/v128.h"        // `nk_load_b128_v128_`
#include "numkong/cast/v128relaxed.h" // `nk_nvfp4_to_f32x16_v128relaxed`
#include "numkong/cast/powervsx.h"    // `nk_f16_to_f32_powervsx`
#include "numkong/cast/loongsonasx.h" // `nk_lasx_castsi128_si256_loongsonasx_`
#include "numkong/cast/cuda.cuh"      // `nk_cast_cuda`
#include "numkong/cast/ampere.cuh"    // `nk_cast_ampere`
#include "numkong/cast/ada.cuh"       // `nk_cast_ada`
#include "numkong/cast/rocm.cuh"      // `nk_cast_rocm`
#include "numkong/cast/metal.h"       // `nk_cast_metal`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API void nk_bf16_to_f32_best(nk_bf16_t const *source, nk_f32_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_bf16_to_f32_serial(source, destination);
}

NUMKONG_API void nk_f32_to_bf16_best(nk_f32_t const *source, nk_bf16_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_bf16_serial(source, destination);
}

NUMKONG_API void nk_f16_to_f32_best(nk_f16_t const *source, nk_f32_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f16_to_f32_serial(source, destination);
}

NUMKONG_API void nk_f32_to_f16_best(nk_f32_t const *source, nk_f16_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_f16_serial(source, destination);
}

NUMKONG_API void nk_e5m2_to_f32_best(nk_e5m2_t const *source, nk_f32_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_e5m2_to_f32_serial(source, destination);
}

NUMKONG_API void nk_f32_to_e5m2_best(nk_f32_t const *source, nk_e5m2_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_e5m2_serial(source, destination);
}

NUMKONG_API void nk_e4m3_to_f32_best(nk_e4m3_t const *source, nk_f32_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_e4m3_to_f32_serial(source, destination);
}

NUMKONG_API void nk_f32_to_e4m3_best(nk_f32_t const *source, nk_e4m3_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_e4m3_serial(source, destination);
}

NUMKONG_API void nk_e3m2_to_f32_best(nk_e3m2_t const *source, nk_f32_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_e3m2_to_f32_serial(source, destination);
}

NUMKONG_API void nk_f32_to_e3m2_best(nk_f32_t const *source, nk_e3m2_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_e3m2_serial(source, destination);
}

NUMKONG_API void nk_e2m3_to_f32_best(nk_e2m3_t const *source, nk_f32_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_e2m3_to_f32_serial(source, destination);
}

NUMKONG_API void nk_f32_to_e2m3_best(nk_f32_t const *source, nk_e2m3_t *destination, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_e2m3_serial(source, destination);
}

NUMKONG_API void nk_ue8m0_to_f32_best(nk_ue8m0_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_ue8m0_to_f32_serial(src, dest);
}

NUMKONG_API void nk_f32_to_ue8m0_best(nk_f32_t const *src, nk_ue8m0_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_ue8m0_serial(src, dest);
}

NUMKONG_API void nk_ue4m3_to_f32_best(nk_ue4m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_ue4m3_to_f32_serial(src, dest);
}

NUMKONG_API void nk_f32_to_ue4m3_best(nk_f32_t const *src, nk_ue4m3_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32_to_ue4m3_serial(src, dest);
}

NUMKONG_API void nk_e2m1x2_to_f32x2_best(nk_e2m1x2_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_e2m1x2_to_f32x2_serial(src, dest);
}

NUMKONG_API void nk_f32x2_to_e2m1x2_best(nk_f32_t const *src, nk_e2m1x2_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x2_to_e2m1x2_serial(src, dest);
}

NUMKONG_API void nk_nvfp4_to_f32x16_best(nk_nvfp4_t const *src, nk_f32_t tensor_scale, nk_f32_t *dest,
                                         nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_nvfp4_to_f32x16_serial(src, tensor_scale, dest);
}

NUMKONG_API void nk_f32x16_to_nvfp4_best(nk_f32_t const *src, nk_f32_t tensor_scale, nk_nvfp4_t *dest,
                                         nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x16_to_nvfp4_serial(src, tensor_scale, dest);
}

NUMKONG_API void nk_mxfp4_to_f32x32_best(nk_mxfp4_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_mxfp4_to_f32x32_serial(src, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp4_best(nk_f32_t const *src, nk_mxfp4_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x32_to_mxfp4_serial(src, dest);
}

NUMKONG_API void nk_mxfp6e2m3_to_f32x32_best(nk_mxfp6e2m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_mxfp6e2m3_to_f32x32_serial(src, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e2m3_best(nk_f32_t const *src, nk_mxfp6e2m3_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x32_to_mxfp6e2m3_serial(src, dest);
}

NUMKONG_API void nk_mxfp6e3m2_to_f32x32_best(nk_mxfp6e3m2_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_mxfp6e3m2_to_f32x32_serial(src, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp6e3m2_best(nk_f32_t const *src, nk_mxfp6e3m2_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x32_to_mxfp6e3m2_serial(src, dest);
}

NUMKONG_API void nk_mxfp8e4m3_to_f32x32_best(nk_mxfp8e4m3_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_mxfp8e4m3_to_f32x32_serial(src, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e4m3_best(nk_f32_t const *src, nk_mxfp8e4m3_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x32_to_mxfp8e4m3_serial(src, dest);
}

NUMKONG_API void nk_mxfp8e5m2_to_f32x32_best(nk_mxfp8e5m2_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_mxfp8e5m2_to_f32x32_serial(src, dest);
}

NUMKONG_API void nk_f32x32_to_mxfp8e5m2_best(nk_f32_t const *src, nk_mxfp8e5m2_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x32_to_mxfp8e5m2_serial(src, dest);
}

NUMKONG_API void nk_mxint8_to_f32x32_best(nk_mxint8_t const *src, nk_f32_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_mxint8_to_f32x32_serial(src, dest);
}

NUMKONG_API void nk_f32x32_to_mxint8_best(nk_f32_t const *src, nk_mxint8_t *dest, nk_capability_t capabilities) {
    nk_unused_(capabilities);
    nk_f32x32_to_mxint8_serial(src, dest);
}

NUMKONG_API nk_status_t nk_scalar_buffer_cast(nk_scalar_buffer_t const *source, nk_dtype_t source_dtype,
                                              nk_scalar_buffer_t *target, nk_dtype_t target_dtype) {
    nk_scalar_buffer_t local = *source;
    nk_f64c_t hub;
    if (!nk_scalar_buffer_to_f64c_serial_(&local, source_dtype, &hub)) return nk_missing_kernel_k;
    return nk_scalar_buffer_from_f64c_serial_(&hub, target, target_dtype) ? nk_success_k : nk_missing_kernel_k;
}

NUMKONG_API nk_status_t nk_cast_best(void const *from, nk_dtype_t from_dtype, void *to, nk_dtype_t to_dtype,
                                     nk_size_t count, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(from), nk_unused_(from_dtype), nk_unused_(to), nk_unused_(to_dtype), nk_unused_(count),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_cast_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                            nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = (nk_kernel_punned_t)NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif // NUMKONG_CAST_H
