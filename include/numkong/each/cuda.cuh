/**
 *  @file include/numkong/each/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA host side of element-wise scales, sums, blends, FMAs, RMSNorm and SwiGLU: the
 *      launches and the @c cuda exports, over the kernels of <tt>each/simt.cuh</tt>.
 *
 *  The @c ampere and @c ada capabilities export through the generators of <tt>each/simt.cuh</tt> too,
 *  with converters that use their conversion instructions.
 *
 *  @sa include/numkong/each/simt.cuh
 *  @sa include/numkong/each/rocm.cuh
 *  @sa include/numkong/each/ampere.cuh
 *  @sa include/numkong/each/ada.cuh
 */
#ifndef NUMKONG_EACH_CUDA_CUH
#define NUMKONG_EACH_CUDA_CUH

#if NUMKONG_ARCH_CUDA_

#include "numkong/cuda.cuh"      // `nk_device_leave_cuda_`
#include "numkong/each/simt.cuh" // `nk_each_swiglu_arguments_t`

#if defined(__cplusplus)
extern "C" {
#endif

/** 2 to the power of @p reduced + @p reduced_low, for |reduced| ≤ ½, as a head and a low tail
 *  within about 2⁻⁴⁴, as @c nk_f32_exp2_compensated_serial_ , in explicitly rounded steps. */
NUMKONG_DEVICE nk_f32_t nk_exp2_compensated_cuda_(nk_f32_t reduced, nk_f32_t reduced_low, nk_f32_t *low) {
    /* (ln 2)ᵏ / k! as heads and tails; past k = 6 the tails fall under 2⁻⁴⁴ */
    nk_f32_t const heads[12] = {0x1p0f,          0x1.62e43p-1f,   0x1.ebfbep-3f,   0x1.c6b08ep-5f,
                                0x1.3b2ab6p-7f,  0x1.5d87fep-10f, 0x1.430912p-13f, 0x1.ffcbfcp-17f,
                                0x1.62c022p-20f, 0x1.b5253ep-24f, 0x1.e4cf52p-28f, 0x1.e8cac8p-32f};
    nk_f32_t const tails[7] = {
        0, -0x1.05c61p-29f, -0x1.f4e9c6p-33f, -0x1.1f6be8p-30f, 0x1.f749cep-32f, 0x1.e299ccp-36f, 0x1.f0d8fp-38f};
    nk_f32_t sum = heads[11], sum_low = 0;
    for (int degree = 10; degree >= 0; --degree) {
        nk_f32_t const product = __fmul_rn(sum, reduced);
        nk_f32_t const product_low = __fadd_rn(fmaf(sum, reduced, -product),
                                               __fadd_rn(__fmul_rn(sum, reduced_low), __fmul_rn(sum_low, reduced)));
        nk_f32_t const next = __fadd_rn(heads[degree], product);
        nk_f32_t const recovered = __fsub_rn(next, heads[degree]);
        sum_low = __fadd_rn(
            __fadd_rn(__fsub_rn(heads[degree], __fsub_rn(next, recovered)), __fsub_rn(product, recovered)),
            __fadd_rn(degree < 7 ? tails[degree] : 0.0f, product_low));
        sum = next;
    }
    nk_f32_t const head = __fadd_rn(sum, sum_low);
    *low = __fsub_rn(sum_low, __fsub_rn(head, sum));
    return head;
}

/** The rest of @c nk_swiglu_scaled_cuda_ , past its plain formula's limits: the factors keep
 *  their own exponents until one reconstruction, results past F32 are ±∞ and those inside it
 *  finite, and −∞ gates give −0 times the rest. Out of line, so a caller unrolling the element
 *  keeps one copy. */
static __device__ __noinline__ nk_f32_t nk_swiglu_scaled_wide_cuda_(nk_f32_t gate, nk_f32_t gate_scale, nk_f32_t up,
                                                                    nk_f32_t output_scale) {
    nk_f32_t const log2e_low = 1.925963033500011e-8f; /* log₂e − NUMKONG_F32_LOG2E_ */
    nk_f32_t const scaled = gate * gate_scale;
    nk_f32_t const scaled_magnitude = fabsf(scaled);
    if (scaled == __int_as_float(0xFF800000))
        return isfinite(up) && isfinite(output_scale)
                   ? __uint_as_float((__float_as_uint(up) ^ __float_as_uint(output_scale) ^ 0x80000000u) & 0x80000000u)
                   : __int_as_float(0x7FC00000);
    nk_i32_t gate_exponent, scale_exponent, up_exponent, output_exponent;
    nk_f32_t const gate_mantissa = nk_f32_split_simt_(gate, &gate_exponent),
                   scale_mantissa = nk_f32_split_simt_(gate_scale, &scale_exponent),
                   up_mantissa = nk_f32_split_simt_(up, &up_exponent),
                   output_mantissa = nk_f32_split_simt_(output_scale, &output_exponent);
    /* Low parts matter only while eᶻ does */
    int const moderate = scaled_magnitude < 0x1p64f;
    nk_f32_t const gated = __fmul_rn(gate_mantissa, scale_mantissa);
    nk_f32_t const scaled_low = moderate ? nk_f32_scale_simt_(fmaf(gate_mantissa, scale_mantissa, -gated),
                                                              gate_exponent + scale_exponent)
                                         : 0.0f;
    int const negative = scaled < 0;
    nk_f32_t const falling = negative ? scaled : -scaled, falling_low = negative ? scaled_low : -scaled_low;
    nk_f32_t const power = __fmul_rn(falling, NUMKONG_F32_LOG2E_);
    /* Below 2⁻¹⁰²⁴ eˣ has left F32, and a correction to a clamped split could flip its sign */
    nk_f32_t const power_low = moderate && power > -1024.0f
                                   ? fmaf(falling_low, NUMKONG_F32_LOG2E_,
                                          fmaf(falling, log2e_low, fmaf(falling, NUMKONG_F32_LOG2E_, -power)))
                                   : 0.0f;
    int decay_exponent;
    nk_f32_t decay = nk_exp2_split_simt_(power, &decay_exponent);
    decay = fmaf(decay, power_low * NUMKONG_F32_LN2_, decay);
    nk_f32_t const tail = nk_f32_scale_simt_(decay, decay_exponent);
    nk_f32_t const denominator = 1.0f + tail;
    nk_f32_t numerator = gated * up_mantissa * output_mantissa;
    nk_i32_t exponent = gate_exponent + scale_exponent + up_exponent + output_exponent;
    if (negative) numerator *= decay, exponent += decay_exponent;
    nk_f32_t const quotient = numerator / denominator;
    nk_i32_t quotient_exponent;
    nk_f32_split_simt_(quotient, &quotient_exponent);
    nk_i32_t total = exponent + quotient_exponent;
    /* A rounded quotient can straddle FLT_MAX or the first subnormal's rounding midpoint */
    int const upper = total == 127 || total == 128, lower = total == -151 || total == -150;
    if (!(upper || lower) || quotient == 0 || !isfinite(quotient)) return nk_f32_scale_simt_(quotient, exponent);
    /* eᶻ, the numerator and the quotient carry their errors into the classification; below */
    /* 2⁻¹⁰²⁴, ±∞ included, eᶻ is too small to move a result at either edge */
    nk_f32_t decay_low = 0;
    nk_f32_t const decay_head = power > -1024.0f ? nk_exp2_compensated_cuda_(__fsub_rn(power, nk_f32_t(decay_exponent)),
                                                                             power_low, &decay_low)
                                                 : decay;
    nk_f32_t const tail_head = nk_f32_scale_simt_(decay_head, decay_exponent),
                   tail_low = nk_f32_scale_simt_(decay_low, decay_exponent);
    nk_f32_t const compensated_denominator = __fadd_rn(1.0f, tail_head);
    nk_f32_t const denominator_low = __fadd_rn(__fadd_rn(__fsub_rn(1.0f, compensated_denominator), tail_head),
                                               tail_low);
    nk_f32_t product = gated, product_low = fmaf(gate_mantissa, scale_mantissa, -gated);
    nk_f32_t const factors[3] = {up_mantissa, output_mantissa, negative ? decay_head : 1.0f};
    nk_f32_t const factor_lows[3] = {0, 0, negative ? decay_low : 0};
    for (int index = 0; index != 3; ++index) {
        nk_f32_t const next = __fmul_rn(product, factors[index]);
        product_low = fmaf(product, factors[index], -next) +
                      (product_low * factors[index] + product * factor_lows[index]);
        product = next;
    }
    nk_f32_t const head = product / compensated_denominator;
    nk_f32_t const residual = fmaf(-head, compensated_denominator, product) + product_low - head * denominator_low;
    nk_i32_t head_exponent;
    nk_f32_t quotient_mantissa = nk_f32_split_simt_(head, &head_exponent);
    nk_f32_t quotient_low = residual / compensated_denominator * __int_as_float((127 - head_exponent) << 23);
    total = exponent + head_exponent;
    if (total == 128) total = 127, quotient_mantissa *= 2, quotient_low *= 2;
    if (total > 127) return quotient_mantissa * __int_as_float(0x7F800000);
    nk_f32_t const magnitude = fabsf(quotient_mantissa);
    nk_f32_t const magnitude_low = quotient_mantissa < 0 ? -quotient_low : quotient_low;
    /* Half of 2⁻¹⁴⁹ sits at 2 × 2⁻¹⁵¹ and 1 × 2⁻¹⁵⁰, and its ties go to the even zero */
    if (total == -151 || total == -150)
        return __uint_as_float((__float_as_uint(quotient_mantissa) & 0x80000000u) |
                               (__fadd_rn(__fsub_rn(magnitude, total == -151 ? 2.0f : 1.0f), magnitude_low) > 0));
    if (total < 127) return nk_f32_scale_simt_(quotient_mantissa + quotient_low, total);
    /* The numerator meets the overflow midpoint times the denominator in its own scale, as */
    /* @c nk_f32_swiglu_scaled_serial_ does */
    nk_f32_t const midpoint = nk_f32_scale_simt_(1.0f, 128 - exponent),
                   midpoint_low = nk_f32_scale_simt_(1.0f, 103 - exponent);
    nk_f32_t const product_magnitude = fabsf(product);
    nk_f32_t const product_magnitude_low = product < 0 ? -product_low : product_low;
    nk_f32_t const excess = __fadd_rn(__fadd_rn(fmaf(-midpoint, compensated_denominator, product_magnitude),
                                                __fmul_rn(midpoint_low, compensated_denominator)),
                                      product_magnitude_low);
    nk_f32_t const bound = __fsub_rn(__fmul_rn(midpoint, denominator_low), __fmul_rn(midpoint_low, denominator_low));
    if (excess > bound || (excess == bound && (bound != 0 || negative)))
        return quotient_mantissa * __int_as_float(0x7F800000);
    nk_f32_t const rounded = nk_f32_scale_simt_(quotient_mantissa + quotient_low, 127);
    return isfinite(rounded) ? rounded
                             : __uint_as_float((__float_as_uint(quotient_mantissa) & 0x80000000u) | 0x7F7FFFFFu);
}

/** SwiGLU's element, the SiLU of @p gate × @p gate_scale, times @p up × @p output_scale, as
 *  @c nk_f32_swiglu_scaled_serial_ : factors well inside F32 take the plain formula on the
 *  hardware exponential, inline, and the rest @c nk_swiglu_scaled_wide_cuda_ . */
NUMKONG_DEVICE nk_f32_t nk_swiglu_scaled_cuda_(nk_f32_t gate, nk_f32_t gate_scale, nk_f32_t up, nk_f32_t output_scale) {
    nk_f32_t const scaled = gate * gate_scale;
    /* Within these limits eᶻ, its argument and every product stay normal and within the error
     *  bound */
    nk_f32_t const scaled_magnitude = fabsf(scaled), up_magnitude = fabsf(up), output_magnitude = fabsf(output_scale);
    if (scaled_magnitude <= 4.0f && (scaled_magnitude >= 0x1p-40f || gate == 0) &&
        ((up_magnitude >= 0x1p-40f && up_magnitude <= 0x1p40f) || up == 0) &&
        ((output_magnitude >= 0x1p-40f && output_magnitude <= 0x1p40f) || output_scale == 0))
        return scaled / (1.0f + expf(-scaled)) * up * output_scale;
    return nk_swiglu_scaled_wide_cuda_(gate, gate_scale, up, output_scale);
}

/** Launches @p blocks_wanted blocks of @p threads running @p kernel, but at most four times as many
 *  as stay resident across the stream's device, passing the argument struct at @p arguments. */
NUMKONG_INLINE nk_status_t nk_each_launch_cuda_(void const *kernel, unsigned threads, nk_size_t blocks_wanted,
                                                void *arguments, nk_stream_t stream) {
    int caller = 0;
    nk_status_t const entered = nk_device_enter_cuda_(stream, &caller);
    if (entered != nk_success_k) return entered;
    nk_size_t resident = 0;
    nk_status_t const queried = nk_resident_blocks_cuda_(kernel, threads, 0, &resident);
    if (queried != nk_success_k) {
        nk_device_leave_cuda_(caller);
        return queried;
    }
    nk_size_t const oversubscribed = 4 * resident;
    nk_size_t const blocks = oversubscribed < blocks_wanted ? oversubscribed : blocks_wanted;
    void *launch_arguments[1];
    launch_arguments[0] = arguments;
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = threads, block.y = 1, block.z = 1;
    cudaError_t const status = blocks ? cudaLaunchKernel(kernel, grid, block, launch_arguments, 0, (cudaStream_t)stream)
                                      : cudaErrorInvalidConfiguration;
    nk_device_leave_cuda_(caller);
    return status == cudaSuccess ? nk_success_k : nk_device_code_mismatch_k;
}

NUMKONG_INLINE nk_status_t nk_each_swiglu_launch_cuda_(void const *kernel, nk_size_t value_bytes, void const *gate,
                                                       void const *up, void *y, nk_size_t rows, nk_size_t columns,
                                                       nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride,
                                                       nk_f32_t gate_scale, nk_f32_t output_scale, nk_stream_t stream) {
    if ((((nk_size_t)gate) | gate_stride | ((nk_size_t)up) | (up ? up_stride : 0) | ((nk_size_t)y) | y_stride) &
        (value_bytes - 1))
        return nk_misaligned_k;
    if (rows == 0 || columns == 0) return nk_success_k;
    nk_each_swiglu_arguments_t arguments;
    arguments.gate = (unsigned char const *)gate, arguments.up = (unsigned char const *)up;
    arguments.y = (unsigned char *)y, arguments.rows = rows, arguments.columns = columns;
    arguments.gate_stride = gate_stride, arguments.up_stride = up_stride, arguments.y_stride = y_stride;
    arguments.gate_scale = gate_scale, arguments.output_scale = output_scale;
    nk_size_t const block_teams = nk_each_threads_simt_k / nk_each_team_lanes_simt_k;
    return nk_each_launch_cuda_(kernel, nk_each_threads_simt_k, nk_size_divide_round_up_(rows, block_teams), &arguments,
                                stream);
}

/** Validates the contract, @p value_bytes alignment for the vectors and @p scale_bytes for @p alpha
 *  and @p beta, and launches @p kernel over @p n elements. */
NUMKONG_INLINE nk_status_t nk_each_elementwise_launch_cuda_(void const *kernel, nk_size_t value_bytes,
                                                            nk_size_t scale_bytes, void const *a, void const *b,
                                                            void const *c, void const *alpha, void const *beta,
                                                            nk_size_t n, void *result, nk_stream_t stream) {
    nk_size_t const addresses = ((nk_size_t)a) | ((nk_size_t)b) | ((nk_size_t)c) | ((nk_size_t)result);
    if ((addresses & (value_bytes - 1)) || (((nk_size_t)alpha) | ((nk_size_t)beta)) & (scale_bytes - 1))
        return nk_misaligned_k;
    if (n == 0) return nk_success_k;
    nk_each_elementwise_arguments_t arguments;
    arguments.a = (unsigned char const *)a, arguments.b = (unsigned char const *)b;
    arguments.c = (unsigned char const *)c, arguments.alpha = alpha, arguments.beta = beta;
    arguments.result = (unsigned char *)result, arguments.count = n;
    nk_size_t const block_values = nk_each_threads_simt_k * (addresses & 15 ? 1 : 16 / value_bytes);
    return nk_each_launch_cuda_(kernel, nk_each_threads_simt_k, nk_size_divide_round_up_(n, block_values), &arguments,
                                stream);
}

/** Validates the contract and launches one block per normalized vector, of enough teams that each
 *  thread keeps at most @c nk_each_kept_pieces_simt_k 16-byte pieces of it. */
NUMKONG_INLINE nk_status_t nk_each_rmsnorm_launch_cuda_(void const *kernel, nk_size_t input_bytes,
                                                        nk_size_t output_bytes, void const *x, nk_f32_t const *gamma,
                                                        void *y, nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                        nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                        nk_stream_t stream) {
    nk_size_t const narrower_bytes = input_bytes < output_bytes ? input_bytes : output_bytes;
    nk_size_t const chunk_values = 16 / narrower_bytes, chunk_pieces = chunk_values * input_bytes / 16;
    if ((((nk_size_t)x) | x_stride) & (input_bytes - 1) || (((nk_size_t)y) | y_stride) & (output_bytes - 1) ||
        ((nk_size_t)gamma & 3))
        return nk_misaligned_k;
    nk_each_rmsnorm_arguments_t arguments;
    arguments.x = (unsigned char const *)x, arguments.gamma = gamma, arguments.y = (unsigned char *)y;
    arguments.groups = groups, arguments.columns = columns, arguments.vectors = rows * groups;
    arguments.x_stride = x_stride, arguments.y_stride = y_stride, arguments.epsilon = epsilon;
    if (arguments.vectors == 0 || columns == 0) return nk_success_k;
    nk_size_t const chunks = nk_size_divide_round_up_(columns, chunk_values);
    nk_size_t const kept_chunks = nk_each_kept_pieces_simt_k / chunk_pieces;
    nk_size_t threads = nk_size_round_up_to_multiple_(nk_size_divide_round_up_(chunks, kept_chunks),
                                                      nk_each_team_lanes_simt_k);
    if (threads > nk_each_threads_simt_k) threads = nk_each_threads_simt_k;
    return nk_each_launch_cuda_(kernel, (unsigned)threads, arguments.vectors, &arguments, stream);
}

nk_define_each_rmscast_block_scaled_simt_(nvfp4, cuda)
nk_define_each_rmscast_block_scaled_simt_(mxfp4, cuda)
nk_define_each_rmscast_block_scaled_simt_(mxfp6e2m3, cuda)
nk_define_each_rmscast_block_scaled_simt_(mxfp6e3m2, cuda)
nk_define_each_rmscast_block_scaled_simt_(mxfp8e4m3, cuda)
nk_define_each_rmscast_block_scaled_simt_(mxfp8e5m2, cuda)
nk_define_each_rmscast_block_scaled_simt_(mxint8, cuda)

#if NUMKONG_TARGET_CUDA
#if NUMKONG_FAMILY_EACH
#if NUMKONG_DTYPE_F64
nk_define_each_add_entries_simt_(f64, f64, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_scale_entries_simt_(f64, f64, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_blend_entries_simt_(f64, f64, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_fma_entries_simt_(f64, f64, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
#endif
#if NUMKONG_DTYPE_F32
nk_define_each_add_entries_simt_(f32, f32, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_scale_entries_simt_(f32, f32, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_blend_entries_simt_(f32, f32, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_fma_entries_simt_(f32, f32, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_rmsnorm_entries_simt_(rmsnorm, f32, f32, nk_f64_t, nk_f32_t, cuda, cuda, nk_f64_mul_rn_cuda_,
                                     nk_shuffle_xor_f64_cuda_, nk_each_rms_scale_f64_simt_,
                                     nk_each_inverse_rms_f64_to_f32_simt_, nk_each_rmsnorm_chunk_f32_simt_,
                                     nk_assign_from_to_, nk_assign_from_to_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f64, f32, nk_f64_t, nk_f64_t, cuda, cuda, nk_f64_mul_rn_cuda_,
                                     nk_shuffle_xor_f64_cuda_, nk_each_rms_scale_f64_simt_,
                                     nk_each_inverse_rms_f64_simt_, nk_each_rmscast_chunk_f32_simt_, nk_assign_from_to_,
                                     nk_f64_to_f32_simt_)
nk_define_each_swiglu_entries_simt_(f32, cuda, cuda, nk_assign_from_to_, nk_assign_from_to_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_each_add_entries_simt_(f16, f32, cuda, cuda, nk_f16_to_f32_simt_, nk_f32_to_f16_simt_)
nk_define_each_scale_entries_simt_(f16, f32, cuda, cuda, nk_f16_to_f32_simt_, nk_f32_to_f16_simt_)
nk_define_each_blend_entries_simt_(f16, f32, cuda, cuda, nk_f16_to_f32_simt_, nk_f32_to_f16_simt_)
nk_define_each_fma_entries_simt_(f16, f32, cuda, cuda, nk_f16_to_f32_simt_, nk_f32_to_f16_simt_)
nk_define_each_rmsnorm_entries_simt_(rmsnorm, f16, f16, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmsnorm_chunk_f16_simt_,
                                     nk_f16_to_f32_simt_, nk_f32_to_f16_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f32, f16, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmscast_chunk_f16_simt_, nk_assign_from_to_,
                                     nk_f32_to_f16_simt_)
nk_define_each_swiglu_entries_simt_(f16, cuda, cuda, nk_f16_to_f32_simt_, nk_f32_to_f16_simt_)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_each_add_entries_simt_(bf16, f32, cuda, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
nk_define_each_scale_entries_simt_(bf16, f32, cuda, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
nk_define_each_blend_entries_simt_(bf16, f32, cuda, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
nk_define_each_fma_entries_simt_(bf16, f32, cuda, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
nk_define_each_rmsnorm_entries_simt_(rmsnorm, bf16, bf16, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmsnorm_chunk_bf16_simt_,
                                     nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f32, bf16, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmscast_chunk_bf16_simt_,
                                     nk_assign_from_to_, nk_f32_to_bf16_simt_)
nk_define_each_swiglu_entries_simt_(bf16, cuda, cuda, nk_bf16_to_f32_simt_, nk_f32_to_bf16_simt_)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_each_add_entries_simt_(e4m3, f32, cuda, cuda, nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
nk_define_each_scale_entries_simt_(e4m3, f32, cuda, cuda, nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
nk_define_each_blend_entries_simt_(e4m3, f32, cuda, cuda, nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
nk_define_each_fma_entries_simt_(e4m3, f32, cuda, cuda, nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
nk_define_each_rmsnorm_entries_simt_(rmsnorm, e4m3, e4m3, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmsnorm_chunk_e4m3_simt_,
                                     nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f32, e4m3, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmscast_chunk_e4m3_simt_,
                                     nk_assign_from_to_, nk_f32_to_e4m3_simt_)
nk_define_each_swiglu_entries_simt_(e4m3, cuda, cuda, nk_e4m3_to_f32_simt_, nk_f32_to_e4m3_simt_)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_each_add_entries_simt_(e5m2, f32, cuda, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_simt_)
nk_define_each_scale_entries_simt_(e5m2, f32, cuda, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_simt_)
nk_define_each_blend_entries_simt_(e5m2, f32, cuda, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_simt_)
nk_define_each_fma_entries_simt_(e5m2, f32, cuda, cuda, nk_e5m2_to_f32_simt_, nk_f32_to_e5m2_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f32, e5m2, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmscast_chunk_e5m2_simt_,
                                     nk_assign_from_to_, nk_f32_to_e5m2_simt_)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_each_add_entries_simt_(e2m3, f32, cuda, cuda, nk_e2m3_to_f32_simt_, nk_f32_to_e2m3_simt_)
nk_define_each_scale_entries_simt_(e2m3, f32, cuda, cuda, nk_e2m3_to_f32_simt_, nk_f32_to_e2m3_simt_)
nk_define_each_blend_entries_simt_(e2m3, f32, cuda, cuda, nk_e2m3_to_f32_simt_, nk_f32_to_e2m3_simt_)
nk_define_each_fma_entries_simt_(e2m3, f32, cuda, cuda, nk_e2m3_to_f32_simt_, nk_f32_to_e2m3_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f32, e2m3, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmscast_chunk_e2m3_simt_,
                                     nk_assign_from_to_, nk_f32_to_e2m3_simt_)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_each_add_entries_simt_(e3m2, f32, cuda, cuda, nk_e3m2_to_f32_simt_, nk_f32_to_e3m2_simt_)
nk_define_each_scale_entries_simt_(e3m2, f32, cuda, cuda, nk_e3m2_to_f32_simt_, nk_f32_to_e3m2_simt_)
nk_define_each_blend_entries_simt_(e3m2, f32, cuda, cuda, nk_e3m2_to_f32_simt_, nk_f32_to_e3m2_simt_)
nk_define_each_fma_entries_simt_(e3m2, f32, cuda, cuda, nk_e3m2_to_f32_simt_, nk_f32_to_e3m2_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, f32, e3m2, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_f32_simt_, nk_each_rmscast_chunk_e3m2_simt_,
                                     nk_assign_from_to_, nk_f32_to_e3m2_simt_)
#endif
#if NUMKONG_DTYPE_I8
nk_define_each_add_entries_simt_(i8, i64, cuda, cuda, nk_assign_from_to_, nk_i64_to_i8_serial_)
nk_define_each_scale_entries_simt_(i8, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_i8_simt_)
nk_define_each_blend_entries_simt_(i8, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_i8_simt_)
nk_define_each_fma_entries_simt_(i8, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_i8_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, i32, i8, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_integer_simt_, nk_each_rmscast_chunk_i8_simt_,
                                     nk_assign_from_to_, nk_f32_to_i8_simt_)
#endif
#if NUMKONG_DTYPE_U8
nk_define_each_add_entries_simt_(u8, i64, cuda, cuda, nk_assign_from_to_, nk_i64_to_u8_serial_)
nk_define_each_scale_entries_simt_(u8, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_u8_simt_)
nk_define_each_blend_entries_simt_(u8, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_u8_simt_)
nk_define_each_fma_entries_simt_(u8, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_u8_simt_)
nk_define_each_rmsnorm_entries_simt_(rmscast, u32, u8, nk_f32_t, nk_f32_t, cuda, cuda, nk_f32_mul_rn_cuda_,
                                     nk_shuffle_xor_f32_cuda_, nk_each_rms_scale_f32_simt_,
                                     nk_each_inverse_rms_integer_simt_, nk_each_rmscast_chunk_u8_simt_,
                                     nk_assign_from_to_, nk_f32_to_u8_simt_)
#endif
#if NUMKONG_DTYPE_I16
nk_define_each_add_entries_simt_(i16, i64, cuda, cuda, nk_assign_from_to_, nk_i64_to_i16_serial_)
nk_define_each_scale_entries_simt_(i16, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_i16_simt_)
nk_define_each_blend_entries_simt_(i16, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_i16_simt_)
nk_define_each_fma_entries_simt_(i16, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_i16_simt_)
#endif
#if NUMKONG_DTYPE_U16
nk_define_each_add_entries_simt_(u16, i64, cuda, cuda, nk_assign_from_to_, nk_i64_to_u16_serial_)
nk_define_each_scale_entries_simt_(u16, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_u16_simt_)
nk_define_each_blend_entries_simt_(u16, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_u16_simt_)
nk_define_each_fma_entries_simt_(u16, f32, cuda, cuda, nk_assign_from_to_, nk_f32_to_u16_simt_)
#endif
#if NUMKONG_DTYPE_I32
nk_define_each_add_entries_simt_(i32, i64, cuda, cuda, nk_assign_from_to_, nk_i64_to_i32_serial_)
nk_define_each_scale_entries_simt_(i32, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_i32_simt_)
nk_define_each_blend_entries_simt_(i32, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_i32_simt_)
nk_define_each_fma_entries_simt_(i32, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_i32_simt_)
#endif
#if NUMKONG_DTYPE_U32
nk_define_each_add_entries_simt_(u32, i64, cuda, cuda, nk_assign_from_to_, nk_i64_to_u32_serial_)
nk_define_each_scale_entries_simt_(u32, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_u32_simt_)
nk_define_each_blend_entries_simt_(u32, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_u32_simt_)
nk_define_each_fma_entries_simt_(u32, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_u32_simt_)
#endif
#if NUMKONG_DTYPE_I64
nk_define_each_add_saturating_entries_simt_(i64, cuda, cuda)
nk_define_each_scale_entries_simt_(i64, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_i64_simt_)
nk_define_each_blend_entries_simt_(i64, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_i64_simt_)
nk_define_each_fma_entries_simt_(i64, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_i64_simt_)
#endif
#if NUMKONG_DTYPE_U64
nk_define_each_add_saturating_entries_simt_(u64, cuda, cuda)
nk_define_each_scale_entries_simt_(u64, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_u64_simt_)
nk_define_each_blend_entries_simt_(u64, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_u64_simt_)
nk_define_each_fma_entries_simt_(u64, f64, cuda, cuda, nk_assign_from_to_, nk_f64_to_u64_simt_)
#endif
#if NUMKONG_DTYPE_F32C
nk_define_each_complex_entries_simt_(f32c, f32, cuda, cuda, nk_each_product_f32c_simt_)
#endif
#if NUMKONG_DTYPE_F64C
nk_define_each_complex_entries_simt_(f64c, f64, cuda, cuda, nk_each_product_f64c_simt_)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_each_rmscast_block_scaled_entries_simt_(nvfp4, cuda, cuda, y->tensor_scale)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_each_rmscast_block_scaled_entries_simt_(mxfp4, cuda, cuda, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_each_rmscast_block_scaled_entries_simt_(mxfp6e2m3, cuda, cuda, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_each_rmscast_block_scaled_entries_simt_(mxfp6e3m2, cuda, cuda, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_each_rmscast_block_scaled_entries_simt_(mxfp8e4m3, cuda, cuda, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_each_rmscast_block_scaled_entries_simt_(mxfp8e5m2, cuda, cuda, NUMKONG_NULL)
#endif
#if NUMKONG_DTYPE_MXINT8
nk_define_each_rmscast_block_scaled_entries_simt_(mxint8, cuda, cuda, NUMKONG_NULL)
#endif
#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_EACH_CUDA_CUH
