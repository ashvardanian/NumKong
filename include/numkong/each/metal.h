/**
 *  @file include/numkong/each/metal.h
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Element-wise scales, sums, blends, FMAs, SwiGLU, grouped RMSNorm and its downcasting form
 *      on the SIMT cores of every Apple GPU, launched from C.
 *
 *  @sa c/numkong/each.h
 *  @sa include/numkong/each/metal.metal, the kernels this embeds
 *  @sa include/numkong/each/cuda.cuh, the CUDA sibling
 *
 *  Every signature matches the @c cuda capability's, with an @c id<MTLCommandQueue> as the stream.
 *  Each launcher picks the kernel for a present or missing @c up or @c gamma.
 *
 *  Each launcher writes its operands' GPU addresses into the kernel's launch record, the one buffer
 *  slot it binds, and keeps their allocations resident for the call through @c useResource.
 */
#ifndef NUMKONG_EACH_METAL_H
#define NUMKONG_EACH_METAL_H

#if NUMKONG_ARCH_METAL_
#include "numkong/metal.h" // `nk_metal_call_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_each_source_metal_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/cast/metal.metal" suffix(, )
#embed "numkong/each/metal.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

/** Threads of a SwiGLU threadgroup, and the most an RMSNorm one takes, as in the kernels. */
enum { nk_each_threads_metal_k = 256 };

/** The launch record of SwiGLU, laid out as the kernels' record of the same name. It opens with
 *  the GPU addresses of the operands, and @c up is 0 when absent, as only the ungated kernels take
 *  it, which run plain SiLU. */
typedef struct {
    nk_u64_t gate, up, y;
    nk_u64_t gate_stride, up_stride, y_stride;
    nk_u32_t columns;
    nk_f32_t gate_scale, output_scale;
} nk_each_swiglu_arguments_metal_t;

/** The launch record of RMSNorm, laid out as the kernels' record of the same name. It opens with
 *  the GPU addresses of the operands, and @c gamma is 0 when absent, as only the unscaled kernels
 *  take it, which run plain RMS. A block-scaled @c y also names its block scales, their row stride
 *  in bytes, and its tensor scale, 0 when absent. */
typedef struct {
    nk_u64_t x, gamma, y;
    nk_u64_t x_stride, y_stride;
    nk_u32_t columns;
    nk_f32_t epsilon;
    nk_u64_t y_scales, y_scales_stride, y_tensor_scale;
} nk_each_rmsnorm_arguments_metal_t;

/** The launch record of an element-wise sum, scale, blend or FMA, laid out as the kernels' record
 *  of the same name, with 0 for the address of an operand the verb doesn't take. */
typedef struct {
    nk_u64_t a, b, c, alpha, beta, result;
    nk_u64_t count;
} nk_each_elementwise_arguments_metal_t;

nk_static_assert_(sizeof(nk_each_swiglu_arguments_metal_t) == 64, nk_each_swiglu_arguments_metal_must_be_64_bytes);
nk_static_assert_(sizeof(nk_each_rmsnorm_arguments_metal_t) == 72, nk_each_rmsnorm_arguments_metal_must_be_72_bytes);
nk_static_assert_(sizeof(nk_each_elementwise_arguments_metal_t) == 56,
                  nk_each_elementwise_arguments_metal_must_be_56_bytes);
nk_static_assert_(offsetof(nk_each_swiglu_arguments_metal_t, gate_stride) == 24,
                  nk_each_swiglu_arguments_metal_must_open_with_3_addresses);
nk_static_assert_(offsetof(nk_each_rmsnorm_arguments_metal_t, x_stride) == 24,
                  nk_each_rmsnorm_arguments_metal_must_open_with_3_addresses);
nk_static_assert_(offsetof(nk_each_rmsnorm_arguments_metal_t, y_scales) == 48,
                  nk_each_rmsnorm_arguments_metal_must_follow_the_plain_record_with_the_scales);
nk_static_assert_(offsetof(nk_each_elementwise_arguments_metal_t, count) == 48,
                  nk_each_elementwise_arguments_metal_must_open_with_6_addresses);

/** Validates the contract and encodes @p kernel over @p n values of @p value_bytes each, aligned to
 *  @p part_bytes, from the first @p inputs of @p a, @p b and @p c, one thread per 16-byte chunk.
 *  α and β take @p scale_bytes each, or 0 for a verb without them. */
NUMKONG_INLINE nk_status_t nk_each_elementwise_launch_metal_(char const *kernel, nk_size_t value_bytes,
                                                             nk_size_t part_bytes, nk_size_t inputs,
                                                             nk_size_t scale_bytes, void const *a, void const *b,
                                                             void const *c, void const *alpha, void const *beta,
                                                             nk_size_t n, void *result, nk_stream_t stream) {
    if (((((nk_size_t)a) | ((nk_size_t)b) | ((nk_size_t)c) | ((nk_size_t)result)) & (part_bytes - 1)) ||
        (((nk_size_t)alpha) | ((nk_size_t)beta)) & 3)
        return nk_misaligned_k;
    if (n == 0) return nk_success_k;
    nk_size_t bytes;
    nk_size_t const chunks = nk_size_divide_round_up_(n, 16 / value_bytes);
    if (chunks > 0xFFFFFFFFu || !nk_size_mul_checked_(n, value_bytes, &bytes)) return nk_unexpected_dimensions_k;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    void const *const operands[6] = {a, b, c, alpha, beta, result};
    nk_size_t const spans[6] = {bytes, inputs > 1 ? bytes : 0, inputs > 2 ? bytes : 0, scale_bytes, scale_bytes, bytes};
    nk_u64_t addresses[6] = {0, 0, 0, 0, 0, 0};
    for (nk_size_t index = 0; index != 6; ++index) {
        if (!spans[index]) continue;
        nk_size_t offset = 0;
        void *const buffer = nk_resolve_metal_(&call, operands[index], spans[index], &offset);
        if (!buffer) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
        addresses[index] = nk_count_metal_(buffer, "gpuAddress") + offset;
    }
    void *const pipeline = nk_pipeline_metal_(call.context, nk_each_source_metal_, kernel);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    nk_each_elementwise_arguments_metal_t arguments;
    arguments.a = addresses[0], arguments.b = addresses[1], arguments.c = addresses[2];
    arguments.alpha = addresses[3], arguments.beta = addresses[4], arguments.result = addresses[5];
    arguments.count = n;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_metal_size_t const grid = {nk_size_divide_round_up_(chunks, nk_each_threads_metal_k), 1, 1};
    nk_metal_size_t const group = {nk_each_threads_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, grid, group);
}

/** Validates the contract and encodes SwiGLU, one thread per 16-byte chunk of a row, through
 *  @p gated_kernel, or @p ungated_kernel when @p up is NULL. */
NUMKONG_INLINE nk_status_t nk_each_swiglu_launch_metal_(char const *gated_kernel, char const *ungated_kernel,
                                                        nk_size_t value_bytes, void const *gate, void const *up,
                                                        void *y, nk_size_t rows, nk_size_t columns,
                                                        nk_size_t gate_stride, nk_size_t up_stride, nk_size_t y_stride,
                                                        nk_f32_t gate_scale, nk_f32_t output_scale,
                                                        nk_stream_t stream) {
    if ((((nk_size_t)gate) | gate_stride | ((nk_size_t)up) | (up ? up_stride : 0) | ((nk_size_t)y) | y_stride) &
        (value_bytes - 1))
        return nk_misaligned_k;
    if (rows == 0 || columns == 0) return nk_success_k;
    nk_size_t row_bytes, gate_bytes, up_bytes = 0, y_bytes;
    if (rows > 0xFFFFFFFFu || columns > 0xFFFFFFFFu || !nk_size_mul_checked_(columns, value_bytes, &row_bytes) ||
        !nk_size_span_checked_(rows, gate_stride, row_bytes, &gate_bytes) ||
        (up && !nk_size_span_checked_(rows, up_stride, row_bytes, &up_bytes)) ||
        !nk_size_span_checked_(rows, y_stride, row_bytes, &y_bytes))
        return nk_unexpected_dimensions_k;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t gate_offset = 0, up_offset = 0, y_offset = 0;
    void *const gate_buffer = nk_resolve_metal_(&call, gate, gate_bytes, &gate_offset);
    void *const up_buffer = up ? nk_resolve_metal_(&call, up, up_bytes, &up_offset) : NUMKONG_NULL;
    void *const y_buffer = nk_resolve_metal_(&call, y, y_bytes, &y_offset);
    if (!gate_buffer || (up && !up_buffer) || !y_buffer) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_each_source_metal_, up ? gated_kernel : ungated_kernel);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    nk_each_swiglu_arguments_metal_t arguments;
    arguments.gate = nk_count_metal_(gate_buffer, "gpuAddress") + gate_offset;
    arguments.up = up ? nk_count_metal_(up_buffer, "gpuAddress") + up_offset : 0;
    arguments.y = nk_count_metal_(y_buffer, "gpuAddress") + y_offset;
    arguments.gate_stride = gate_stride, arguments.up_stride = up_stride, arguments.y_stride = y_stride;
    arguments.columns = (nk_u32_t)columns, arguments.gate_scale = gate_scale, arguments.output_scale = output_scale;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_size_t const chunks = nk_size_divide_round_up_(columns, 16 / value_bytes);
    nk_metal_size_t const grid = {nk_size_divide_round_up_(chunks, nk_each_threads_metal_k), rows, 1};
    nk_metal_size_t const group = {nk_each_threads_metal_k, 1, 1};
    return nk_dispatch_metal_(&call, grid, group);
}

/** Validates the contract and encodes RMSNorm of @p input_bytes values into @p output_bytes for
 *  every @p block_values outputs, one threadgroup per vector, sized to the 16-byte chunks of its
 *  output or to its blocks, through @p scaled_kernel, or @p unscaled_kernel when @p gamma is NULL.
 *  Plain outputs take blocks of one value, and a block-scaled one also its @p y_scales, a row of
 *  them for every row of codes, and its optional @p y_tensor_scale. */
NUMKONG_INLINE nk_status_t nk_each_rmsnorm_launch_metal_(char const *scaled_kernel, char const *unscaled_kernel,
                                                         nk_size_t input_bytes, nk_size_t output_bytes,
                                                         nk_size_t block_values, void const *x, nk_f32_t const *gamma,
                                                         void *y, void *y_scales, nk_f32_t *y_tensor_scale,
                                                         nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                         nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                         nk_stream_t stream) {
    nk_size_t const y_alignment = block_values == 1 ? output_bytes : 1;
    if ((((nk_size_t)x) | x_stride) & (input_bytes - 1) || (((nk_size_t)y) | y_stride) & (y_alignment - 1) ||
        (((nk_size_t)gamma | (nk_size_t)y_tensor_scale) & 3))
        return nk_misaligned_k;
    if (columns % block_values || y_stride % output_bytes) return nk_unexpected_dimensions_k;
    if (rows == 0 || groups == 0 || columns == 0) return nk_success_k;
    nk_size_t vector_values, x_row_bytes, y_row_bytes, x_bytes, y_bytes, scales_bytes = 0, gamma_bytes;
    nk_size_t const scales_stride = y_stride / output_bytes;
    if (rows > 0xFFFFFFFFu || groups > 0xFFFFFFFFu / nk_each_threads_metal_k || columns > 0xFFFFFFFFu ||
        !nk_size_mul_checked_(groups, columns, &vector_values) ||
        !nk_size_mul_checked_(vector_values, input_bytes, &x_row_bytes) ||
        !nk_size_mul_checked_(vector_values / block_values, output_bytes, &y_row_bytes) ||
        !nk_size_span_checked_(rows, x_stride, x_row_bytes, &x_bytes) ||
        !nk_size_span_checked_(rows, y_stride, y_row_bytes, &y_bytes) ||
        (y_scales && !nk_size_span_checked_(rows, scales_stride, vector_values / block_values, &scales_bytes)) ||
        !nk_size_mul_checked_(columns, sizeof(nk_f32_t), &gamma_bytes))
        return nk_unexpected_dimensions_k;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t x_offset = 0, gamma_offset = 0, y_offset = 0, scales_offset = 0, tensor_scale_offset = 0;
    void *const x_buffer = nk_resolve_metal_(&call, x, x_bytes, &x_offset);
    void *const gamma_buffer = gamma ? nk_resolve_metal_(&call, gamma, gamma_bytes, &gamma_offset) : NUMKONG_NULL;
    void *const y_buffer = nk_resolve_metal_(&call, y, y_bytes, &y_offset);
    void *const scales_buffer = y_scales ? nk_resolve_metal_(&call, y_scales, scales_bytes, &scales_offset)
                                         : NUMKONG_NULL;
    void *const tensor_scale_buffer = y_tensor_scale ? nk_resolve_metal_(&call, y_tensor_scale, sizeof(nk_f32_t),
                                                                         &tensor_scale_offset)
                                                     : NUMKONG_NULL;
    if (!x_buffer || (gamma && !gamma_buffer) || !y_buffer || (y_scales && !scales_buffer) ||
        (y_tensor_scale && !tensor_scale_buffer))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_each_source_metal_,
                                              gamma ? scaled_kernel : unscaled_kernel);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    nk_each_rmsnorm_arguments_metal_t arguments;
    arguments.x = nk_count_metal_(x_buffer, "gpuAddress") + x_offset;
    arguments.gamma = gamma ? nk_count_metal_(gamma_buffer, "gpuAddress") + gamma_offset : 0;
    arguments.y = nk_count_metal_(y_buffer, "gpuAddress") + y_offset;
    arguments.x_stride = x_stride, arguments.y_stride = y_stride;
    arguments.columns = (nk_u32_t)columns, arguments.epsilon = epsilon;
    arguments.y_scales = y_scales ? nk_count_metal_(scales_buffer, "gpuAddress") + scales_offset : 0;
    arguments.y_scales_stride = scales_stride;
    arguments.y_tensor_scale = y_tensor_scale ? nk_count_metal_(tensor_scale_buffer, "gpuAddress") + tensor_scale_offset
                                              : 0;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_size_t const chunks = nk_size_divide_round_up_(columns, block_values > 1 ? block_values : 16 / output_bytes);
    nk_size_t const threads = chunks < nk_each_threads_metal_k ? nk_size_round_up_to_multiple_(chunks, 32)
                                                               : nk_each_threads_metal_k;
    nk_metal_size_t const grid = {groups, rows, 1}, group = {threads, 1, 1};
    return nk_dispatch_metal_(&call, grid, group);
}

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_EACH
#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_each_add_f32_metal(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_f32_metal_kernel_", sizeof(nk_f32_t), sizeof(nk_f32_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_f32_metal(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_f32_metal_kernel_", sizeof(nk_f32_t), sizeof(nk_f32_t), 1,
                                             sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_f32_metal(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_f32_metal_kernel_", sizeof(nk_f32_t), sizeof(nk_f32_t), 2,
                                             sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_f32_metal(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_f32_metal_kernel_", sizeof(nk_f32_t), sizeof(nk_f32_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_each_add_f16_metal(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_f16_metal_kernel_", sizeof(nk_f16_t), sizeof(nk_f16_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_f16_metal(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_f16_metal_kernel_", sizeof(nk_f16_t), sizeof(nk_f16_t), 1,
                                             sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_f16_metal(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_f16_metal_kernel_", sizeof(nk_f16_t), sizeof(nk_f16_t), 2,
                                             sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_f16_metal(nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_f16_metal_kernel_", sizeof(nk_f16_t), sizeof(nk_f16_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_BF16
NUMKONG_API nk_status_t nk_each_add_bf16_metal(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_bf16_metal_kernel_", sizeof(nk_bf16_t), sizeof(nk_bf16_t), 2,
                                             0, a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_bf16_metal(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_bf16_metal_kernel_", sizeof(nk_bf16_t), sizeof(nk_bf16_t),
                                             1, sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_bf16_metal(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                 nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_bf16_metal_kernel_", sizeof(nk_bf16_t), sizeof(nk_bf16_t),
                                             2, sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_bf16_metal(nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_bf16_metal_kernel_", sizeof(nk_bf16_t), sizeof(nk_bf16_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_E4M3
NUMKONG_API nk_status_t nk_each_add_e4m3_metal(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_e4m3_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_e4m3_metal_kernel_", sizeof(nk_e4m3_t), sizeof(nk_e4m3_t), 2,
                                             0, a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_e4m3_metal(nk_e4m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e4m3_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_e4m3_metal_kernel_", sizeof(nk_e4m3_t), sizeof(nk_e4m3_t),
                                             1, sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_e4m3_metal(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                                 nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_e4m3_metal_kernel_", sizeof(nk_e4m3_t), sizeof(nk_e4m3_t),
                                             2, sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_e4m3_metal(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_e4m3_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e4m3_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_e4m3_metal_kernel_", sizeof(nk_e4m3_t), sizeof(nk_e4m3_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_E5M2
NUMKONG_API nk_status_t nk_each_add_e5m2_metal(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_e5m2_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_e5m2_metal_kernel_", sizeof(nk_e5m2_t), sizeof(nk_e5m2_t), 2,
                                             0, a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_e5m2_metal(nk_e5m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e5m2_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_e5m2_metal_kernel_", sizeof(nk_e5m2_t), sizeof(nk_e5m2_t),
                                             1, sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_e5m2_metal(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                                 nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_e5m2_metal_kernel_", sizeof(nk_e5m2_t), sizeof(nk_e5m2_t),
                                             2, sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_e5m2_metal(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_e5m2_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e5m2_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_e5m2_metal_kernel_", sizeof(nk_e5m2_t), sizeof(nk_e5m2_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_E2M3
NUMKONG_API nk_status_t nk_each_add_e2m3_metal(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_e2m3_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_e2m3_metal_kernel_", sizeof(nk_e2m3_t), sizeof(nk_e2m3_t), 2,
                                             0, a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_e2m3_metal(nk_e2m3_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e2m3_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_e2m3_metal_kernel_", sizeof(nk_e2m3_t), sizeof(nk_e2m3_t),
                                             1, sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_e2m3_metal(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                                 nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_e2m3_metal_kernel_", sizeof(nk_e2m3_t), sizeof(nk_e2m3_t),
                                             2, sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_e2m3_metal(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_e2m3_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e2m3_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_e2m3_metal_kernel_", sizeof(nk_e2m3_t), sizeof(nk_e2m3_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_E3M2
NUMKONG_API nk_status_t nk_each_add_e3m2_metal(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_e3m2_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_e3m2_metal_kernel_", sizeof(nk_e3m2_t), sizeof(nk_e3m2_t), 2,
                                             0, a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_e3m2_metal(nk_e3m2_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                 nk_f32_t const *beta, nk_e3m2_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_e3m2_metal_kernel_", sizeof(nk_e3m2_t), sizeof(nk_e3m2_t),
                                             1, sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_e3m2_metal(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                 nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                                 nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_e3m2_metal_kernel_", sizeof(nk_e3m2_t), sizeof(nk_e3m2_t),
                                             2, sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_e3m2_metal(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_e3m2_t const *c, nk_size_t n,
                                               nk_f32_t const *alpha, nk_f32_t const *beta, nk_e3m2_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_e3m2_metal_kernel_", sizeof(nk_e3m2_t), sizeof(nk_e3m2_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_I8
NUMKONG_API nk_status_t nk_each_add_i8_metal(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                             nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_i8_metal_kernel_", sizeof(nk_i8_t), sizeof(nk_i8_t), 2, 0, a,
                                             b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_i8_metal(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_i8_metal_kernel_", sizeof(nk_i8_t), sizeof(nk_i8_t), 1,
                                             sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_i8_metal(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_i8_metal_kernel_", sizeof(nk_i8_t), sizeof(nk_i8_t), 2,
                                             sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_i8_metal(nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                             nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_i8_metal_kernel_", sizeof(nk_i8_t), sizeof(nk_i8_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_U8
NUMKONG_API nk_status_t nk_each_add_u8_metal(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                             nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_u8_metal_kernel_", sizeof(nk_u8_t), sizeof(nk_u8_t), 2, 0, a,
                                             b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_u8_metal(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_u8_metal_kernel_", sizeof(nk_u8_t), sizeof(nk_u8_t), 1,
                                             sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_u8_metal(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                               nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_u8_metal_kernel_", sizeof(nk_u8_t), sizeof(nk_u8_t), 2,
                                             sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_u8_metal(nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, nk_size_t n,
                                             nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                             nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_u8_metal_kernel_", sizeof(nk_u8_t), sizeof(nk_u8_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_I16
NUMKONG_API nk_status_t nk_each_add_i16_metal(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n, nk_i16_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_i16_metal_kernel_", sizeof(nk_i16_t), sizeof(nk_i16_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_i16_metal(nk_i16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_i16_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_i16_metal_kernel_", sizeof(nk_i16_t), sizeof(nk_i16_t), 1,
                                             sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_i16_metal(nk_i16_t const *a, nk_i16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                                nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_i16_metal_kernel_", sizeof(nk_i16_t), sizeof(nk_i16_t), 2,
                                             sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_i16_metal(nk_i16_t const *a, nk_i16_t const *b, nk_i16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_i16_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_i16_metal_kernel_", sizeof(nk_i16_t), sizeof(nk_i16_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_U16
NUMKONG_API nk_status_t nk_each_add_u16_metal(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n, nk_u16_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_u16_metal_kernel_", sizeof(nk_u16_t), sizeof(nk_u16_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_u16_metal(nk_u16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                nk_f32_t const *beta, nk_u16_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_u16_metal_kernel_", sizeof(nk_u16_t), sizeof(nk_u16_t), 1,
                                             sizeof(nk_f32_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_u16_metal(nk_u16_t const *a, nk_u16_t const *b, nk_size_t n,
                                                nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                                nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_u16_metal_kernel_", sizeof(nk_u16_t), sizeof(nk_u16_t), 2,
                                             sizeof(nk_f32_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_u16_metal(nk_u16_t const *a, nk_u16_t const *b, nk_u16_t const *c, nk_size_t n,
                                              nk_f32_t const *alpha, nk_f32_t const *beta, nk_u16_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_u16_metal_kernel_", sizeof(nk_u16_t), sizeof(nk_u16_t), 3,
                                             sizeof(nk_f32_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_I32
NUMKONG_API nk_status_t nk_each_add_i32_metal(nk_i32_t const *a, nk_i32_t const *b, nk_size_t n, nk_i32_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_i32_metal_kernel_", sizeof(nk_i32_t), sizeof(nk_i32_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_U32
NUMKONG_API nk_status_t nk_each_add_u32_metal(nk_u32_t const *a, nk_u32_t const *b, nk_size_t n, nk_u32_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_u32_metal_kernel_", sizeof(nk_u32_t), sizeof(nk_u32_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_I64
NUMKONG_API nk_status_t nk_each_add_i64_metal(nk_i64_t const *a, nk_i64_t const *b, nk_size_t n, nk_i64_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_i64_metal_kernel_", sizeof(nk_i64_t), sizeof(nk_i64_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_U64
NUMKONG_API nk_status_t nk_each_add_u64_metal(nk_u64_t const *a, nk_u64_t const *b, nk_size_t n, nk_u64_t *result,
                                              nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_u64_metal_kernel_", sizeof(nk_u64_t), sizeof(nk_u64_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_F32C
NUMKONG_API nk_status_t nk_each_add_f32c_metal(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f32c_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_add_f32_metal_kernel_", sizeof(nk_f32_t), sizeof(nk_f32_t), 2, 0,
                                             a, b, NUMKONG_NULL, NUMKONG_NULL, NUMKONG_NULL, 2 * n, result, stream);
}
NUMKONG_API nk_status_t nk_each_scale_f32c_metal(nk_f32c_t const *a, nk_size_t n, nk_f32c_t const *alpha,
                                                 nk_f32c_t const *beta, nk_f32c_t *result, nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_scale_f32c_metal_kernel_", sizeof(nk_f32c_t), sizeof(nk_f32_t), 1,
                                             sizeof(nk_f32c_t), a, NUMKONG_NULL, NUMKONG_NULL, alpha, beta, n, result,
                                             stream);
}
NUMKONG_API nk_status_t nk_each_blend_f32c_metal(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n,
                                                 nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                                 nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_blend_f32c_metal_kernel_", sizeof(nk_f32c_t), sizeof(nk_f32_t), 2,
                                             sizeof(nk_f32c_t), a, b, NUMKONG_NULL, alpha, beta, n, result, stream);
}
NUMKONG_API nk_status_t nk_each_fma_f32c_metal(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c, nk_size_t n,
                                               nk_f32c_t const *alpha, nk_f32c_t const *beta, nk_f32c_t *result,
                                               nk_stream_t stream) {
    return nk_each_elementwise_launch_metal_("nk_each_fma_f32c_metal_kernel_", sizeof(nk_f32c_t), sizeof(nk_f32_t), 3,
                                             sizeof(nk_f32c_t), a, b, c, alpha, beta, n, result, stream);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_each_swiglu_f32_metal(nk_f32_t const *gate, nk_f32_t const *up, nk_f32_t *y, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                 nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                 nk_stream_t stream) {
    return nk_each_swiglu_launch_metal_("nk_each_swiglu_gated_f32_metal_kernel_",
                                        "nk_each_swiglu_ungated_f32_metal_kernel_", sizeof(nk_f32_t), gate, up, y, rows,
                                        columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_each_swiglu_f16_metal(nk_f16_t const *gate, nk_f16_t const *up, nk_f16_t *y, nk_size_t rows,
                                                 nk_size_t columns, nk_size_t gate_stride, nk_size_t up_stride,
                                                 nk_size_t y_stride, nk_f32_t gate_scale, nk_f32_t output_scale,
                                                 nk_stream_t stream) {
    return nk_each_swiglu_launch_metal_("nk_each_swiglu_gated_f16_metal_kernel_",
                                        "nk_each_swiglu_ungated_f16_metal_kernel_", sizeof(nk_f16_t), gate, up, y, rows,
                                        columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream);
}
#endif

#if NUMKONG_DTYPE_BF16
NUMKONG_API nk_status_t nk_each_swiglu_bf16_metal(nk_bf16_t const *gate, nk_bf16_t const *up, nk_bf16_t *y,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                  nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                  nk_f32_t output_scale, nk_stream_t stream) {
    return nk_each_swiglu_launch_metal_(
        "nk_each_swiglu_gated_bf16_metal_kernel_", "nk_each_swiglu_ungated_bf16_metal_kernel_", sizeof(nk_bf16_t), gate,
        up, y, rows, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream);
}
#endif

#if NUMKONG_DTYPE_E4M3
NUMKONG_API nk_status_t nk_each_swiglu_e4m3_metal(nk_e4m3_t const *gate, nk_e4m3_t const *up, nk_e4m3_t *y,
                                                  nk_size_t rows, nk_size_t columns, nk_size_t gate_stride,
                                                  nk_size_t up_stride, nk_size_t y_stride, nk_f32_t gate_scale,
                                                  nk_f32_t output_scale, nk_stream_t stream) {
    return nk_each_swiglu_launch_metal_(
        "nk_each_swiglu_gated_e4m3_metal_kernel_", "nk_each_swiglu_ungated_e4m3_metal_kernel_", sizeof(nk_e4m3_t), gate,
        up, y, rows, columns, gate_stride, up_stride, y_stride, gate_scale, output_scale, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_each_rmsnorm_f16_metal(nk_f16_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                  nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmsnorm_scaled_f16_metal_kernel_",
                                         "nk_each_rmsnorm_unscaled_f16_metal_kernel_", sizeof(nk_f16_t),
                                         sizeof(nk_f16_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_BF16
NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_metal(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmsnorm_scaled_bf16_metal_kernel_",
                                         "nk_each_rmsnorm_unscaled_bf16_metal_kernel_", sizeof(nk_bf16_t),
                                         sizeof(nk_bf16_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_E4M3
NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_metal(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmsnorm_scaled_e4m3_metal_kernel_",
                                         "nk_each_rmsnorm_unscaled_e4m3_metal_kernel_", sizeof(nk_e4m3_t),
                                         sizeof(nk_e4m3_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_BF16
NUMKONG_API nk_status_t nk_each_rmscast_bf16_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_bf16_metal_kernel_",
                                         "nk_each_rmscast_unscaled_bf16_metal_kernel_", sizeof(nk_f32_t),
                                         sizeof(nk_bf16_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_each_rmscast_f16_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_f16_t *y, nk_size_t rows,
                                                  nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                  nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_f16_metal_kernel_",
                                         "nk_each_rmscast_unscaled_f16_metal_kernel_", sizeof(nk_f32_t),
                                         sizeof(nk_f16_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_E4M3
NUMKONG_API nk_status_t nk_each_rmscast_e4m3_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_e4m3_metal_kernel_",
                                         "nk_each_rmscast_unscaled_e4m3_metal_kernel_", sizeof(nk_f32_t),
                                         sizeof(nk_e4m3_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_E5M2
NUMKONG_API nk_status_t nk_each_rmscast_e5m2_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e5m2_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_e5m2_metal_kernel_",
                                         "nk_each_rmscast_unscaled_e5m2_metal_kernel_", sizeof(nk_f32_t),
                                         sizeof(nk_e5m2_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_E2M3
NUMKONG_API nk_status_t nk_each_rmscast_e2m3_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e2m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_e2m3_metal_kernel_",
                                         "nk_each_rmscast_unscaled_e2m3_metal_kernel_", sizeof(nk_f32_t),
                                         sizeof(nk_e2m3_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_E3M2
NUMKONG_API nk_status_t nk_each_rmscast_e3m2_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_e3m2_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_e3m2_metal_kernel_",
                                         "nk_each_rmscast_unscaled_e3m2_metal_kernel_", sizeof(nk_f32_t),
                                         sizeof(nk_e3m2_t), 1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups,
                                         columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_I8
NUMKONG_API nk_status_t nk_each_rmscast_i8_metal(nk_i32_t const *x, nk_f32_t const *gamma, nk_i8_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_i8_metal_kernel_",
                                         "nk_each_rmscast_unscaled_i8_metal_kernel_", sizeof(nk_i32_t), sizeof(nk_i8_t),
                                         1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups, columns, x_stride,
                                         y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_U8
NUMKONG_API nk_status_t nk_each_rmscast_u8_metal(nk_u32_t const *x, nk_f32_t const *gamma, nk_u8_t *y, nk_size_t rows,
                                                 nk_size_t groups, nk_size_t columns, nk_size_t x_stride,
                                                 nk_size_t y_stride, nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_("nk_each_rmscast_scaled_u8_metal_kernel_",
                                         "nk_each_rmscast_unscaled_u8_metal_kernel_", sizeof(nk_u32_t), sizeof(nk_u8_t),
                                         1, x, gamma, y, NUMKONG_NULL, NUMKONG_NULL, rows, groups, columns, x_stride,
                                         y_stride, epsilon, stream);
}
#endif
#if NUMKONG_DTYPE_NVFP4
NUMKONG_API nk_status_t nk_each_rmscast_nvfp4_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_nvfp4_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_nvfp4_metal_kernel_", "nk_each_rmscast_unscaled_nvfp4_metal_kernel_", sizeof(nk_f32_t),
        nk_nvfp4().block_bytes, nk_nvfp4().block_size, x, gamma, y->elements, y->scales, y->tensor_scale, rows, groups,
        columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP4
NUMKONG_API nk_status_t nk_each_rmscast_mxfp4_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxfp4_ref_t const *y,
                                                    nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                    nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_mxfp4_metal_kernel_", "nk_each_rmscast_unscaled_mxfp4_metal_kernel_", sizeof(nk_f32_t),
        nk_mxfp4().block_bytes, nk_mxfp4().block_size, x, gamma, y->elements, y->scales, NUMKONG_NULL, rows, groups,
        columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e2m3_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp6e2m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_mxfp6e2m3_metal_kernel_", "nk_each_rmscast_unscaled_mxfp6e2m3_metal_kernel_",
        sizeof(nk_f32_t), nk_mxfp6e2m3().block_bytes, nk_mxfp6e2m3().block_size, x, gamma, y->elements, y->scales,
        NUMKONG_NULL, rows, groups, columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
NUMKONG_API nk_status_t nk_each_rmscast_mxfp6e3m2_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp6e3m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_mxfp6e3m2_metal_kernel_", "nk_each_rmscast_unscaled_mxfp6e3m2_metal_kernel_",
        sizeof(nk_f32_t), nk_mxfp6e3m2().block_bytes, nk_mxfp6e3m2().block_size, x, gamma, y->elements, y->scales,
        NUMKONG_NULL, rows, groups, columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e4m3_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp8e4m3_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_mxfp8e4m3_metal_kernel_", "nk_each_rmscast_unscaled_mxfp8e4m3_metal_kernel_",
        sizeof(nk_f32_t), nk_mxfp8e4m3().block_bytes, nk_mxfp8e4m3().block_size, x, gamma, y->elements, y->scales,
        NUMKONG_NULL, rows, groups, columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
NUMKONG_API nk_status_t nk_each_rmscast_mxfp8e5m2_metal(nk_f32_t const *x, nk_f32_t const *gamma,
                                                        nk_mxfp8e5m2_ref_t const *y, nk_size_t rows, nk_size_t groups,
                                                        nk_size_t columns, nk_size_t x_stride, nk_size_t y_stride,
                                                        nk_f32_t epsilon, nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_mxfp8e5m2_metal_kernel_", "nk_each_rmscast_unscaled_mxfp8e5m2_metal_kernel_",
        sizeof(nk_f32_t), nk_mxfp8e5m2().block_bytes, nk_mxfp8e5m2().block_size, x, gamma, y->elements, y->scales,
        NUMKONG_NULL, rows, groups, columns, x_stride, y_stride, epsilon, stream);
}
#endif

#if NUMKONG_DTYPE_MXINT8
NUMKONG_API nk_status_t nk_each_rmscast_mxint8_metal(nk_f32_t const *x, nk_f32_t const *gamma, nk_mxint8_ref_t const *y,
                                                     nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                     nk_stream_t stream) {
    return nk_each_rmsnorm_launch_metal_(
        "nk_each_rmscast_scaled_mxint8_metal_kernel_", "nk_each_rmscast_unscaled_mxint8_metal_kernel_",
        sizeof(nk_f32_t), nk_mxint8().block_bytes, nk_mxint8().block_size, x, gamma, y->elements, y->scales,
        NUMKONG_NULL, rows, groups, columns, x_stride, y_stride, epsilon, stream);
}
#endif
#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_EACH_METAL_H
