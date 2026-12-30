/**
 *  @file include/numkong/reduce/metal.h
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Moments and min/max with indices on the SIMT cores of every Apple GPU, launched from C.
 *
 *  @sa c/numkong/reduce.h
 *  @sa include/numkong/reduce/metal.metal, the kernels this embeds
 *  @sa include/numkong/reduce/cuda.cuh, the CUDA sibling
 *
 *  Every signature matches the @c cuda capability's, with an @c id<MTLCommandQueue> as the stream.
 *  F32 and F64 moments and the F64 min/max are missing, as Apple GPUs have no F64.
 */
#ifndef NUMKONG_REDUCE_METAL_H
#define NUMKONG_REDUCE_METAL_H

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
static char const nk_reduce_source_metal_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/reduce/metal.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

/** The most threads a threadgroup takes, as in the kernels, and the bytes that hold any kernel's
 *  partial of one group. */
enum { nk_reduce_threads_metal_k = 256, nk_reduce_partial_bytes_metal_k = 32 };

/** The launch record, laid out as the kernels' record of the same name. It opens with the GPU
 *  addresses of the operands, the indices staying 0 for moments, and @c partials stays 0 for the
 *  grid, then counts the threadgroups whose results the finishing thread merges. */
typedef struct {
    nk_u64_t data;
    nk_u64_t first, first_index;
    nk_u64_t second, second_index;
    nk_u64_t count, stride;
    nk_u32_t aligned, partials;
} nk_reduce_arguments_metal_t;

nk_static_assert_(sizeof(nk_reduce_arguments_metal_t) == 64, nk_reduce_arguments_metal_must_be_64_bytes);
nk_static_assert_(offsetof(nk_reduce_arguments_metal_t, count) == 40,
                  nk_reduce_arguments_metal_must_open_with_5_addresses);

/** The GPU address of the @p bytes at @p pointer, kept resident for @p call, or 0 when no block of
 *  the device holds them. */
NUMKONG_INLINE nk_u64_t nk_reduce_address_metal_(nk_metal_call_t *call, void const *pointer, nk_size_t bytes) {
    nk_size_t offset = 0;
    void *const buffer = nk_resolve_metal_(call, pointer, bytes, &offset);
    return buffer ? nk_count_metal_(buffer, "gpuAddress") + offset : 0;
}

/** Encodes @p groups threadgroups of @p pipeline, each of up to @p threads. */
NUMKONG_INLINE void nk_reduce_encode_metal_(nk_metal_call_t *call, void *pipeline, nk_size_t groups,
                                            nk_size_t threads) {
    nk_metal_size_t const grid = {groups, 1, 1}, group = {threads, 1, 1};
    nk_encoder_metal_(call, pipeline);
    nk_encode_dispatch_metal_(call->encoder, grid, group);
}

/** Validates the contract and encodes @p kernel, once as a grid and once to merge its partials,
 *  then BF16's @p recompute of moments that left F32's range, unless it is null. It reduces
 *  @p count dimensions, @p dimensions_per_value in every value of @p value_bytes, into two
 *  outputs of @p output_bytes and, for min/max, their indices. The partials live in a private
 *  buffer the command buffer keeps until done. */
NUMKONG_INLINE nk_status_t nk_reduce_launch_metal_(char const *kernel, char const *recompute, nk_size_t value_bytes,
                                                   nk_size_t dimensions_per_value, nk_size_t output_bytes,
                                                   void const *data, nk_size_t count, nk_size_t stride, void *first,
                                                   nk_size_t *first_index, void *second, nk_size_t *second_index,
                                                   nk_stream_t stream) {
    if ((((nk_size_t)first) | ((nk_size_t)second)) & (output_bytes - 1) ||
        (((nk_size_t)first_index) | ((nk_size_t)second_index)) & (sizeof(nk_size_t) - 1))
        return nk_misaligned_k;
    nk_size_t const values = nk_size_divide_round_up_(count, dimensions_per_value);
    // A negative stride, wrapped into the unsigned one, reads the values below the first
    int const reversed = stride > NUMKONG_SIZE_MAX / 2;
    nk_size_t bytes;
    if (!nk_size_span_checked_(values, reversed ? 0 - stride : stride, value_bytes, &bytes))
        return nk_unexpected_dimensions_k;
    nk_size_t const below = reversed && values ? bytes - value_bytes : 0;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_reduce_arguments_metal_t arguments;
    arguments.data = values ? nk_reduce_address_metal_(&call, (nk_byte_t const *)data - below, bytes) : 0;
    arguments.first = nk_reduce_address_metal_(&call, first, output_bytes);
    arguments.second = nk_reduce_address_metal_(&call, second, output_bytes);
    arguments.first_index = first_index ? nk_reduce_address_metal_(&call, first_index, sizeof(nk_size_t)) : 0;
    arguments.second_index = second_index ? nk_reduce_address_metal_(&call, second_index, sizeof(nk_size_t)) : 0;
    if ((values && !arguments.data) || !arguments.first || !arguments.second ||
        (first_index && !arguments.first_index) || (second_index && !arguments.second_index))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    arguments.data += below, arguments.count = count, arguments.stride = stride;
    arguments.aligned = !((arguments.data | stride) & (value_bytes - 1));

    void *const pipeline = nk_pipeline_metal_(call.context, nk_reduce_source_metal_, kernel);
    void *const recompute_pipeline = recompute ? nk_pipeline_metal_(call.context, nk_reduce_source_metal_, recompute)
                                               : NUMKONG_NULL;
    if (!pipeline || (recompute && !recompute_pipeline)) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_size_t const threads = nk_min_of_two(nk_count_metal_(pipeline, "maxTotalThreadsPerThreadgroup"),
                                            nk_reduce_threads_metal_k);
    // An empty input still runs one group, whose partial holds no value
    nk_size_t const groups = nk_max_of_two(
        nk_min_of_two(nk_size_divide_round_up_(values, threads), nk_resident_groups_metal_(call.context, threads)), 1);
    nk_size_t const private_storage = 2 << 4; // `MTLResourceStorageModePrivate`
    void *const partials = ((void *(*)(void *, SEL, nk_size_t, nk_size_t))objc_msgSend)(
        call.context->device, sel_registerName("newBufferWithLength:options:"),
        groups * nk_reduce_partial_bytes_metal_k, private_storage);
    if (!partials) return nk_abort_metal_(&call, nk_bad_alloc_k);
    nk_bind_metal_(call.encoder, partials, 0, 1);
    nk_do_metal_(partials, "release");

    arguments.partials = 0;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_reduce_encode_metal_(&call, pipeline, groups, threads);
    arguments.partials = (nk_u32_t)groups;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_reduce_encode_metal_(&call, pipeline, 1, 1);
    if (recompute)
        nk_reduce_encode_metal_(&call, recompute_pipeline, 1,
                                nk_min_of_two(nk_count_metal_(recompute_pipeline, "maxTotalThreadsPerThreadgroup"),
                                              nk_reduce_threads_metal_k));
    nk_do_metal_(call.encoder, "endEncoding"), nk_do_metal_(call.encoder, "release");
    call.encoder = NULL;
    return nk_commit_metal_(&call);
}

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_REDUCE
#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_reduce_minmax_f32_metal(nk_f32_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_f32_t *min_value, nk_size_t *min_index, nk_f32_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_f32_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_reduce_moments_f16_metal(nk_f16_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_f16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_f16_metal(nk_f16_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_f16_t *min_value, nk_size_t *min_index, nk_f16_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_f16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_BF16
NUMKONG_API nk_status_t nk_reduce_moments_bf16_metal(nk_bf16_t const *data, nk_size_t count, nk_size_t stride,
                                                     nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_bf16_metal_kernel_",
                                   "nk_reduce_moments_recompute_bf16_metal_kernel_", sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_bf16_metal(nk_bf16_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_bf16_t *min_value, nk_size_t *min_index, nk_bf16_t *max_value,
                                                    nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_bf16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_E4M3
NUMKONG_API nk_status_t nk_reduce_moments_e4m3_metal(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride,
                                                     nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_e4m3_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_e4m3_metal(nk_e4m3_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_e4m3_t *min_value, nk_size_t *min_index, nk_e4m3_t *max_value,
                                                    nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_e4m3_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_E5M2
NUMKONG_API nk_status_t nk_reduce_moments_e5m2_metal(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride,
                                                     nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_e5m2_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_e5m2_metal(nk_e5m2_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_e5m2_t *min_value, nk_size_t *min_index, nk_e5m2_t *max_value,
                                                    nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_e5m2_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_E2M3
NUMKONG_API nk_status_t nk_reduce_moments_e2m3_metal(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride,
                                                     nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_e2m3_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_e2m3_metal(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_e2m3_t *min_value, nk_size_t *min_index, nk_e2m3_t *max_value,
                                                    nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_e2m3_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_E3M2
NUMKONG_API nk_status_t nk_reduce_moments_e3m2_metal(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride,
                                                     nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_e3m2_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_e3m2_metal(nk_e3m2_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_e3m2_t *min_value, nk_size_t *min_index, nk_e3m2_t *max_value,
                                                    nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_e3m2_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_E2M1
NUMKONG_API nk_status_t nk_reduce_moments_e2m1_metal(nk_e2m1x2_t const *data, nk_size_t count, nk_size_t stride,
                                                     nk_f32_t *sum, nk_f32_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_e2m1_metal_kernel_", NUMKONG_NULL, sizeof(*data), 2, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
#endif
#if NUMKONG_DTYPE_I8
NUMKONG_API nk_status_t nk_reduce_moments_i8_metal(nk_i8_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_i64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_i8_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_i8_metal(nk_i8_t const *data, nk_size_t count, nk_size_t stride,
                                                  nk_i8_t *min_value, nk_size_t *min_index, nk_i8_t *max_value,
                                                  nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_i8_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_U8
NUMKONG_API nk_status_t nk_reduce_moments_u8_metal(nk_u8_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_u64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_u8_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_u8_metal(nk_u8_t const *data, nk_size_t count, nk_size_t stride,
                                                  nk_u8_t *min_value, nk_size_t *min_index, nk_u8_t *max_value,
                                                  nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_u8_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_I16
NUMKONG_API nk_status_t nk_reduce_moments_i16_metal(nk_i16_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_i64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_i16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_i16_metal(nk_i16_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_i16_t *min_value, nk_size_t *min_index, nk_i16_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_i16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_U16
NUMKONG_API nk_status_t nk_reduce_moments_u16_metal(nk_u16_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_u64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_u16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_u16_metal(nk_u16_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_u16_t *min_value, nk_size_t *min_index, nk_u16_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_u16_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_I32
NUMKONG_API nk_status_t nk_reduce_moments_i32_metal(nk_i32_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_i64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_i32_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_i32_metal(nk_i32_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_i32_t *min_value, nk_size_t *min_index, nk_i32_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_i32_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_U32
NUMKONG_API nk_status_t nk_reduce_moments_u32_metal(nk_u32_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_u64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_u32_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_u32_metal(nk_u32_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_u32_t *min_value, nk_size_t *min_index, nk_u32_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_u32_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_I64
NUMKONG_API nk_status_t nk_reduce_moments_i64_metal(nk_i64_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_i64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_i64_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_i64_metal(nk_i64_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_i64_t *min_value, nk_size_t *min_index, nk_i64_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_i64_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_U64
NUMKONG_API nk_status_t nk_reduce_moments_u64_metal(nk_u64_t const *data, nk_size_t count, nk_size_t stride,
                                                    nk_u64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_u64_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_u64_metal(nk_u64_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_u64_t *min_value, nk_size_t *min_index, nk_u64_t *max_value,
                                                   nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_u64_metal_kernel_", NUMKONG_NULL, sizeof(*data), 1,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_I4
NUMKONG_API nk_status_t nk_reduce_moments_i4_metal(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_i64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_i4_metal_kernel_", NUMKONG_NULL, sizeof(*data), 2, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_i4_metal(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride,
                                                  nk_i8_t *min_value, nk_size_t *min_index, nk_i8_t *max_value,
                                                  nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_i4_metal_kernel_", NUMKONG_NULL, sizeof(*data), 2,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_U4
NUMKONG_API nk_status_t nk_reduce_moments_u4_metal(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_u64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_u4_metal_kernel_", NUMKONG_NULL, sizeof(*data), 2, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_u4_metal(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride,
                                                  nk_u8_t *min_value, nk_size_t *min_index, nk_u8_t *max_value,
                                                  nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_u4_metal_kernel_", NUMKONG_NULL, sizeof(*data), 2,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#if NUMKONG_DTYPE_U1
NUMKONG_API nk_status_t nk_reduce_moments_u1_metal(nk_u1x8_t const *data, nk_size_t count, nk_size_t stride,
                                                   nk_u64_t *sum, nk_u64_t *sumsq, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_moments_u1_metal_kernel_", NUMKONG_NULL, sizeof(*data), 8, sizeof(*sum),
                                   data, count, stride, sum, NUMKONG_NULL, sumsq, NUMKONG_NULL, stream);
}
NUMKONG_API nk_status_t nk_reduce_minmax_u1_metal(nk_u1x8_t const *data, nk_size_t count, nk_size_t stride,
                                                  nk_u8_t *min_value, nk_size_t *min_index, nk_u8_t *max_value,
                                                  nk_size_t *max_index, nk_stream_t stream) {
    return nk_reduce_launch_metal_("nk_reduce_minmax_u1_metal_kernel_", NUMKONG_NULL, sizeof(*data), 8,
                                   sizeof(*min_value), data, count, stride, min_value, min_index, max_value, max_index,
                                   stream);
}
#endif
#endif // NUMKONG_FAMILY_REDUCE
#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_REDUCE_METAL_H
