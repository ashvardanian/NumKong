/**
 *  @file include/numkong/attention/metal.h
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Ragged attention and rotary position embeddings on the SIMT cores of every Apple GPU,
 *      launched from C.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/attention/metal.metal, the kernels this embeds
 *  @sa include/numkong/attention/cuda.cuh, the CUDA sibling
 *
 *  Every signature matches the @c cuda capability's, with an @c id<MTLCommandQueue> as the stream,
 *  and block-scaled entries take their codes, block scales and NVFP4 tensor scale by reference, as
 *  the serial ones do. The pack, its shape reader and the launch core serve @c apple9 and
 *  @c apple10 too. The kernels travel as their own <tt>.metal</tt> source.
 *  The device compiles it at first use under Metal 4.0. Only the shape reader reads device memory
 *  on the host, after waiting on the stream: the other entries trust the pack and the query
 *  offsets, and the kernels read the tensor scales. Attention checks that the @c query_token_count
 *  rows of the queries, their scales and the outputs lie in their buffers, and its kernels stay
 *  below that row and inside the bytes the pack and offsets hold past their pointers. Gradients
 *  also keep the key and value gradient rows inside the bytes their buffers hold.
 *
 *  The @c metal baseline gives every query row a SIMD-group, while @c apple9 and @c apple10 attend
 *  32-row tiles against 64-key panels, on SIMD-group matrices and on the @c matmul2d tensor
 *  operations. Calls of at most four query rows against 512 keys or more, given the workspace
 *  @c nk_attention_packed_workspace_* reports, split each row's keys into 16 partitions, whose
 *  maxima, sums and weighted values a merge kernel combines in a fixed order.
 *  The baseline's gradients take a SIMD-group per key for dK and dV, then one per query row for dQ,
 *  while @c apple9 and @c apple10 take 32-key tiles, then 32-row tiles, on their matrices.
 *
 *  Each launcher writes its operands' GPU addresses into the kernel's launch record, the one buffer
 *  slot it binds, and keeps their allocations resident for the call through @c useResource.
 */
#ifndef NUMKONG_ATTENTION_METAL_H
#define NUMKONG_ATTENTION_METAL_H

#if NUMKONG_ARCH_METAL_
#include "numkong/metal.h"            // `nk_metal_call_t`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_bound_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_attention_source_metal_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/attention/metal.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#pragma region Launchers

/** The launch record of a RoPE kernel, laid out as the kernels' record of the same name, opening
 *  with the GPU addresses of the inputs, the cosine and sine tables, and the outputs. */
typedef struct {
    nk_u64_t x, cosine, sine, y;
    nk_u64_t rows, heads, depth, x_stride, y_stride;
} nk_attention_rope_arguments_metal_t;

/** The launch record of the pack kernels, laid out as the kernels' record of the same name. It
 *  opens with the GPU addresses of the keys, the values, the key offsets and lengths, the pack,
 *  both sides' block scales and both tensor scales. The key lengths are 0 when absent, with
 *  @c lengths_bytes 0, as are the block scales of formats without them and a tensor scale whose
 *  presence flag is 0. The directory kernels read neither the keys, the values nor their scales. */
typedef struct {
    nk_u64_t keys, values, key_offsets, key_lengths, packed, key_scales, value_scales, key_tensor_scale,
        value_tensor_scale;
    nk_u64_t key_value_head_count, depth, head_bytes, segments, key_stride, value_stride, tasks_begin, tasks_end;
    nk_u64_t key_bytes, value_bytes, packed_bytes, lengths_bytes;
    nk_u64_t code_bytes, key_scales_stride, value_scales_stride, key_scales_bytes, value_scales_bytes;
    nk_u32_t key_tensor_present, value_tensor_present;
} nk_attention_pack_arguments_metal_t;

/** The launch record of the attention kernels, laid out as the kernels' record of the same name. It
 *  opens with the GPU addresses of the queries, the pack, the outputs, the query offsets, the
 *  log-sum-exp rows, the split workspace, the query block scales and the query tensor scale. The
 *  log-sum-exp rows are 0 when absent, with @c log_sum_exp_bytes 0, the workspace when no split
 *  kernel runs, the block scales for formats without them, and the tensor scale when
 *  @c query_tensor_present is 0. @c head_bytes spans one head's key or value row in the planes. */
typedef struct {
    nk_u64_t queries, packed, output, query_offsets, log_sum_exp, split, query_scales, query_tensor_scale;
    nk_u64_t heads, kv_heads, depth, query_tokens, query_stride, output_stride, keys_before, keys_after;
    nk_u64_t tasks_begin, tasks_end, packed_bytes, offsets_bytes, log_sum_exp_bytes, capability;
    nk_f32_t scale2;
    nk_u32_t query_tensor_present;
    nk_u64_t query_scales_stride, head_bytes;
} nk_attention_arguments_metal_t;

/** The launch record of the backward kernels, laid out as the kernels' record of the same name:
 *  the GPU addresses of the output, query, key and value gradients, then the attention record,
 *  whose own addresses give the queries, the pack, the outputs, the query offsets and the
 *  log-sum-exp rows, its split workspace and query scales staying 0. */
typedef struct {
    nk_u64_t output_gradient, query_gradient, key_gradient, value_gradient;
    nk_attention_arguments_metal_t attention;
    nk_u64_t query_gradient_stride, key_value_gradient_stride, key_value_gradient_bytes;
    nk_f32_t scale;
} nk_attention_backward_arguments_metal_t;

nk_static_assert_(sizeof(nk_attention_rope_arguments_metal_t) == 72,
                  nk_attention_rope_arguments_metal_must_be_72_bytes);
nk_static_assert_(sizeof(nk_attention_pack_arguments_metal_t) == 224,
                  nk_attention_pack_arguments_metal_must_be_224_bytes);
nk_static_assert_(sizeof(nk_attention_arguments_metal_t) == 200, nk_attention_arguments_metal_must_be_200_bytes);
nk_static_assert_(sizeof(nk_attention_backward_arguments_metal_t) == 264,
                  nk_attention_backward_arguments_metal_must_be_264_bytes);
nk_static_assert_(offsetof(nk_attention_rope_arguments_metal_t, rows) == 32,
                  nk_attention_rope_arguments_metal_must_open_with_4_addresses);
nk_static_assert_(offsetof(nk_attention_pack_arguments_metal_t, key_value_head_count) == 72,
                  nk_attention_pack_arguments_metal_must_open_with_9_addresses);
nk_static_assert_(offsetof(nk_attention_arguments_metal_t, heads) == 64,
                  nk_attention_arguments_metal_must_open_with_8_addresses);
nk_static_assert_(offsetof(nk_attention_backward_arguments_metal_t, attention) == 32,
                  nk_attention_backward_arguments_metal_must_open_with_4_addresses);

/** Encodes @p groups threadgroups of @p threads each and a barrier after them, without committing,
 *  for calls that chain kernels. */
NUMKONG_INLINE void nk_attention_encode_metal_(nk_metal_call_t *call, nk_metal_size_t groups, nk_metal_size_t threads) {
    ((void (*)(void *, SEL, nk_metal_size_t, nk_metal_size_t))objc_msgSend)(
        call->encoder, sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    nk_size_t const buffers_scope = 1; // `MTLBarrierScopeBuffers`
    ((void (*)(void *, SEL, nk_size_t))objc_msgSend)(call->encoder, sel_registerName("memoryBarrierWithScope:"),
                                                     buffers_scope);
}

/** Validates the contract and encodes @p kernel with a simdgroup per head of every row, eight per
 *  threadgroup, at most 2²⁰ threadgroups of them. */
NUMKONG_INLINE nk_status_t nk_attention_rope_launch_metal_(char const *kernel, nk_size_t value_bytes, void const *x,
                                                           nk_f32_t const *cos, nk_f32_t const *sin, void *y,
                                                           nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                           nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    if (depth % 2) return nk_unexpected_dimensions_k;
    if (((((nk_size_t)x) | x_stride | ((nk_size_t)y) | y_stride) & (value_bytes - 1)) ||
        ((((nk_size_t)cos) | ((nk_size_t)sin)) & 3))
        return nk_misaligned_k;
    if (!rows || !head_count || !depth) return nk_success_k;
    nk_size_t row_bytes, heads, table_bytes, x_bytes, y_bytes;
    if (depth > NUMKONG_U32_MAX || !nk_size_mul_checked_(head_count, depth, &row_bytes) ||
        !nk_size_mul_checked_(row_bytes, value_bytes, &row_bytes) || !nk_size_mul_checked_(rows, head_count, &heads) ||
        !nk_size_mul_checked_(rows, depth / 2 * sizeof(nk_f32_t), &table_bytes) ||
        !nk_size_span_checked_(rows, x_stride, row_bytes, &x_bytes) ||
        !nk_size_span_checked_(rows, y_stride, row_bytes, &y_bytes))
        return nk_unexpected_dimensions_k;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t offsets[4] = {0};
    void *const buffers[4] = {
        nk_resolve_metal_(&call, x, x_bytes, offsets), nk_resolve_metal_(&call, cos, table_bytes, offsets + 1),
        nk_resolve_metal_(&call, sin, table_bytes, offsets + 2), nk_resolve_metal_(&call, y, y_bytes, offsets + 3)};
    for (nk_size_t index = 0; index != 4; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    void *const pipeline = nk_pipeline_metal_(call.context, nk_attention_source_metal_, kernel,
                                              NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);

    nk_attention_rope_arguments_metal_t arguments;
    arguments.x = nk_count_metal_(buffers[0], "gpuAddress") + offsets[0];
    arguments.cosine = nk_count_metal_(buffers[1], "gpuAddress") + offsets[1];
    arguments.sine = nk_count_metal_(buffers[2], "gpuAddress") + offsets[2];
    arguments.y = nk_count_metal_(buffers[3], "gpuAddress") + offsets[3];
    arguments.rows = rows, arguments.heads = head_count, arguments.depth = depth;
    arguments.x_stride = x_stride, arguments.y_stride = y_stride;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    nk_size_t const groups = nk_size_divide_round_up_(heads, 8), groups_limit = (nk_size_t)1 << 20;
    nk_metal_size_t const grid = {groups < groups_limit ? groups : groups_limit, 1, 1}, threads = {256, 1, 1};
    return nk_dispatch_metal_(&call, grid, threads);
}

/** Bytes of a key or value row of one head, @p depth values of @p plane_dtype: whole blocks with
 *  their scales for a block-scaled dtype, as @c nk_dtype_bits counts them. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_head_bytes_metal_(nk_dtype_t plane_dtype, nk_size_t depth) {
    nk_size_t const block_values = nk_dtype_is_block_scaled(plane_dtype) ? nk_dimensions_per_value(plane_dtype) : 1;
    return nk_dtype_bits(plane_dtype) * depth / (8 * block_values);
}

/** Bounds the pack of @p token_count keys in @p segment_count segments, however they split: the
 *  header, the directory and both planes of every head, @p head_bytes per row. */
NUMKONG_INLINE nk_status_t nk_attention_pack_size_metal_(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_size_t head_bytes, nk_size_t *bytes) {
    nk_unused_(depth);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, head_bytes);
    return nk_success_k;
}

/** Synchronizes, then reads the shape, locators and flags out of a pack's header, if @p capability
 *  packed it. */
NUMKONG_INLINE nk_status_t nk_attention_packed_shape_metal_(void const *packed, nk_size_t *key_value_head_count,
                                                            nk_size_t *depth, nk_size_t *segments,
                                                            nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                            nk_capability_t capability, nk_stream_t stream) {
    if ((nk_size_t)packed & 15) return nk_misaligned_k;
    nk_status_t const status = nk_stream_synchronize_metal_(stream);
    if (status != nk_success_k) return status;
    nk_metal_call_t call;
    nk_status_t const entered = nk_enter_metal_(stream, &call);
    if (entered != nk_success_k) return entered;
    nk_size_t offset;
    if (!nk_resolve_metal_(&call, packed, sizeof(nk_attention_packed_header_t), &offset))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)packed;
    if (header->capability != capability) return nk_abort_metal_(&call, nk_pack_mismatch_k);
    return nk_abort_metal_(&call, nk_attention_packed_shape_serial_(header, packed, key_value_head_count, depth,
                                                                    segments, key_offsets, key_lengths));
}

/** Stores the header, recording the packing @p capability, and encodes @p directory_kernel for a
 *  window starting at task 0, then @p pack_kernel over the window, a threadgroup per task. Rows of
 *  @p key_value_head_count heads hold @p code_bytes of codes per head and, for block-scaled
 *  operands, @p scale_blocks block scales per head, while the planes hold @p head_bytes per head
 *  and per row. */
NUMKONG_INLINE nk_status_t nk_attention_pack_launch_metal_(
    nk_capability_t capability, char const *directory_kernel, char const *pack_kernel, nk_size_t head_bytes,
    nk_size_t code_bytes, nk_size_t scale_blocks, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_cross_operand_t keys,
    nk_size_t key_stride, nk_cross_operand_t values, nk_size_t value_stride, void *packed, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    if (((nk_size_t)packed & 15) ||
        ((((nk_size_t)keys.elements) | key_stride | ((nk_size_t)values.elements) | value_stride) &
         (scale_blocks || !depth ? 0 : head_bytes / depth - 1)) ||
        ((((nk_size_t)key_offsets) | ((nk_size_t)key_lengths)) & 3))
        return nk_misaligned_k;
    if (key_value_head_count > NUMKONG_U32_MAX || depth > NUMKONG_U32_MAX || segment_count > NUMKONG_U32_MAX)
        return nk_unexpected_dimensions_k;
    nk_size_t const row_bytes = key_value_head_count * code_bytes;
    nk_size_t const scales_row_bytes = key_value_head_count * scale_blocks;
    nk_size_t const tasks = segment_count * key_value_head_count, end = tasks_end < tasks ? tasks_end : tasks;
    int const payload = tasks_begin < end && row_bytes != 0;
    if (tasks_begin != 0 && !payload) return nk_success_k;
    if (payload && scale_blocks && (!keys.scales || !values.scales)) return nk_device_memory_mismatch_k;
    nk_size_t const directory_bytes = sizeof(nk_attention_packed_header_t) +
                                      nk_attention_pack_directory_size_serial_(segment_count);

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    // Operands in the order their addresses open the record: keys, values, key offsets and lengths,
    // the pack, both sides' block scales and both tensor scales
    nk_size_t offsets[9] = {0};
    void *buffers[9];
    buffers[4] = nk_resolve_metal_(&call, packed, directory_bytes, offsets + 4);
    buffers[2] = nk_resolve_metal_(&call, key_offsets, (segment_count + 1) * sizeof(nk_u32_t), offsets + 2);
    if (!buffers[4] || !buffers[2]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    int const lengths = key_lengths && segment_count, scales = payload && scale_blocks;
    buffers[3] = lengths ? nk_resolve_metal_(&call, key_lengths, segment_count * sizeof(nk_u32_t), offsets + 3)
                         : buffers[2];
    buffers[0] = payload ? nk_resolve_metal_(&call, keys.elements, row_bytes, offsets) : buffers[4];
    buffers[1] = payload ? nk_resolve_metal_(&call, values.elements, row_bytes, offsets + 1) : buffers[4];
    buffers[5] = scales ? nk_resolve_metal_(&call, keys.scales, scales_row_bytes, offsets + 5) : buffers[4];
    buffers[6] = scales ? nk_resolve_metal_(&call, values.scales, scales_row_bytes, offsets + 6) : buffers[4];
    buffers[7] = keys.tensor_scale ? nk_resolve_metal_(&call, keys.tensor_scale, sizeof(nk_f32_t), offsets + 7)
                                   : buffers[4];
    buffers[8] = values.tensor_scale ? nk_resolve_metal_(&call, values.tensor_scale, sizeof(nk_f32_t), offsets + 8)
                                     : buffers[4];
    for (nk_size_t index = 0; index != 9; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if (!lengths) offsets[3] = offsets[2];
    if (!payload) offsets[0] = offsets[1] = offsets[4];
    if (!scales) offsets[5] = offsets[6] = offsets[4];
    if (!keys.tensor_scale) offsets[7] = offsets[4];
    if (!values.tensor_scale) offsets[8] = offsets[4];
    nk_u64_t addresses[9];
    for (nk_size_t index = 0; index != 9; ++index)
        addresses[index] = nk_count_metal_(buffers[index], "gpuAddress") + offsets[index];

    // Without a payload, the keys and values take the pack's address, as only the directory runs
    nk_attention_pack_arguments_metal_t arguments;
    arguments.keys = addresses[0], arguments.values = addresses[1], arguments.key_offsets = addresses[2];
    arguments.key_lengths = lengths ? addresses[3] : 0, arguments.packed = addresses[4];
    arguments.key_scales = scales ? addresses[5] : 0, arguments.value_scales = scales ? addresses[6] : 0;
    arguments.key_tensor_scale = keys.tensor_scale ? addresses[7] : 0;
    arguments.value_tensor_scale = values.tensor_scale ? addresses[8] : 0;
    arguments.key_value_head_count = key_value_head_count, arguments.depth = depth, arguments.head_bytes = head_bytes;
    arguments.segments = segment_count, arguments.key_stride = key_stride, arguments.value_stride = value_stride;
    arguments.tasks_begin = tasks_begin, arguments.tasks_end = end;
    arguments.key_bytes = payload ? nk_count_metal_(buffers[0], "length") - offsets[0] : 0;
    arguments.value_bytes = payload ? nk_count_metal_(buffers[1], "length") - offsets[1] : 0;
    arguments.packed_bytes = nk_count_metal_(buffers[4], "length") - offsets[4];
    arguments.lengths_bytes = lengths ? nk_count_metal_(buffers[3], "length") - offsets[3] : 0;
    arguments.code_bytes = code_bytes;
    arguments.key_scales_stride = keys.scales_stride, arguments.value_scales_stride = values.scales_stride;
    arguments.key_scales_bytes = scales ? nk_count_metal_(buffers[5], "length") - offsets[5] : 0;
    arguments.value_scales_bytes = scales ? nk_count_metal_(buffers[6], "length") - offsets[6] : 0;
    arguments.key_tensor_present = keys.tensor_scale != NUMKONG_NULL;
    arguments.value_tensor_present = values.tensor_scale != NUMKONG_NULL;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);

    if (tasks_begin == 0) {
        nk_attention_packed_header_t header = {0};
        header.key_value_head_count = (nk_u32_t)key_value_head_count, header.depth = (nk_u32_t)depth;
        header.segments = (nk_u32_t)segment_count, header.capability = capability;
        *(nk_attention_packed_header_t *)packed = header;
        void *const pipeline = nk_pipeline_metal_(call.context, nk_attention_source_metal_, directory_kernel,
                                                  NUMKONG_METAL_LANGUAGE_4_0_);
        if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
        nk_encoder_metal_(&call, pipeline);
        nk_metal_size_t const grid = {1, 1, 1}, threads = {32, 1, 1};
        if (!payload) return nk_dispatch_metal_(&call, grid, threads);
        nk_attention_encode_metal_(&call, grid, threads);
    }
    void *const pipeline = nk_pipeline_metal_(call.context, nk_attention_source_metal_, pack_kernel,
                                              NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    nk_size_t const groups = end - tasks_begin, groups_limit = 65535;
    nk_metal_size_t const grid = {groups < groups_limit ? groups : groups_limit, 1, 1}, threads = {256, 1, 1};
    return nk_dispatch_metal_(&call, grid, threads);
}

/** Encodes @p append_kernel over an append's window of whole segments, a threadgroup per task up to
 *  65535, whose last threadgroup advances the stored lengths through the header's ticket. Rows of
 *  @p key_value_head_count heads hold @p code_bytes of codes per head and, for block-scaled
 *  operands, @p scale_blocks block scales per head, while the planes hold @p head_bytes per head
 *  and row. Appends into one pack share the ticket, so they run one after another on a stream. */
NUMKONG_INLINE nk_status_t nk_attention_append_launch_metal_(
    nk_capability_t capability, char const *append_kernel, nk_size_t head_bytes, nk_size_t code_bytes,
    nk_size_t scale_blocks, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts,
    nk_size_t segment_count, nk_cross_operand_t keys, nk_size_t key_stride, nk_cross_operand_t values,
    nk_size_t value_stride, void *packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (((nk_size_t)packed & 15) ||
        ((((nk_size_t)keys.elements) | key_stride | ((nk_size_t)values.elements) | value_stride) &
         (scale_blocks || !depth ? 0 : head_bytes / depth - 1)) ||
        ((nk_size_t)append_counts & 3))
        return nk_misaligned_k;
    if (key_value_head_count == 0 || key_value_head_count > NUMKONG_U32_MAX || depth > NUMKONG_U32_MAX ||
        segment_count > NUMKONG_U32_MAX)
        return nk_unexpected_dimensions_k;
    nk_size_t const tasks = segment_count * key_value_head_count;
    if ((tasks_begin < tasks && tasks_begin % key_value_head_count != 0) ||
        (tasks_end < tasks && tasks_end % key_value_head_count != 0))
        return nk_unexpected_dimensions_k;
    nk_size_t const end = tasks_end < tasks ? tasks_end : tasks;
    if (tasks_begin >= end) return nk_success_k;
    if (scale_blocks && (!keys.scales || !values.scales)) return nk_device_memory_mismatch_k;
    nk_size_t const row_bytes = key_value_head_count * code_bytes,
                    scales_row_bytes = key_value_head_count * scale_blocks;
    nk_size_t const directory_bytes = sizeof(nk_attention_packed_header_t) +
                                      nk_attention_pack_directory_size_serial_(segment_count);

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    // Operands in the order their addresses open the record, append counts where the key lengths go
    nk_size_t offsets[7] = {0};
    void *buffers[7];
    buffers[0] = nk_resolve_metal_(&call, keys.elements, row_bytes, offsets);
    buffers[1] = nk_resolve_metal_(&call, values.elements, row_bytes, offsets + 1);
    buffers[2] = nk_resolve_metal_(&call, append_counts, segment_count * sizeof(nk_u32_t), offsets + 2);
    buffers[3] = nk_resolve_metal_(&call, packed, directory_bytes, offsets + 3);
    buffers[4] = scale_blocks ? nk_resolve_metal_(&call, keys.scales, scales_row_bytes, offsets + 4) : buffers[3];
    buffers[5] = scale_blocks ? nk_resolve_metal_(&call, values.scales, scales_row_bytes, offsets + 5) : buffers[3];
    buffers[6] = buffers[3];
    for (nk_size_t index = 0; index != 7; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if (!nk_attention_packed_by_serial_(packed, capability)) return nk_abort_metal_(&call, nk_pack_mismatch_k);
    if (!scale_blocks) offsets[4] = offsets[5] = offsets[3];
    nk_u64_t addresses[7];
    for (nk_size_t index = 0; index != 7; ++index)
        addresses[index] = nk_count_metal_(buffers[index], "gpuAddress") + offsets[index];

    nk_attention_pack_arguments_metal_t arguments = {0};
    arguments.keys = addresses[0], arguments.values = addresses[1], arguments.key_offsets = addresses[3];
    arguments.key_lengths = addresses[2], arguments.packed = addresses[3];
    arguments.key_scales = scale_blocks ? addresses[4] : 0, arguments.value_scales = scale_blocks ? addresses[5] : 0;
    arguments.key_value_head_count = key_value_head_count, arguments.depth = depth;
    arguments.head_bytes = head_bytes, arguments.segments = segment_count;
    arguments.key_stride = key_stride, arguments.value_stride = value_stride;
    arguments.tasks_begin = tasks_begin, arguments.tasks_end = end;
    arguments.key_bytes = nk_count_metal_(buffers[0], "length") - offsets[0];
    arguments.value_bytes = nk_count_metal_(buffers[1], "length") - offsets[1];
    arguments.packed_bytes = nk_count_metal_(buffers[3], "length") - offsets[3];
    arguments.lengths_bytes = nk_count_metal_(buffers[2], "length") - offsets[2];
    arguments.code_bytes = code_bytes;
    arguments.key_scales_stride = keys.scales_stride, arguments.value_scales_stride = values.scales_stride;
    arguments.key_scales_bytes = scale_blocks ? nk_count_metal_(buffers[4], "length") - offsets[4] : 0;
    arguments.value_scales_bytes = scale_blocks ? nk_count_metal_(buffers[5], "length") - offsets[5] : 0;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);

    void *const pipeline = nk_pipeline_metal_(call.context, nk_attention_source_metal_, append_kernel,
                                              NUMKONG_METAL_LANGUAGE_4_0_);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    nk_size_t const groups = end - tasks_begin, groups_limit = 65535;
    nk_metal_size_t const grid = {groups < groups_limit ? groups : groups_limit, 1, 1}, threads = {256, 1, 1};
    return nk_dispatch_metal_(&call, grid, threads);
}

/** Bytes of the decode split's 16 partitions per row, each a maximum, a sum and weighted values,
 *  for calls of at most four query rows that see 512 keys or more, else 0. */
NUMKONG_INLINE nk_size_t nk_attention_split_size_metal_(nk_size_t head_count, nk_size_t depth,
                                                        nk_size_t query_token_count, nk_size_t keys_before) {
    int const split = query_token_count <= 4 && depth != 0 && depth <= 256 && keys_before >= 512;
    return split ? query_token_count * head_count * 16 * (depth + 2) * sizeof(nk_f32_t) : 0;
}

/**
 *  @brief Validates the contract and encodes the attention of one dtype: @p kernel over the window,
 *      or for calls of up to four query rows against long keys, given a @p workspace for them, the
 *      split passes and their merge.
 *
 *  The split path cuts each row's keys into 16 partitions: @p split_kernel writes each partition's
 *  maximum, sum and weighted values, then @p weights_kernel, when not null, those of U8 weights
 *  once every maximum is in, and @p merge_kernel combines them. Query rows hold @p code_bytes of
 *  codes per head and, for block-scaled queries, @p scale_blocks block scales per head, while the
 *  planes hold @p head_bytes per head and row.
 */
NUMKONG_INLINE nk_status_t nk_attention_launch_metal_(
    char const *source, nk_size_t language_version, nk_capability_t capability, char const *kernel,
    char const *split_kernel, char const *weights_kernel, char const *merge_kernel, nk_size_t head_bytes,
    nk_size_t code_bytes, nk_size_t scale_blocks, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
    nk_size_t keys_after, nk_cross_operand_t queries, nk_size_t query_stride, void const *packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (((nk_size_t)packed & 15) || (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) ||
        ((((nk_size_t)queries.elements) | query_stride) & (scale_blocks || !depth ? 0 : head_bytes / depth - 1)) ||
        ((((nk_size_t)output) | output_stride | ((nk_size_t)log_sum_exp) | ((nk_size_t)query_offsets)) & 3))
        return nk_misaligned_k;
    nk_size_t tasks;
    if (!key_value_head_count || head_count % key_value_head_count || head_count > NUMKONG_U32_MAX ||
        depth > NUMKONG_U32_MAX || !nk_size_mul_checked_(query_token_count, head_count, &tasks))
        return nk_unexpected_dimensions_k;
    nk_size_t const split_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before);
    if (workspace_bytes != 0 && workspace_bytes < split_bytes) return nk_unexpected_dimensions_k;
    if (tasks_end > tasks) tasks_end = tasks;
    if (tasks_begin >= tasks_end || !depth) return nk_success_k;
    if (scale_blocks && !queries.scales) return nk_device_memory_mismatch_k;
    nk_size_t query_row_bytes, output_row_bytes, query_bytes, output_bytes, scales_bytes, log_sum_exp_bytes = 0;
    if (!nk_size_mul_checked_(head_count, code_bytes, &query_row_bytes) ||
        !nk_size_mul_checked_(head_count * depth, sizeof(nk_f32_t), &output_row_bytes) ||
        !nk_size_span_checked_(query_token_count, query_stride, query_row_bytes, &query_bytes) ||
        !nk_size_span_checked_(query_token_count, output_stride, output_row_bytes, &output_bytes) ||
        !nk_size_span_checked_(scale_blocks ? query_token_count : 0, queries.scales_stride, head_count * scale_blocks,
                               &scales_bytes) ||
        (log_sum_exp && !nk_size_mul_checked_(tasks, sizeof(nk_f32_t), &log_sum_exp_bytes)))
        return nk_unexpected_dimensions_k;
    nk_size_t const key_value_bytes = key_value_head_count * head_bytes * 2;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    nk_size_t offsets[4] = {0}, log_sum_exp_offset = 0, scales_offset = 0, tensor_offset = 0;
    void *buffers[4];
    buffers[0] = nk_resolve_metal_(&call, queries.elements, query_bytes, offsets);
    buffers[1] = nk_resolve_metal_(&call, packed, sizeof(nk_attention_packed_header_t), offsets + 1);
    buffers[2] = nk_resolve_metal_(&call, output, output_bytes, offsets + 2);
    buffers[3] = nk_resolve_metal_(&call, query_offsets, 2 * sizeof(nk_u32_t), offsets + 3);
    void *const log_sum_exp_buffer = log_sum_exp
                                         ? nk_resolve_metal_(&call, log_sum_exp, log_sum_exp_bytes, &log_sum_exp_offset)
                                         : NUMKONG_NULL;
    void *const scales_buffer = scales_bytes ? nk_resolve_metal_(&call, queries.scales, scales_bytes, &scales_offset)
                                             : NUMKONG_NULL;
    void *const tensor_buffer = queries.tensor_scale
                                    ? nk_resolve_metal_(&call, queries.tensor_scale, sizeof(nk_f32_t), &tensor_offset)
                                    : NUMKONG_NULL;
    for (nk_size_t index = 0; index != 4; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if ((log_sum_exp && !log_sum_exp_buffer) || (scales_bytes && !scales_buffer) ||
        (queries.tensor_scale && !tensor_buffer))
        return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if (!nk_attention_packed_by_serial_(packed, capability)) return nk_abort_metal_(&call, nk_pack_mismatch_k);
    nk_size_t const packed_bytes = nk_count_metal_(buffers[1], "length") - offsets[1];
    nk_size_t const offsets_bytes = nk_count_metal_(buffers[3], "length") - offsets[3];

    // The split workspace stays 0 until the split path takes it
    nk_attention_arguments_metal_t arguments;
    arguments.queries = nk_count_metal_(buffers[0], "gpuAddress") + offsets[0];
    arguments.packed = nk_count_metal_(buffers[1], "gpuAddress") + offsets[1];
    arguments.output = nk_count_metal_(buffers[2], "gpuAddress") + offsets[2];
    arguments.query_offsets = nk_count_metal_(buffers[3], "gpuAddress") + offsets[3];
    arguments.log_sum_exp = log_sum_exp_buffer ? nk_count_metal_(log_sum_exp_buffer, "gpuAddress") + log_sum_exp_offset
                                               : 0;
    arguments.split = 0;
    arguments.query_scales = scales_buffer ? nk_count_metal_(scales_buffer, "gpuAddress") + scales_offset : 0;
    arguments.query_tensor_scale = tensor_buffer ? nk_count_metal_(tensor_buffer, "gpuAddress") + tensor_offset : 0;
    arguments.heads = head_count, arguments.kv_heads = key_value_head_count, arguments.depth = depth;
    arguments.query_tokens = query_token_count, arguments.query_stride = query_stride;
    arguments.output_stride = output_stride, arguments.keys_before = keys_before, arguments.keys_after = keys_after;
    arguments.tasks_begin = tasks_begin, arguments.tasks_end = tasks_end;
    arguments.packed_bytes = packed_bytes, arguments.offsets_bytes = offsets_bytes;
    arguments.log_sum_exp_bytes = log_sum_exp_bytes, arguments.capability = capability;
    arguments.scale2 = scale * NUMKONG_F32_LOG2E_;
    arguments.query_tensor_present = queries.tensor_scale != NUMKONG_NULL;
    arguments.query_scales_stride = queries.scales_stride, arguments.head_bytes = head_bytes;

    // Threadgroups walk segment × head pairs along x and the window's rows along y
    nk_size_t const rows = nk_size_divide_round_up_(tasks_end, head_count) - tasks_begin / head_count;
    nk_size_t pairs;
    if (!nk_size_mul_checked_(offsets_bytes / sizeof(nk_u32_t) - 1, head_count, &pairs)) pairs = NUMKONG_SIZE_MAX;
    if (workspace_bytes != 0 && split_bytes != 0 && packed_bytes / key_value_bytes >= 512) {
        void *const split_pipeline = nk_pipeline_metal_(call.context, source, split_kernel, language_version);
        void *const weights_pipeline = weights_kernel
                                           ? nk_pipeline_metal_(call.context, source, weights_kernel, language_version)
                                           : split_pipeline;
        void *const merge_pipeline = nk_pipeline_metal_(call.context, source, merge_kernel, language_version);
        if (!split_pipeline || !weights_pipeline || !merge_pipeline)
            return nk_abort_metal_(&call, nk_device_code_mismatch_k);
        nk_size_t split_offset;
        void *const split = nk_resolve_metal_(&call, workspace, split_bytes, &split_offset);
        if (!split) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
        arguments.split = nk_count_metal_(split, "gpuAddress") + split_offset;
        nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
        nk_size_t const groups = pairs < 65535 / rows ? pairs : 65535 / rows;
        nk_metal_size_t const grid = {groups, rows, 16}, threads = {128, 1, 1};
        nk_encoder_metal_(&call, split_pipeline);
        nk_attention_encode_metal_(&call, grid, threads);
        if (weights_kernel) {
            nk_encoder_metal_(&call, weights_pipeline);
            nk_attention_encode_metal_(&call, grid, threads);
        }
        nk_encoder_metal_(&call, merge_pipeline);
        nk_metal_size_t const merge_grid = {groups, rows, 1}, merge_threads = {32, 1, 1};
        return nk_dispatch_metal_(&call, merge_grid, merge_threads);
    }

    void *const pipeline = nk_pipeline_metal_(call.context, source, kernel, language_version);
    if (!pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    nk_encoder_metal_(&call, pipeline);
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);
    // A threadgroup per 32-row tile of every pair, as far as 65535 of them reach
    nk_size_t const groups = nk_max_of_two(1, nk_min_of_two(pairs, 65535));
    nk_size_t const row_groups = nk_min_of_two(65535 / groups, nk_size_divide_round_up_(rows, 32));
    nk_metal_size_t const grid = {groups, row_groups, 1}, threads = {128, 1, 1};
    return nk_dispatch_metal_(&call, grid, threads);
}

/**
 *  @brief Validates the contract and encodes the gradients of one dtype: @p keys_kernel for the key
 *      and value gradients, then @p queries_kernel for the query ones, each threadgroup of
 *      @p threads taking @p tile keys or folded query rows at a time.
 *
 *  Key and value gradient rows lie wherever the pack's key offsets put them, so the kernels keep
 *  them inside the bytes both buffers hold past their pointers.
 */
NUMKONG_INLINE nk_status_t nk_attention_backward_launch_metal_(
    char const *source, nk_size_t language_version, nk_capability_t capability, char const *keys_kernel,
    char const *queries_kernel, nk_size_t tile, nk_size_t threads, nk_size_t element_bytes, nk_size_t head_count,
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count,
    nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, void const *queries, nk_size_t query_stride,
    void const *packed, nk_f32_t const *output, nk_f32_t const *output_gradient, nk_size_t output_stride,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end,
    nk_stream_t stream) {
    if (((nk_size_t)packed & 15) || ((((nk_size_t)queries) | query_stride) & (element_bytes - 1)) ||
        ((((nk_size_t)output) | ((nk_size_t)output_gradient) | output_stride | ((nk_size_t)log_sum_exp) |
          ((nk_size_t)query_gradient) | query_gradient_stride | ((nk_size_t)key_gradient) |
          ((nk_size_t)value_gradient) | key_value_gradient_stride | ((nk_size_t)query_offsets)) &
         3))
        return nk_misaligned_k;
    nk_size_t rows;
    if (!key_value_head_count || head_count % key_value_head_count || head_count > NUMKONG_U32_MAX ||
        depth > NUMKONG_U32_MAX || !nk_size_mul_checked_(query_token_count, head_count, &rows))
        return nk_unexpected_dimensions_k;
    if (tasks_begin >= tasks_end || !depth) return nk_success_k;
    nk_size_t query_row_bytes, output_row_bytes, gradient_row_bytes, query_bytes, output_bytes, query_gradient_bytes,
        log_sum_exp_bytes;
    if (!nk_size_mul_checked_(head_count * depth, element_bytes, &query_row_bytes) ||
        !nk_size_mul_checked_(head_count * depth, sizeof(nk_f32_t), &output_row_bytes) ||
        !nk_size_mul_checked_(key_value_head_count * depth, sizeof(nk_f32_t), &gradient_row_bytes) ||
        !nk_size_span_checked_(query_token_count, query_stride, query_row_bytes, &query_bytes) ||
        !nk_size_span_checked_(query_token_count, output_stride, output_row_bytes, &output_bytes) ||
        !nk_size_span_checked_(query_token_count, query_gradient_stride, output_row_bytes, &query_gradient_bytes) ||
        !nk_size_mul_checked_(rows, sizeof(nk_f32_t), &log_sum_exp_bytes))
        return nk_unexpected_dimensions_k;

    nk_metal_call_t call;
    nk_status_t const status = nk_enter_metal_(stream, &call);
    if (status != nk_success_k) return status;
    // Operands in the order of the attention record's addresses, then of the gradients' own
    nk_size_t offsets[9] = {0};
    void *buffers[9];
    buffers[0] = nk_resolve_metal_(&call, queries, query_bytes, offsets);
    buffers[1] = nk_resolve_metal_(&call, packed, sizeof(nk_attention_packed_header_t), offsets + 1);
    buffers[2] = nk_resolve_metal_(&call, output, output_bytes, offsets + 2);
    buffers[3] = nk_resolve_metal_(&call, query_offsets, 2 * sizeof(nk_u32_t), offsets + 3);
    buffers[4] = nk_resolve_metal_(&call, log_sum_exp, log_sum_exp_bytes, offsets + 4);
    buffers[5] = nk_resolve_metal_(&call, output_gradient, output_bytes, offsets + 5);
    buffers[6] = nk_resolve_metal_(&call, query_gradient, query_gradient_bytes, offsets + 6);
    buffers[7] = nk_resolve_metal_(&call, key_gradient, gradient_row_bytes, offsets + 7);
    buffers[8] = nk_resolve_metal_(&call, value_gradient, gradient_row_bytes, offsets + 8);
    for (nk_size_t index = 0; index != 9; ++index)
        if (!buffers[index]) return nk_abort_metal_(&call, nk_device_memory_mismatch_k);
    if (!nk_attention_packed_by_serial_(packed, capability)) return nk_abort_metal_(&call, nk_pack_mismatch_k);
    nk_u64_t addresses[9];
    for (nk_size_t index = 0; index != 9; ++index)
        addresses[index] = nk_count_metal_(buffers[index], "gpuAddress") + offsets[index];
    nk_size_t const packed_bytes = nk_count_metal_(buffers[1], "length") - offsets[1];
    nk_size_t const offsets_bytes = nk_count_metal_(buffers[3], "length") - offsets[3];
    nk_size_t const key_gradient_bytes = nk_count_metal_(buffers[7], "length") - offsets[7];
    nk_size_t const value_gradient_bytes = nk_count_metal_(buffers[8], "length") - offsets[8];
    nk_size_t tasks;
    if (!nk_size_mul_checked_(offsets_bytes / sizeof(nk_u32_t) - 1, key_value_head_count, &tasks))
        tasks = NUMKONG_SIZE_MAX;
    if (tasks_end > tasks) tasks_end = tasks;
    if (tasks_begin >= tasks_end) return nk_abort_metal_(&call, nk_success_k);

    nk_attention_backward_arguments_metal_t arguments;
    arguments.output_gradient = addresses[5], arguments.query_gradient = addresses[6];
    arguments.key_gradient = addresses[7], arguments.value_gradient = addresses[8];
    nk_attention_arguments_metal_t *const attention = &arguments.attention;
    attention->queries = addresses[0], attention->packed = addresses[1], attention->output = addresses[2];
    attention->query_offsets = addresses[3], attention->log_sum_exp = addresses[4];
    attention->split = 0, attention->query_scales = 0, attention->query_tensor_scale = 0;
    attention->heads = head_count, attention->kv_heads = key_value_head_count, attention->depth = depth;
    attention->query_tokens = query_token_count, attention->query_stride = query_stride;
    attention->output_stride = output_stride, attention->keys_before = keys_before, attention->keys_after = keys_after;
    attention->tasks_begin = tasks_begin, attention->tasks_end = tasks_end;
    attention->packed_bytes = packed_bytes, attention->offsets_bytes = offsets_bytes;
    attention->log_sum_exp_bytes = log_sum_exp_bytes, attention->capability = capability;
    attention->scale2 = scale * NUMKONG_F32_LOG2E_;
    attention->query_tensor_present = 0, attention->query_scales_stride = 0,
    attention->head_bytes = depth * element_bytes;
    arguments.query_gradient_stride = query_gradient_stride;
    arguments.key_value_gradient_stride = key_value_gradient_stride;
    arguments.key_value_gradient_bytes = nk_min_of_two(key_gradient_bytes, value_gradient_bytes);
    arguments.scale = scale;
    nk_bind_bytes_metal_(call.encoder, &arguments, sizeof(arguments), 0);

    void *const keys_pipeline = nk_pipeline_metal_(call.context, source, keys_kernel, language_version);
    void *const queries_pipeline = nk_pipeline_metal_(call.context, source, queries_kernel, language_version);
    if (!keys_pipeline || !queries_pipeline) return nk_abort_metal_(&call, nk_device_code_mismatch_k);
    // Threadgroups walk the window's tasks along x and tiles of keys or folded query rows along y
    nk_size_t const key_value_bytes = gradient_row_bytes / sizeof(nk_f32_t) * 2 * element_bytes;
    nk_size_t const key_blocks = nk_size_divide_round_up_(packed_bytes / key_value_bytes, tile);
    nk_size_t const query_blocks = nk_size_divide_round_up_(rows / key_value_head_count, tile);
    nk_size_t const key_groups = nk_max_of_two(1, nk_min_of_two(64, key_blocks));
    nk_size_t const query_groups = nk_max_of_two(1, nk_min_of_two(64, query_blocks));
    nk_size_t const window = tasks_end - tasks_begin;
    nk_metal_size_t const group_threads = {threads, 1, 1};
    nk_metal_size_t const keys_grid = {nk_min_of_two(window, 65535 / key_groups), key_groups, 1};
    nk_metal_size_t const queries_grid = {nk_min_of_two(window, 65535 / query_groups), query_groups, 1};
    nk_encoder_metal_(&call, keys_pipeline);
    nk_attention_encode_metal_(&call, keys_grid, group_threads);
    nk_encoder_metal_(&call, queries_pipeline);
    return nk_dispatch_metal_(&call, queries_grid, group_threads);
}

#pragma endregion Launchers

#if NUMKONG_TARGET_METAL
#if NUMKONG_FAMILY_ATTENTION

#if NUMKONG_DTYPE_BF16

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_size_t *bytes) {
    return nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                         nk_attention_head_bytes_metal_(nk_bf16_k, depth), bytes);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_metal(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_bf16_t const *keys,
                                                     nk_size_t key_stride, nk_bf16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_bf16_k, depth), depth * sizeof(nk_bf16_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_bf16_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_bf16_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_bf16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_bf16_k, depth),
                                             depth * sizeof(nk_bf16_t), 0, key_value_head_count, depth, append_counts,
                                             segment_count, nk_cross_operand_serial_(nk_bf16_k, keys, key_stride),
                                             key_stride, nk_cross_operand_serial_(nk_bf16_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_bf16_metal_kernel_", "nk_attention_split_bf16_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_bf16_metal_kernel_", nk_attention_head_bytes_metal_(nk_bf16_k, depth),
        depth * sizeof(nk_bf16_t), 0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, nk_cross_operand_serial_(nk_bf16_k, queries, query_stride), query_stride,
        key_value_packed, output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes,
        stream);
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_attention_backward_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_backward_keys_bf16_metal_kernel_", "nk_attention_backward_queries_bf16_metal_kernel_", 8, 256,
        sizeof(nk_bf16_t), head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient, key_value_gradient_stride,
        tasks_begin, tasks_end, stream);
}
#endif

#if NUMKONG_DTYPE_F16

NUMKONG_API nk_status_t nk_attention_pack_size_f16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_size_t *bytes) {
    return nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                         nk_attention_head_bytes_metal_(nk_f16_k, depth), bytes);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_metal(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_f16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                    nk_f16_t const *values, nk_size_t value_stride,
                                                    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_f16_k, depth), depth * sizeof(nk_f16_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_f16_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_f16_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_f16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_f16_t const *keys, nk_size_t key_stride,
                                                      nk_f16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_f16_k, depth), depth * sizeof(nk_f16_t),
                                             0, key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_f16_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_f16_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_f16_metal_kernel_", "nk_attention_split_f16_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_f16_metal_kernel_", nk_attention_head_bytes_metal_(nk_f16_k, depth),
        depth * sizeof(nk_f16_t), 0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, nk_cross_operand_serial_(nk_f16_k, queries, query_stride), query_stride,
        key_value_packed, output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes,
        stream);
}
#endif

#if NUMKONG_DTYPE_E4M3

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_size_t *bytes) {
    return nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                         nk_attention_head_bytes_metal_(nk_e4m3_k, depth), bytes);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_metal(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_e4m3_t const *keys,
                                                     nk_size_t key_stride, nk_e4m3_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_e4m3_k, depth), depth * sizeof(nk_e4m3_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_e4m3_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_e4m3_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_e4m3_t const *keys, nk_size_t key_stride,
                                                       nk_e4m3_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_e4m3_k, depth),
                                             depth * sizeof(nk_e4m3_t), 0, key_value_head_count, depth, append_counts,
                                             segment_count, nk_cross_operand_serial_(nk_e4m3_k, keys, key_stride),
                                             key_stride, nk_cross_operand_serial_(nk_e4m3_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_e4m3_metal_kernel_", "nk_attention_split_e4m3_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_e4m3_metal_kernel_", nk_attention_head_bytes_metal_(nk_e4m3_k, depth),
        depth * sizeof(nk_e4m3_t), 0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, nk_cross_operand_serial_(nk_e4m3_k, queries, query_stride), query_stride,
        key_value_packed, output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes,
        stream);
}
#endif

#if NUMKONG_DTYPE_I8

NUMKONG_API nk_status_t nk_attention_pack_size_i8_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_size_t *bytes) {
    return nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                         nk_attention_head_bytes_metal_(nk_i8_k, depth), bytes);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_metal(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                   nk_i8_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_i8_k, depth), depth * sizeof(nk_i8_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_i8_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_i8_k, values, value_stride), value_stride, key_value_packed, tasks_begin, tasks_end,
        stream);
}

NUMKONG_API nk_status_t nk_attention_append_i8_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_i8_k, depth), depth * sizeof(nk_i8_t), 0,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_i8_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_i8_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_i8_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k, "nk_attention_packed_i8_metal_kernel_",
        "nk_attention_split_i8_metal_kernel_", "nk_attention_weights_i8_metal_kernel_",
        "nk_attention_merge_i8_metal_kernel_", nk_attention_head_bytes_metal_(nk_i8_k, depth), depth * sizeof(nk_i8_t),
        0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before, keys_after,
        nk_cross_operand_serial_(nk_i8_k, queries, query_stride), query_stride, key_value_packed, output, output_stride,
        log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_NVFP4

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_size_t *bytes) {
    return nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                         nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), bytes);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_metal(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 16 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_nvfp4_metal_kernel_", "nk_attention_pack_nvfp4_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), depth / 2, depth / 16, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_nvfp4_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_nvfp4_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 16 != 0) return nk_unexpected_dimensions_k;
    // The pack wrote its tensor scales on the device, and new rows must share them
    if ((nk_size_t)key_value_packed & 15) return nk_misaligned_k;
    nk_status_t const synchronized = nk_stream_synchronize_metal_(stream);
    if (synchronized != nk_success_k) return synchronized;
    nk_status_t const tensor_scales = nk_attention_append_tensor_scales_serial_(keys, values, key_value_packed);
    if (tensor_scales != nk_success_k) return tensor_scales;
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_nvfp4_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), depth / 2, depth / 16,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_nvfp4_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_nvfp4_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_nvfp4_metal_kernel_", "nk_attention_split_nvfp4_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_nvfp4_metal_kernel_", nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), depth / 2,
        depth / 16, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_nvfp4_k, queries, query_stride), query_stride, key_value_packed, output,
        output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP4

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_size_t *bytes) {
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), bytes);
    *bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_metal(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_mxfp4_metal_kernel_", "nk_attention_pack_mxfp4_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), depth / 2, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp4_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp4_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_mxfp4_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), depth / 2, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp4_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp4_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_mxfp4_metal_kernel_", "nk_attention_split_mxfp4_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp4_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), depth / 2,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp4_k, queries, query_stride), query_stride, key_value_packed, output,
        output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP6E2M3

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_size_t *bytes) {
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), bytes);
    *bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_mxfp6e2m3_metal_kernel_", "nk_attention_pack_mxfp6e2m3_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp6e2m3_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp6e2m3_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_mxfp6e2m3_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp6e2m3_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp6e2m3_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_mxfp6e2m3_metal_kernel_", "nk_attention_split_mxfp6e2m3_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp6e2m3_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp6e2m3_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP6E3M2

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_size_t *bytes) {
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), bytes);
    *bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_mxfp6e3m2_metal_kernel_", "nk_attention_pack_mxfp6e3m2_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp6e3m2_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp6e3m2_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_mxfp6e3m2_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp6e3m2_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp6e3m2_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_mxfp6e3m2_metal_kernel_", "nk_attention_split_mxfp6e3m2_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp6e3m2_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp6e3m2_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP8E4M3

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_size_t *bytes) {
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), bytes);
    *bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_mxfp8e4m3_metal_kernel_", "nk_attention_pack_mxfp8e4m3_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp8e4m3_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp8e4m3_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_mxfp8e4m3_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp8e4m3_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp8e4m3_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_mxfp8e4m3_metal_kernel_", "nk_attention_split_mxfp8e4m3_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp8e4m3_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp8e4m3_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP8E5M2

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_size_t *bytes) {
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), bytes);
    *bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_metal_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_metal_k, "nk_attention_directory_mxfp8e5m2_metal_kernel_", "nk_attention_pack_mxfp8e5m2_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp8e5m2_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp8e5m2_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_metal_k, "nk_attention_append_mxfp8e5m2_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp8e5m2_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp8e5m2_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before),
    workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_metal_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_metal_k,
        "nk_attention_packed_mxfp8e5m2_metal_kernel_", "nk_attention_split_mxfp8e5m2_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp8e5m2_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp8e5m2_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_attention_rope_f32_metal(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    return nk_attention_rope_launch_metal_("nk_attention_rope_f32_metal_kernel_", sizeof(nk_f32_t), x, cos, sin, y,
                                           rows, head_count, depth, x_stride, y_stride, stream);
}
#endif

#if NUMKONG_DTYPE_BF16
NUMKONG_API nk_status_t nk_attention_rope_bf16_metal(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                     nk_bf16_t *y, nk_size_t rows, nk_size_t head_count,
                                                     nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                     nk_stream_t stream) {
    return nk_attention_rope_launch_metal_("nk_attention_rope_bf16_metal_kernel_", sizeof(nk_bf16_t), x, cos, sin, y,
                                           rows, head_count, depth, x_stride, y_stride, stream);
}
#endif

#if NUMKONG_DTYPE_E4M3
NUMKONG_API nk_status_t nk_attention_rope_e4m3_metal(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                     nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count,
                                                     nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                     nk_stream_t stream) {
    return nk_attention_rope_launch_metal_("nk_attention_rope_e4m3_metal_kernel_", sizeof(nk_e4m3_t), x, cos, sin, y,
                                           rows, head_count, depth, x_stride, y_stride, stream);
}
#endif

#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_ATTENTION_METAL_H
