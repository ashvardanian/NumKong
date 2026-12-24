/**
 *  @file include/numkong/attention/apple10.h
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Ragged attention on Apple family 10 GPUs, launched from C.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/attention/metal.h
 *  @sa include/numkong/attention/apple10.metal, the kernels this embeds
 *
 *  The @c metal pack and launch contract over @c matmul2d tiles on the Neural Accelerators, I8
 *  among them, as integer products sum exactly there. The kernels travel as their own <tt>.metal</tt>
 *  source, embedded after <tt>metal.metal</tt>, whose online softmax and decode path they share, and
 *  compile on the device at first use under Metal 4.0, the first with tensor operations. BF16
 *  gradients run on the same tiles.
 */
#ifndef NUMKONG_ATTENTION_APPLE10_H
#define NUMKONG_ATTENTION_APPLE10_H

#if NUMKONG_ARCH_METAL_
#if NUMKONG_ARCH_METAL_APPLE10_
#include "numkong/attention/metal.h" // `nk_attention_launch_metal_`, `nk_attention_pack_launch_metal_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_attention_source_apple10_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/attention/metal.metal" suffix(, )
#embed "numkong/attention/apple10.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#if NUMKONG_TARGET_APPLE10
#if NUMKONG_FAMILY_ATTENTION
#if NUMKONG_DTYPE_BF16

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                      nk_attention_head_bytes_metal_(nk_bf16_k, depth), &bytes));
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_apple10(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_bf16_t const *keys,
                                                       nk_size_t key_stride, nk_bf16_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_bf16_k, depth), depth * sizeof(nk_bf16_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_bf16_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_bf16_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_bf16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_bf16_t const *keys, nk_size_t key_stride,
                                                         nk_bf16_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_bf16_k, depth),
                                             depth * sizeof(nk_bf16_t), 0, key_value_head_count, depth, append_counts,
                                             segment_count, nk_cross_operand_serial_(nk_bf16_k, keys, key_stride),
                                             key_stride, nk_cross_operand_serial_(nk_bf16_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_bf16_apple10_kernel_", "nk_attention_split_bf16_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_bf16_metal_kernel_", nk_attention_head_bytes_metal_(nk_bf16_k, depth),
        depth * sizeof(nk_bf16_t), 0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, nk_cross_operand_serial_(nk_bf16_k, queries, query_stride), query_stride,
        key_value_packed, output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes,
        stream);
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_attention_backward_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_backward_keys_bf16_apple10_kernel_", "nk_attention_backward_queries_bf16_apple10_kernel_", 32,
        128, sizeof(nk_bf16_t), head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, queries, query_stride, key_value_packed, output, output_gradient, output_stride,
        log_sum_exp, query_gradient, query_gradient_stride, key_gradient, value_gradient, key_value_gradient_stride,
        tasks_begin, tasks_end, stream);
}
#endif

#if NUMKONG_DTYPE_F16

NUMKONG_API nk_status_t nk_attention_pack_size_f16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                      nk_attention_head_bytes_metal_(nk_f16_k, depth), &bytes));
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_apple10(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_f16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_f16_t const *keys,
                                                      nk_size_t key_stride, nk_f16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_f16_k, depth), depth * sizeof(nk_f16_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_f16_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_f16_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_f16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_f16_t const *keys, nk_size_t key_stride,
                                                        nk_f16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_f16_k, depth), depth * sizeof(nk_f16_t),
                                             0, key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_f16_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_f16_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_f16_apple10_kernel_", "nk_attention_split_f16_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_f16_metal_kernel_", nk_attention_head_bytes_metal_(nk_f16_k, depth),
        depth * sizeof(nk_f16_t), 0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, nk_cross_operand_serial_(nk_f16_k, queries, query_stride), query_stride,
        key_value_packed, output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes,
        stream);
}
#endif

#if NUMKONG_DTYPE_E4M3

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                      nk_attention_head_bytes_metal_(nk_e4m3_k, depth), &bytes));
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_apple10(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_e4m3_t const *keys,
                                                       nk_size_t key_stride, nk_e4m3_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_e4m3_k, depth), depth * sizeof(nk_e4m3_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_e4m3_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_e4m3_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_e4m3_k, depth),
                                             depth * sizeof(nk_e4m3_t), 0, key_value_head_count, depth, append_counts,
                                             segment_count, nk_cross_operand_serial_(nk_e4m3_k, keys, key_stride),
                                             key_stride, nk_cross_operand_serial_(nk_e4m3_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_e4m3_apple10_kernel_", "nk_attention_split_e4m3_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_e4m3_metal_kernel_", nk_attention_head_bytes_metal_(nk_e4m3_k, depth),
        depth * sizeof(nk_e4m3_t), 0, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
        keys_before, keys_after, nk_cross_operand_serial_(nk_e4m3_k, queries, query_stride), query_stride,
        key_value_packed, output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes,
        stream);
}
#endif

#if NUMKONG_DTYPE_I8

NUMKONG_API nk_status_t nk_attention_pack_size_i8_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                      nk_attention_head_bytes_metal_(nk_i8_k, depth), &bytes));
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_apple10(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                     nk_i8_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream) {
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_metal_kernel_", "nk_attention_pack_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_i8_k, depth), depth * sizeof(nk_i8_t), 0, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_i8_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_i8_k, values, value_stride), value_stride, key_value_packed, tasks_begin, tasks_end,
        stream);
}

NUMKONG_API nk_status_t nk_attention_append_i8_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_i8_k, depth), depth * sizeof(nk_i8_t), 0,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_i8_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_i8_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    return nk_attention_launch_metal_(nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
                                      "nk_attention_packed_i8_apple10_kernel_", "nk_attention_split_i8_metal_kernel_",
                                      "nk_attention_weights_i8_metal_kernel_", "nk_attention_merge_i8_metal_kernel_",
                                      nk_attention_head_bytes_metal_(nk_i8_k, depth), depth * sizeof(nk_i8_t), 0,
                                      head_count, key_value_head_count, depth, query_offsets, query_token_count, scale,
                                      keys_before, keys_after, nk_cross_operand_serial_(nk_i8_k, queries, query_stride),
                                      query_stride, key_value_packed, output, output_stride, log_sum_exp, tasks_begin,
                                      tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_NVFP4

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    return nk_workspace_fill_pack_(
        workspace, &bytes,
        nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                      nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), &bytes));
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_apple10(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_nvfp4_cref_t const *keys, nk_size_t key_stride, nk_nvfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 16 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_nvfp4_metal_kernel_", "nk_attention_pack_nvfp4_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), depth / 2, depth / 16, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_nvfp4_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_nvfp4_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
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
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_nvfp4_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), depth / 2, depth / 16,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_nvfp4_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_nvfp4_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_apple10(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_nvfp4_apple10_kernel_", "nk_attention_split_nvfp4_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_nvfp4_metal_kernel_", nk_attention_head_bytes_metal_(nk_nvfp4_k, depth), depth / 2,
        depth / 16, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_nvfp4_k, queries, query_stride), query_stride, key_value_packed, output,
        output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP4

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), &bytes);
    bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_apple10(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp4_cref_t const *keys, nk_size_t key_stride, nk_mxfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_mxfp4_metal_kernel_", "nk_attention_pack_mxfp4_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), depth / 2, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp4_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp4_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_mxfp4_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), depth / 2, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp4_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp4_k, values, value_stride), value_stride,
                                             key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_apple10(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_mxfp4_apple10_kernel_", "nk_attention_split_mxfp4_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp4_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp4_k, depth), depth / 2,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp4_k, queries, query_stride), query_stride, key_value_packed, output,
        output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP6E2M3

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), &bytes);
    bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_mxfp6e2m3_metal_kernel_", "nk_attention_pack_mxfp6e2m3_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp6e2m3_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp6e2m3_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_mxfp6e2m3_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp6e2m3_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp6e2m3_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_mxfp6e2m3_apple10_kernel_", "nk_attention_split_mxfp6e2m3_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp6e2m3_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp6e2m3_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp6e2m3_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP6E3M2

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), &bytes);
    bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_mxfp6e3m2_metal_kernel_", "nk_attention_pack_mxfp6e3m2_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp6e3m2_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp6e3m2_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_mxfp6e3m2_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp6e3m2_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp6e3m2_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_mxfp6e3m2_apple10_kernel_", "nk_attention_split_mxfp6e3m2_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp6e3m2_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp6e3m2_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp6e3m2_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP8E4M3

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), &bytes);
    bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_mxfp8e4m3_metal_kernel_", "nk_attention_pack_mxfp8e4m3_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp8e4m3_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp8e4m3_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_mxfp8e4m3_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp8e4m3_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp8e4m3_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_mxfp8e4m3_apple10_kernel_", "nk_attention_split_mxfp8e4m3_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp8e4m3_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp8e4m3_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp8e4m3_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#if NUMKONG_DTYPE_MXFP8E5M2

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    nk_attention_pack_size_metal_(key_value_head_count, depth, token_count, segment_count,
                                  nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), &bytes);
    bytes += nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream) {
    return nk_attention_packed_shape_metal_(key_value_packed, key_value_head_count, depth, segments, key_offsets,
                                            key_lengths, nk_cap_apple10_k, stream);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_pack_launch_metal_(
        nk_cap_apple10_k, "nk_attention_directory_mxfp8e5m2_metal_kernel_", "nk_attention_pack_mxfp8e5m2_metal_kernel_",
        nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), depth, depth / 32, key_value_head_count, depth,
        key_offsets, key_lengths, segment_count, nk_cross_operand_serial_(nk_mxfp8e5m2_k, keys, key_stride), key_stride,
        nk_cross_operand_serial_(nk_mxfp8e5m2_k, values, value_stride), value_stride, key_value_packed, tasks_begin,
        tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream) {
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    return nk_attention_append_launch_metal_(nk_cap_apple10_k, "nk_attention_append_mxfp8e5m2_metal_kernel_",
                                             nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), depth, depth / 32,
                                             key_value_head_count, depth, append_counts, segment_count,
                                             nk_cross_operand_serial_(nk_mxfp8e5m2_k, keys, key_stride), key_stride,
                                             nk_cross_operand_serial_(nk_mxfp8e5m2_k, values, value_stride),
                                             value_stride, key_value_packed, tasks_begin, tasks_end, stream);
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace,
                              nk_attention_split_size_metal_(head_count, depth, query_token_count, keys_before), 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_attention_launch_metal_(
        nk_attention_source_apple10_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cap_apple10_k,
        "nk_attention_packed_mxfp8e5m2_apple10_kernel_", "nk_attention_split_mxfp8e5m2_metal_kernel_", NUMKONG_NULL,
        "nk_attention_merge_mxfp8e5m2_metal_kernel_", nk_attention_head_bytes_metal_(nk_mxfp8e5m2_k, depth), depth,
        depth / 32, head_count, key_value_head_count, depth, query_offsets, query_token_count, scale, keys_before,
        keys_after, nk_cross_operand_serial_(nk_mxfp8e5m2_k, queries, query_stride), query_stride, key_value_packed,
        output, output_stride, log_sum_exp, tasks_begin, tasks_end, workspace, workspace_bytes, stream);
}
#endif

#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_APPLE10

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_APPLE10_
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_ATTENTION_APPLE10_H
