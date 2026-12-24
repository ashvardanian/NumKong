/**
 *  @file include/numkong/attention/blackwellultra.cuh
 *  @author Ash Vardanian
 *  @date October 7, 2026
 *  @brief Ragged attention for the NVIDIA compute capability 10.3 parts, B300 and GB300.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/attention/blackwell.cuh
 *
 *  The Blackwell kernels, whose softmax warps find each row's maximum as they load S from tensor
 *  memory: <tt>tcgen05.ld.red</tt>, which only Blackwell Ultra has, returns the extreme of the 32 columns
 *  it loads beside them, where Blackwell reduces them after the load.
 */
#ifndef NUMKONG_ATTENTION_BLACKWELLULTRA_CUH
#define NUMKONG_ATTENTION_BLACKWELLULTRA_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELLULTRA_

#include "numkong/attention/blackwell.cuh" // `nk_define_attention_tma_blackwell_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Instructions

/** The largest of 32 consecutive F32 columns of this thread's lane, or their smallest when
 *  @p smallest, which <tt>tcgen05.ld.red</tt> reduces as it loads them. */
NUMKONG_DEVICE nk_f32_t nk_tmem_load_extreme_x32_blackwellultra_(nk_u32_t address, int smallest) {
    nk_u32_t values[32];
    nk_f32_t extreme;
    if (smallest)
        asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x32.min.f32 "                                                //
                     "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "                        //
                     "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];\n" //
                     "tcgen05.wait::ld.sync.aligned;\n"
                     : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3]), "=r"(values[4]),
                       "=r"(values[5]), "=r"(values[6]), "=r"(values[7]), "=r"(values[8]), "=r"(values[9]),
                       "=r"(values[10]), "=r"(values[11]), "=r"(values[12]), "=r"(values[13]), "=r"(values[14]),
                       "=r"(values[15]), "=r"(values[16]), "=r"(values[17]), "=r"(values[18]), "=r"(values[19]),
                       "=r"(values[20]), "=r"(values[21]), "=r"(values[22]), "=r"(values[23]), "=r"(values[24]),
                       "=r"(values[25]), "=r"(values[26]), "=r"(values[27]), "=r"(values[28]), "=r"(values[29]),
                       "=r"(values[30]), "=r"(values[31]), "=f"(extreme)
                     : "r"(address)
                     : "memory");
    else
        asm volatile("tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "                                                //
                     "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "                        //
                     "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];\n" //
                     "tcgen05.wait::ld.sync.aligned;\n"
                     : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3]), "=r"(values[4]),
                       "=r"(values[5]), "=r"(values[6]), "=r"(values[7]), "=r"(values[8]), "=r"(values[9]),
                       "=r"(values[10]), "=r"(values[11]), "=r"(values[12]), "=r"(values[13]), "=r"(values[14]),
                       "=r"(values[15]), "=r"(values[16]), "=r"(values[17]), "=r"(values[18]), "=r"(values[19]),
                       "=r"(values[20]), "=r"(values[21]), "=r"(values[22]), "=r"(values[23]), "=r"(values[24]),
                       "=r"(values[25]), "=r"(values[26]), "=r"(values[27]), "=r"(values[28]), "=r"(values[29]),
                       "=r"(values[30]), "=r"(values[31]), "=f"(extreme)
                     : "r"(address)
                     : "memory");
    return extreme;
}

#pragma endregion Instructions

#if NUMKONG_TARGET_BLACKWELLULTRA
#if NUMKONG_FAMILY_ATTENTION

/** @ref nk_attention_backward_prepare_ampere_ as the Blackwell Ultra tier's kernel. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_prepare_blackwellultra_kernel_(nk_attention_backward_arguments_t arguments) {
    nk_attention_backward_prepare_ampere_(&arguments);
}

/** @ref nk_attention_backward_prepare_single_blackwell_ as the Blackwell Ultra tier's kernel. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_prepare_single_blackwellultra_kernel_(
        __grid_constant__ nk_attention_backward_maps_blackwell_t const maps) {
    nk_attention_backward_prepare_single_blackwell_(&maps);
}

/** @ref nk_attention_backward_launch_kernels_blackwell_ over the tier's own preparing kernels. */
NUMKONG_INLINE nk_status_t nk_attention_backward_launch_blackwellultra_(void const *keys_kernel,
                                                                        void const *queries_kernel,
                                                                        nk_attention_backward_arguments_t arguments,
                                                                        void *workspace, nk_size_t workspace_bytes,
                                                                        nk_stream_t stream) {
    return nk_attention_backward_launch_kernels_blackwell_(
        (void const *)nk_attention_backward_prepare_blackwellultra_kernel_,
        (void const *)nk_attention_backward_prepare_single_blackwellultra_kernel_, keys_kernel, queries_kernel,
        arguments, workspace, workspace_bytes, stream);
}

/** @ref nk_attention_pack_directory_cuda_ as Blackwell Ultra's own kernel, for its packs. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_pack_directory_blackwellultra_kernel_(unsigned char *packed, nk_size_t key_value_head_count,
                                                       nk_size_t depth, nk_u32_t const *key_offsets,
                                                       nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                       nk_size_t row_bytes, nk_size_t directory_bytes,
                                                       nk_capability_t capability) {
    nk_attention_pack_directory_cuda_(packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                      row_bytes, directory_bytes, capability);
}

#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_attention_pack_size_simt_(bf16, blackwellultra)
nk_define_attention_packed_shape_cuda_(bf16, blackwellultra)
nk_define_attention_pack_blackwell_(bf16, blackwellultra, bf16)
nk_define_attention_append_blackwell_(bf16, blackwellultra, bf16)
nk_define_attention_tma_blackwell_(bf16, blackwellultra, bf16, 2, 0, nk_mma_f16_blackwell_, nk_mma_f16_tmem_blackwell_,
                                   nk_attention_weights_bf16_blackwell_, /*format=*/1)

/** Both BF16 backward kernels, on the Blackwell tensor-core passes when the launch gives them
 *  shared memory and the @c cuda kernels' loops when it does not. */
static __global__ void __launch_bounds__(nk_attention_backward_threads_blackwell_k, 1)
    nk_attention_backward_keys_bf16_blackwellultra_kernel_(
        __grid_constant__ nk_attention_backward_maps_blackwell_t const maps) {
    if (maps.single) nk_attention_backward_single_blackwell_(&maps);
    else if (nk_dynamic_shared_bytes_ampere_()) nk_attention_backward_keys_blackwell_(&maps);
    else nk_attention_backward_keys_bf16_cuda_(&maps.arguments);
}
static __global__ void __launch_bounds__(nk_attention_backward_threads_blackwell_k, 1)
    nk_attention_backward_queries_bf16_blackwellultra_kernel_(
        __grid_constant__ nk_attention_backward_maps_blackwell_t const maps) {
    if (nk_dynamic_shared_bytes_ampere_()) nk_attention_backward_queries_blackwell_(&maps);
    else nk_attention_backward_queries_bf16_cuda_(&maps.arguments);
}
nk_define_attention_backward_cuda_(bf16, blackwellultra, bf16, nk_attention_backward_launch_blackwellultra_,
                                   nk_attention_backward_workspace_size_blackwell_)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_attention_pack_size_simt_(f16, blackwellultra)
nk_define_attention_packed_shape_cuda_(f16, blackwellultra)
nk_define_attention_pack_blackwell_(f16, blackwellultra, f16)
nk_define_attention_append_blackwell_(f16, blackwellultra, f16)
nk_define_attention_tma_blackwell_(f16, blackwellultra, f16, 2, 0, nk_mma_f16_blackwell_, nk_mma_f16_tmem_blackwell_,
                                   nk_attention_weights_f16_blackwell_, /*format=*/0)
#endif

#pragma endregion F16

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_attention_pack_size_simt_(e4m3, blackwellultra)
nk_define_attention_packed_shape_cuda_(e4m3, blackwellultra)
nk_define_attention_pack_blackwell_(e4m3, blackwellultra, e4m3)
nk_define_attention_append_blackwell_(e4m3, blackwellultra, e4m3)
nk_define_attention_tma_blackwell_(e4m3, blackwellultra, e4m3, 1, 0, nk_mma_f8f6f4_blackwell_,
                                   nk_mma_f8f6f4_tmem_blackwell_, nk_attention_weights_e4m3_blackwell_,
                                   /*format=*/0)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_attention_baseline_cuda_(nvfp4, blackwellultra, nvfp4)
#endif

#pragma endregion E4M3

#pragma region I8

#if NUMKONG_DTYPE_I8
NUMKONG_API nk_status_t nk_attention_pack_size_i8_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    bytes = nk_attention_pack_size_simt_(
        key_value_head_count, token_count, segment_count,
        nk_size_round_up_to_multiple_(depth * nk_attention_pack_element_bytes_i8_blackwell_(depth),
                                      nk_attention_step_bytes_k));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}
nk_define_attention_packed_shape_cuda_(i8, blackwellultra)

static __global__ void __launch_bounds__(nk_attention_pack_threads_k, 1)
    nk_attention_pack_i8_blackwellultra_kernel_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                nk_size_t key_value_head_count, nk_size_t depth,
                                                nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                unsigned char *packed, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_payload_i8_blackwell_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, packed, tasks_begin, tasks_end);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_blackwellultra(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    nk_cross_operand_t const key = {keys, NUMKONG_NULL, 0, NUMKONG_NULL};
    nk_cross_operand_t const value = {values, NUMKONG_NULL, 0, NUMKONG_NULL};
    return nk_attention_pack_launch_cuda_(
        (void const *)nk_attention_pack_directory_blackwellultra_kernel_,
        (void const *)nk_attention_pack_i8_blackwellultra_kernel_, nk_cap_blackwellultra_k,
        nk_size_round_up_to_multiple_(depth * nk_attention_pack_element_bytes_i8_blackwell_(depth),
                                      nk_attention_step_bytes_k),
        &key, &value, key_value_head_count, depth, key_offsets, key_lengths, segment_count, key_stride, value_stride,
        key_value_packed, tasks_begin, tasks_end, stream);
}

nk_define_attention_append_blackwell_(i8, blackwellultra, i8)
nk_define_attention_tma_blackwell_(i8, blackwellultra, i8, 1, 1, nk_mma_f16_blackwell_, nk_mma_f16_tmem_blackwell_,
                                   nk_attention_weights_u8_blackwell_, /*format=*/0)
#endif

#pragma endregion I8
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_BLACKWELLULTRA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_BLACKWELLULTRA_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_ATTENTION_BLACKWELLULTRA_CUH
