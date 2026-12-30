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

#include "numkong/attention/blackwell.cuh" // `nk_define_attention_tma_entries_blackwell_`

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

/** The largest of this thread's 128 scores of a panel at tensor-memory address @p scores ,
 *  scaled to base 2, where only the extreme score gets scaled. */
NUMKONG_DEVICE nk_f32_t nk_attention_panel_maximum_blackwellultra_(nk_u32_t scores, nk_f32_t scale2) {
    /* A negative scale makes the smallest score the largest */
    int const smallest = scale2 < 0;
    nk_f32_t extreme = nk_tmem_load_extreme_x32_blackwellultra_(scores, smallest);
#pragma unroll nk_attention_later_chunks_blackwell_k
    for (unsigned chunk = 0; chunk != nk_attention_later_chunks_blackwell_k; ++chunk) {
        nk_f32_t const other = nk_tmem_load_extreme_x32_blackwellultra_(scores + (chunk + 1) * 32, smallest);
        extreme = smallest ? fminf(extreme, other) : fmaxf(extreme, other);
    }
    return extreme * scale2;
}

nk_define_attention_tile_blackwell_(nk_attention_tile_blackwellultra_, nk_attention_panel_maximum_blackwellultra_)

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
                                                       nk_size_t row_bytes, nk_size_t directory_bytes) {
    nk_attention_pack_directory_cuda_(packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                      row_bytes, directory_bytes);
}

#pragma region BF16

#if NUMKONG_DTYPE_BF16
nk_define_attention_tma_entries_blackwell_(bf16, blackwellultra, /*input_bytes=*/2, /*input_widens=*/0, /*format=*/1,
                                           nk_attention_tile_blackwellultra_, nk_attention_pack_payload_blackwell_,
                                           nk_attention_append_payload_blackwell_,
                                           nk_attention_pack_directory_blackwellultra_kernel_,
                                           nk_attention_fallback_bf16_cuda_, nk_attention_launch_bf16_blackwell_)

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
nk_define_attention_gradients_entries_simt_(blackwellultra, cuda, nk_attention_backward_launch_blackwellultra_,
                                            nk_attention_backward_workspace_size_blackwell_,
                                            nk_attention_backward_keys_bf16_blackwellultra_kernel_,
                                            nk_attention_backward_queries_bf16_blackwellultra_kernel_)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_attention_tma_entries_blackwell_(f16, blackwellultra, /*input_bytes=*/2, /*input_widens=*/0, /*format=*/0,
                                           nk_attention_tile_blackwellultra_, nk_attention_pack_payload_blackwell_,
                                           nk_attention_append_payload_blackwell_,
                                           nk_attention_pack_directory_blackwellultra_kernel_,
                                           nk_attention_fallback_f16_cuda_, nk_attention_launch_f16_blackwell_)
#endif

#pragma endregion F16

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_attention_tma_entries_blackwell_(e4m3, blackwellultra, /*input_bytes=*/1, /*input_widens=*/0, /*format=*/0,
                                           nk_attention_tile_blackwellultra_, nk_attention_pack_payload_blackwell_,
                                           nk_attention_append_payload_blackwell_,
                                           nk_attention_pack_directory_blackwellultra_kernel_,
                                           nk_attention_fallback_e4m3_cuda_, nk_attention_launch_e4m3_blackwell_)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_attention_baseline_entries_simt_(nvfp4, blackwellultra, cuda, nk_attention_fallback_nvfp4_cuda_,
                                           nk_attention_pack_directory_blackwellultra_kernel_)
#endif

#pragma endregion E4M3

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_attention_tma_entries_blackwell_(i8, blackwellultra, /*input_bytes=*/1, /*input_widens=*/1, /*format=*/0,
                                           nk_attention_tile_blackwellultra_, nk_attention_pack_payload_i8_blackwell_,
                                           nk_attention_append_payload_i8_blackwell_,
                                           nk_attention_pack_directory_blackwellultra_kernel_,
                                           nk_attention_fallback_i8_cuda_, nk_attention_launch_i8_blackwell_)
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
