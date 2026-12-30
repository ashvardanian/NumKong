/**
 *  @file include/numkong/dots/apple10.h
 *  @author Ash Vardanian
 *  @date September 24, 2026
 *  @brief Batched Dot Products for Apple GPUs of Metal family 10, launched from C.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/apple10.metal, the kernels this embeds
 *  @sa include/numkong/dots/ampere.cuh, the CUDA sibling
 *
 *  Every signature matches @c metal's, whose pack, shape reader and launch core these reuse with
 *  wider padding. The kernels travel as their own <tt>.metal</tt> source, embedded after <tt>metal.metal</tt>,
 *  whose formats they widen, and compile on the device at first use under Metal 4.0, the first
 *  language version with tensor operations.
 */
#ifndef NUMKONG_DOTS_APPLE10_H
#define NUMKONG_DOTS_APPLE10_H

#if NUMKONG_ARCH_METAL_
#if NUMKONG_ARCH_METAL_APPLE10_
#include "numkong/dots/metal.h" // `nk_dots_launch_pieces_metal_`, `nk_define_dots_entries_metal_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_dots_source_apple10_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/dots/metal.metal" suffix(, )
#embed "numkong/dots/apple10.metal" suffix(, )
#embed "numkong/spatials/apple10.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#pragma region Launchers

/** Threads one threadgroup runs: the four simdgroups each kernel's @c matmul2d spans. */
enum { nk_dots_threads_apple10_k = 4 * 32 };

/** @ref nk_dots_launch_pieces_metal_ over the @c apple10 kernels. */
NUMKONG_INLINE nk_status_t nk_dots_launch_apple10_(
    char const *kernel, char const *join_kernel, nk_u32_t norm, nk_size_t slab_dimensions, nk_size_t slab_bytes,
    nk_dots_operand_t a, nk_dots_operand_t b, nk_size_t b_extra_offset, void *c, nk_size_t result_bytes,
    nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count, nk_size_t depth, nk_size_t input_row_bytes,
    nk_size_t b_tail_bytes, nk_size_t a_stride, nk_size_t b_stride, nk_size_t c_stride, nk_u32_t upper_triangle,
    nk_size_t tile_side, nk_size_t scale_blocks, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    return nk_dots_launch_pieces_metal_(
        nk_dots_source_apple10_, nk_dots_threads_apple10_k, tile_side, kernel, join_kernel, norm, slab_dimensions,
        slab_bytes, a, b, b_extra_offset, c, result_bytes, rows_begin, rows_end, column_count, depth, input_row_bytes,
        b_tail_bytes, a_stride, b_stride, c_stride, upper_triangle, scale_blocks, workspace, workspace_bytes, stream);
}

#pragma endregion Launchers

#if NUMKONG_TARGET_APPLE10
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_I8
nk_define_dots_entries_metal_(i8, apple10, i8, i32, u32, 64, 64, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_I4
nk_define_dots_entries_metal_(i4, apple10, i4x2, i32, u32, 64, 64, 2, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_U4
nk_define_dots_entries_metal_(u4, apple10, u4x2, u32, u32, 64, 64, 2, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_U8
nk_define_dots_entries_metal_(u8, apple10, u8, u32, u32, 64, 64, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_F16
nk_define_dots_entries_metal_(f16, apple10, f16, f32, f32, 32, 32, 1, nk_dots_launch_apple10_)
NUMKONG_API nk_status_t nk_dots_pack_transposed_f16_apple10(nk_f16_t const *b, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t b_stride, void *b_packed, nk_size_t columns_begin,
                                                            nk_size_t columns_end, nk_stream_t stream) {
    return nk_dots_pack_transposed_b16_metal_("nk_dots_pack_transposed_f16_metal_kernel_", b, columns, depth, b_stride,
                                              b_packed, columns_begin, columns_end, 32, stream);
}
#endif
#if NUMKONG_DTYPE_BF16
nk_define_dots_entries_metal_(bf16, apple10, bf16, f32, f32, 32, 32, 1, nk_dots_launch_apple10_)
NUMKONG_API nk_status_t nk_dots_pack_transposed_bf16_apple10(nk_bf16_t const *b, nk_size_t columns, nk_size_t depth,
                                                             nk_size_t b_stride, void *b_packed,
                                                             nk_size_t columns_begin, nk_size_t columns_end,
                                                             nk_stream_t stream) {
    return nk_dots_pack_transposed_b16_metal_("nk_dots_pack_transposed_bf16_metal_kernel_", b, columns, depth, b_stride,
                                              b_packed, columns_begin, columns_end, 32, stream);
}
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_dots_entries_metal_(e4m3, apple10, e4m3, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_dots_entries_metal_(e5m2, apple10, e5m2, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_dots_entries_metal_(e3m2, apple10, e3m2, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_dots_entries_metal_(e2m3, apple10, e2m3, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_dots_entries_metal_(e2m1, apple10, e2m1x2, f32, f32, 128, 32, 2, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_metal_(mxfp8e4m3, apple10, e4m3, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_metal_(mxfp8e5m2, apple10, e5m2, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_metal_(mxfp6e2m3, apple10, e2m3, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_metal_(mxfp6e3m2, apple10, e3m2, f32, f32, 64, 32, 1, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_metal_(mxfp4, apple10, e2m1x2, f32, f32, 64, 32, 2, nk_dots_launch_apple10_)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_metal_(nvfp4, apple10, e2m1x2, f32, f32, 64, 32, 2, nk_dots_launch_apple10_)
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_APPLE10

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_APPLE10_
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_DOTS_APPLE10_H
