/**
 *  @file include/numkong/dots/apple9.h
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched Dot Products for Apple GPUs of Metal family 9, launched from C.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/metal.h
 *  @sa include/numkong/dots/apple9.metal, the kernels this embeds
 *
 *  The @c metal pack and launch contract over @c simdgroup_matrix products, the fastest multiply M3
 *  and M4 expose to Metal. Every signature matches @c metal's, and the packed B is @c metal's byte
 *  for byte. The kernels travel as their own <tt>.metal</tt> source, embedded after <tt>metal.metal</tt>, whose
 *  formats they widen, and compile on the device at first use under Metal 4.0, so M3 and M4 run
 *  them from macOS 26.
 *
 *  Only floats are here: their products are exact in the @c float accumulators, while integer sums
 *  past 2²⁴ would not be, and the @c metal capability already accumulates those exactly.
 */
#ifndef NUMKONG_DOTS_APPLE9_H
#define NUMKONG_DOTS_APPLE9_H

#if NUMKONG_ARCH_METAL_
#if NUMKONG_ARCH_METAL_APPLE9_
#include "numkong/dots/metal.h" // `nk_cross_encode_metal_`, `nk_define_cross_metal_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_dots_source_apple9_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/dots/metal.metal" suffix(, )
#embed "numkong/dots/apple9.metal" suffix(, )
#embed "numkong/spatials/apple9.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#pragma region Launchers

/** Threads one threadgroup runs, four simdgroups, as in the kernels. */
enum { nk_cross_threads_apple9_k = 128 };

/** @ref nk_cross_encode_metal_ over @c apple9 kernels, which read B in aligned 16-byte chunks. */
NUMKONG_INLINE nk_status_t nk_cross_launch_apple9_(char const *kernel, nk_cross_operand_t a, nk_cross_operand_t b,
                                                   nk_size_t b_extra_offset, void *c, nk_size_t result_bytes,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_size_t column_count,
                                                   nk_size_t depth, nk_size_t input_row_bytes, nk_size_t b_tail_bytes,
                                                   nk_size_t a_stride, nk_size_t b_stride, nk_size_t c_stride,
                                                   nk_u32_t upper_triangle, nk_size_t tile_side, nk_size_t scale_blocks,
                                                   nk_stream_t stream) {
    if (input_row_bytes && !scale_blocks && ((((nk_size_t)b.elements + b_extra_offset) | b_stride) & 15))
        return nk_misaligned_k;
    return nk_cross_encode_metal_(nk_dots_source_apple9_, NUMKONG_METAL_LANGUAGE_4_0_, nk_cross_threads_apple9_k,
                                  tile_side, kernel, a, b, b_extra_offset, c, result_bytes, rows_begin, rows_end,
                                  column_count, depth, input_row_bytes, b_tail_bytes, a_stride, b_stride, c_stride,
                                  upper_triangle, scale_blocks, stream);
}

#pragma endregion Launchers

#if NUMKONG_TARGET_APPLE9
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_F16
nk_define_cross_metal_(f16, apple9, f16, f32, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_cross_metal_(bf16, apple9, bf16, f32, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E4M3
nk_define_cross_metal_(e4m3, apple9, e4m3, f32, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_cross_metal_(e5m2, apple9, e5m2, f32, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_cross_metal_(e3m2, apple9, e3m2, f32, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_cross_metal_(e2m3, apple9, e2m3, f32, f32, 16, 1)
#endif
#if NUMKONG_DTYPE_E2M1
nk_define_cross_metal_(e2m1, apple9, e2m1x2, f32, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0
nk_define_cross_metal_(mxfp8e4m3, apple9, e4m3, f32, f32, 32, 1)
#endif
#if NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0
nk_define_cross_metal_(mxfp8e5m2, apple9, e5m2, f32, f32, 32, 1)
#endif
#if NUMKONG_DTYPE_E2M3 && NUMKONG_DTYPE_UE8M0
nk_define_cross_metal_(mxfp6e2m3, apple9, e2m3, f32, f32, 32, 1)
#endif
#if NUMKONG_DTYPE_E3M2 && NUMKONG_DTYPE_UE8M0
nk_define_cross_metal_(mxfp6e3m2, apple9, e3m2, f32, f32, 32, 1)
#endif
#if NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0
nk_define_cross_metal_(mxfp4, apple9, e2m1x2, f32, f32, 32, 2)
#endif
#if NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3
nk_define_cross_metal_(nvfp4, apple9, e2m1x2, f32, f32, 32, 2)
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_APPLE9

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_METAL_APPLE9_
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_DOTS_APPLE9_H
