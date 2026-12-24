/**
 *  @file include/numkong/dots/ada.cuh
 *  @author Ash Vardanian
 *  @date September 26, 2026
 *  @brief Float8 matrix instructions and Float6 relabelling for NVIDIA Ada, compute capability 8.9,
 *      and every GPU since.
 *
 *  The Float6 relabelling into Float8 that the Hopper, Blackwell and BlackwellRTX capabilities
 *  reuse, next to the <tt>cvt.*e4m3x2</tt> helpers of <tt>cast/ada.cuh</tt>. Ada runs no matrix kernels of its
 *  own, as its FP8 <tt>mma.sync</tt> keeps only 13 fraction bits of each 16-deep step; its element-wise
 *  kernels and bulk casts live in <tt>each/ada.cuh</tt> and <tt>cast/ada.cuh</tt>.
 */
#ifndef NUMKONG_DOTS_ADA_CUH
#define NUMKONG_DOTS_ADA_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_ADA_

#include "numkong/cast/ada.cuh" // `nk_f32x2_to_e4m3x2_ada_`, `nk_e4m3x2_to_f16x2_ada_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Instructions

NUMKONG_DEVICE void nk_mma_e5m2_ada_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                     nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second));
}

NUMKONG_DEVICE void nk_mma_e4m3_ada_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                     nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second));
}

#pragma endregion Instructions

#pragma region Conversions

/** Four E2M3 codes as E4M3 ones times 2⁻⁶: the five magnitude bits stay and the sign moves from
 *  bit 5 to bit 7. */
NUMKONG_DEVICE nk_u32_t nk_e2m3x4_to_e4m3x4_ada_(nk_u32_t codes) {
    return (codes & 0x1F1F1F1Fu) | ((codes << 2) & 0x80808080u);
}

/** Four E3M2 codes as E5M2 ones times 2⁻¹²: the five magnitude bits stay and the sign moves from
 *  bit 5 to bit 7. */
NUMKONG_DEVICE nk_u32_t nk_e3m2x4_to_e5m2x4_ada_(nk_u32_t codes) {
    return (codes & 0x1F1F1F1Fu) | ((codes << 2) & 0x80808080u);
}

/** One E2M3 code as the E4M3 code the tensor cores read. */
NUMKONG_DEVICE unsigned char nk_load_e2m3_to_e4m3_ada_(unsigned char code) {
    return (unsigned char)nk_e2m3x4_to_e4m3x4_ada_(code);
}

/** One E3M2 code as the E5M2 code the tensor cores read. */
NUMKONG_DEVICE unsigned char nk_load_e3m2_to_e5m2_ada_(unsigned char code) {
    return (unsigned char)nk_e3m2x4_to_e5m2x4_ada_(code);
}

#pragma endregion Conversions

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ADA_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_DOTS_ADA_CUH
