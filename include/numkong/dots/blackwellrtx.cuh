/**
 *  @file include/numkong/dots/blackwellrtx.cuh
 *  @author Ash Vardanian
 *  @date September 22, 2026
 *  @brief SIMD-accelerated Batched Dot Products for the NVIDIA compute capability 12.x family.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/ampere.cuh
 *
 *  The Ampere tile, with each 32-byte sub-slab going to the tensor cores as it is. Float8 and
 *  Float6 take one <tt>mma.m16n8k32.kind::f8f6f4</tt> per 16 × 8 output, at twice the 16-bit rate; the MMA
 *  reads a Float6 code from the low 6 bits of each byte, which is how @c nk_e3m2_t and @c nk_e2m3_t
 *  already store it. Float4 takes one block-scaled <tt>mma.m16n8k64.kind::mxf4</tt> with every scale at
 *  2⁰, at four times the 16-bit rate, straight from packed nibble pairs. NVFP4 takes the same shape
 *  as <tt>kind::mxf4nvf4</tt>, its UE4M3 block scales as stored. Only the 12.x family carries these
 *  instructions, so every other device pass traps.
 */
#ifndef NUMKONG_DOTS_BLACKWELLRTX_CUH
#define NUMKONG_DOTS_BLACKWELLRTX_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELLRTX_

#include "numkong/dots/ampere.cuh" // `nk_cross_scaled_shared_ampere_t`

#if defined(__cplusplus)
extern "C" {
#endif

/*  Each dtype launches the Ampere shape under its own stem, so the generators paste it. */
enum {
    nk_cross_blocks_blackwellrtx_k = nk_cross_blocks_ampere_k,
    nk_cross_threads_e5m2_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e5m2_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_e5m2_blackwellrtx_k = 0,
    nk_cross_slab_bytes_e5m2_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e4m3_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e4m3_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_e4m3_blackwellrtx_k = 0,
    nk_cross_slab_bytes_e4m3_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e3m2_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e3m2_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_e3m2_blackwellrtx_k = 0,
    nk_cross_slab_bytes_e3m2_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e2m3_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e2m3_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_e2m3_blackwellrtx_k = 0,
    nk_cross_slab_bytes_e2m3_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e2m1_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e2m1_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_e2m1_blackwellrtx_k = 0,
    nk_cross_slab_bytes_e2m1_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_nvfp4_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_nvfp4_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_nvfp4_blackwellrtx_k = sizeof(nk_cross_scaled_shared_ampere_t),
    nk_cross_slab_bytes_nvfp4_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp4_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_mxfp4_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_mxfp4_blackwellrtx_k = sizeof(nk_cross_scaled_shared_ampere_t),
    nk_cross_slab_bytes_mxfp4_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp8e4m3_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_mxfp8e4m3_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_mxfp8e4m3_blackwellrtx_k = sizeof(nk_cross_scaled_shared_ampere_t),
    nk_cross_slab_bytes_mxfp8e4m3_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp8e5m2_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_mxfp8e5m2_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_mxfp8e5m2_blackwellrtx_k = sizeof(nk_cross_scaled_shared_ampere_t),
    nk_cross_slab_bytes_mxfp8e5m2_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp6e2m3_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_mxfp6e2m3_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_mxfp6e2m3_blackwellrtx_k = sizeof(nk_cross_scaled_shared_ampere_t),
    nk_cross_slab_bytes_mxfp6e2m3_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp6e3m2_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_mxfp6e3m2_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_shared_bytes_mxfp6e3m2_blackwellrtx_k = sizeof(nk_cross_scaled_shared_ampere_t),
    nk_cross_slab_bytes_mxfp6e3m2_blackwellrtx_k = nk_cross_slab_bytes_ampere_k,
};

#pragma region Instructions

NUMKONG_DEVICE void nk_mma_e5m2_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                              nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e5m2.e5m2.f32 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second));
}

NUMKONG_DEVICE void nk_mma_e4m3_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                              nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second));
}

NUMKONG_DEVICE void nk_mma_e3m2_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                              nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e3m2.f32 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second));
}

NUMKONG_DEVICE void nk_mma_e2m3_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                              nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m3.e2m3.f32 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second));
}

/*  One 16 × 8 × 64 step from nibble pairs, both block scales at 2⁰ so the products are the codes'
 *  own. */
NUMKONG_DEVICE void nk_mma_e2m1_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                              nk_u32_t b_second) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %10, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(0x7F7F7F7Fu));
}

/*  One 16 × 8 × 64 NVFP4 step from nibble pairs, each 16-deep block scaled by one UE4M3 byte of
 *  @p a_scales and @p b_scales, lowest block in the low byte. Lane l supplies the scales of A row
 *  l / 4 + 8 · (l mod 2) and of B column l / 4. */
NUMKONG_DEVICE void nk_mma_nvfp4_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                               nk_u32_t b_second, nk_u32_t a_scales, nk_u32_t b_scales) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X" //
                 ".f32.e2m1.e2m1.f32.ue4m3 "                                                  //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(a_scales),
                   "r"(b_scales));
}

/*  One 16 × 8 × 64 MXFP4 step from nibble pairs, each 32-deep block scaled by one rebased UE8M0
 *  byte of @p a_scales and @p b_scales, lower block in the low byte. Lane l supplies the scales of
 *  A row l / 4 + 8 · (l mod 2) and of B column l / 4. */
NUMKONG_DEVICE void nk_mma_mxfp4_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                               nk_u32_t b_second, nk_u32_t a_scales, nk_u32_t b_scales) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 " //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(a_scales),
                   "r"(b_scales));
}

/*  One 16 × 8 × 32 mxfp8e4m3 step, each 32-deep block scaled by one rebased UE8M0 byte of
 *  @p a_scales and @p b_scales. Lane l supplies the scale of A row l / 4 + 8 · (l mod 2) and of
 *  B column l / 4. */
NUMKONG_DEVICE void nk_mma_mxfp8e4m3_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                                   nk_u32_t b_second, nk_u32_t a_scales, nk_u32_t b_scales) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X" //
                 ".f32.e4m3.e4m3.f32.ue8m0 "                                                  //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(a_scales),
                   "r"(b_scales));
}

/*  One 16 × 8 × 32 mxfp8e5m2 step, each 32-deep block scaled by one rebased UE8M0 byte of
 *  @p a_scales and @p b_scales. Lane l supplies the scale of A row l / 4 + 8 · (l mod 2) and of
 *  B column l / 4. */
NUMKONG_DEVICE void nk_mma_mxfp8e5m2_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                                   nk_u32_t b_second, nk_u32_t a_scales, nk_u32_t b_scales) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X" //
                 ".f32.e5m2.e5m2.f32.ue8m0 "                                                  //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(a_scales),
                   "r"(b_scales));
}

/*  One 16 × 8 × 32 mxfp6e2m3 step, each 32-deep block scaled by one rebased UE8M0 byte of
 *  @p a_scales and @p b_scales. Lane l supplies the scale of A row l / 4 + 8 · (l mod 2) and of
 *  B column l / 4. */
NUMKONG_DEVICE void nk_mma_mxfp6e2m3_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                                   nk_u32_t b_second, nk_u32_t a_scales, nk_u32_t b_scales) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X" //
                 ".f32.e2m3.e2m3.f32.ue8m0 "                                                  //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(a_scales),
                   "r"(b_scales));
}

/*  One 16 × 8 × 32 mxfp6e3m2 step, each 32-deep block scaled by one rebased UE8M0 byte of
 *  @p a_scales and @p b_scales. Lane l supplies the scale of A row l / 4 + 8 · (l mod 2) and of
 *  B column l / 4. */
NUMKONG_DEVICE void nk_mma_mxfp6e3m2_blackwellrtx_(nk_fui32_t accumulator[4], nk_u32_t const a[4], nk_u32_t b_first,
                                                   nk_u32_t b_second, nk_u32_t a_scales, nk_u32_t b_scales) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X" //
                 ".f32.e3m2.e3m2.f32.ue8m0 "                                                  //
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(accumulator[0].f), "+f"(accumulator[1].f), "+f"(accumulator[2].f), "+f"(accumulator[3].f)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b_first), "r"(b_second), "r"(a_scales),
                   "r"(b_scales));
}

#pragma endregion Instructions

#pragma region Multiplies

NUMKONG_DEVICE void nk_dots_e5m2_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                        nk_u32_t const b[8][2]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_e5m2_blackwellrtx_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile][0],
                                      b[column_tile][1]);
}

NUMKONG_DEVICE void nk_dots_e4m3_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                        nk_u32_t const b[8][2]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_e4m3_blackwellrtx_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile][0],
                                      b[column_tile][1]);
}

NUMKONG_DEVICE void nk_dots_e3m2_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                        nk_u32_t const b[8][2]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_e3m2_blackwellrtx_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile][0],
                                      b[column_tile][1]);
}

NUMKONG_DEVICE void nk_dots_e2m3_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                        nk_u32_t const b[8][2]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_e2m3_blackwellrtx_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile][0],
                                      b[column_tile][1]);
}

NUMKONG_DEVICE void nk_dots_e2m1_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                        nk_u32_t const b[8][2]) {
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_e2m1_blackwellrtx_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile][0],
                                      b[column_tile][1]);
}

/*  Each warp's fragments take the scales of one 64-deep step, word @p sub_slab of every row's two:
 *  this lane's A row of each 16-row tile and its B column of each 8-column tile. */
NUMKONG_DEVICE void nk_dots_nvfp4_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                         nk_u32_t const b[8][2],
                                                         nk_cross_scaled_shared_ampere_t const *shared, unsigned stage,
                                                         unsigned sub_slab) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2;
    unsigned const scaled_row = (warp >> 1) * 64 + group + (lane & 1) * 8, warp_column = (warp & 1) * 64;
    nk_u32_t b_scales[8];
#pragma unroll 8
    for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
        b_scales[column_tile] = shared->scales[stage][1][warp_column + column_tile * 8 + group][sub_slab];
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile) {
        nk_u32_t const a_scales = shared->scales[stage][0][scaled_row + row_tile * 16][sub_slab];
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_nvfp4_blackwellrtx_(accumulators[row_tile][column_tile], a[row_tile], b[column_tile][0],
                                       b[column_tile][1], a_scales, b_scales[column_tile]);
    }
}

/** The FP4 or FP6 @p codes of a block as zeros when the low byte of its UE8M0 @p scale is zero,
 *  which the MMA would read as 2⁻¹²⁷ and the serial backends read as zero. */
NUMKONG_DEVICE nk_u32_t nk_cross_mask_ue8m0_blackwellrtx_(nk_u32_t codes, nk_u32_t scale) {
    return scale & 0xFFu ? codes : 0;
}

/** As @c nk_cross_mask_ue8m0_blackwellrtx_ for E4M3 codes, keeping NaNs as the NaN @c 0x7F a zero
 *  scale makes of them. */
NUMKONG_DEVICE nk_u32_t nk_cross_mask_e4m3x4_blackwellrtx_(nk_u32_t codes, nk_u32_t scale) {
    return scale & 0xFFu ? codes : nk_e4m3x4_zero_scaled_simt_(codes);
}

/** As @c nk_cross_mask_ue8m0_blackwellrtx_ for E5M2 codes, turning NaNs and infinities into the
 *  NaN @c 0x7F a zero scale makes of them. */
NUMKONG_DEVICE nk_u32_t nk_cross_mask_e5m2x4_blackwellrtx_(nk_u32_t codes, nk_u32_t scale) {
    return scale & 0xFFu ? codes : nk_e5m2x4_zero_scaled_simt_(codes);
}

/*  A 32-byte sub-slab is two MXFP4 blocks: fragments 0 and 1 of A and the first of B hold the lower
 *  block, scaled by the low byte of each row's word. */
NUMKONG_DEVICE void nk_dots_mxfp4_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                         nk_u32_t const b[8][2],
                                                         nk_cross_scaled_shared_ampere_t const *shared, unsigned stage,
                                                         unsigned sub_slab) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2;
    unsigned const warp_row = (warp >> 1) * 64 + group, warp_column = (warp & 1) * 64 + group;
    nk_u32_t b_scales[8], b_codes[8][2];
#pragma unroll 8
    for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
        b_scales[column_tile] = shared->scales[stage][1][warp_column + column_tile * 8][sub_slab];
        b_codes[column_tile][0] = nk_cross_mask_ue8m0_blackwellrtx_(b[column_tile][0], b_scales[column_tile]);
        b_codes[column_tile][1] = nk_cross_mask_ue8m0_blackwellrtx_(b[column_tile][1], b_scales[column_tile] >> 8);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile) {
        nk_u32_t const top = shared->scales[stage][0][warp_row + row_tile * 16][sub_slab];
        nk_u32_t const bottom = shared->scales[stage][0][warp_row + row_tile * 16 + 8][sub_slab];
        nk_u32_t const a_codes[4] = {nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][0], top),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][1], bottom),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][2], top >> 8),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][3], bottom >> 8)};
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_mxfp4_blackwellrtx_(accumulators[row_tile][column_tile], a_codes, b_codes[column_tile][0],
                                       b_codes[column_tile][1], lane & 1 ? bottom : top, b_scales[column_tile]);
    }
}

/*  A 32-byte sub-slab is one mxfp8e4m3 block, a code per byte, scaled by each row's word. */
NUMKONG_DEVICE void nk_dots_mxfp8e4m3_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                             nk_u32_t const b[8][2],
                                                             nk_cross_scaled_shared_ampere_t const *shared,
                                                             unsigned stage, unsigned sub_slab) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2;
    unsigned const warp_row = (warp >> 1) * 64 + group, warp_column = (warp & 1) * 64 + group;
    nk_u32_t b_scales[8], b_codes[8][2];
#pragma unroll 8
    for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
        b_scales[column_tile] = shared->scales[stage][1][warp_column + column_tile * 8][sub_slab];
        b_codes[column_tile][0] = nk_cross_mask_e4m3x4_blackwellrtx_(b[column_tile][0], b_scales[column_tile]);
        b_codes[column_tile][1] = nk_cross_mask_e4m3x4_blackwellrtx_(b[column_tile][1], b_scales[column_tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile) {
        nk_u32_t const top = shared->scales[stage][0][warp_row + row_tile * 16][sub_slab];
        nk_u32_t const bottom = shared->scales[stage][0][warp_row + row_tile * 16 + 8][sub_slab];
        nk_u32_t const a_codes[4] = {nk_cross_mask_e4m3x4_blackwellrtx_(a[row_tile][0], top),
                                     nk_cross_mask_e4m3x4_blackwellrtx_(a[row_tile][1], bottom),
                                     nk_cross_mask_e4m3x4_blackwellrtx_(a[row_tile][2], top),
                                     nk_cross_mask_e4m3x4_blackwellrtx_(a[row_tile][3], bottom)};
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_mxfp8e4m3_blackwellrtx_(accumulators[row_tile][column_tile], a_codes, b_codes[column_tile][0],
                                           b_codes[column_tile][1], lane & 1 ? bottom : top, b_scales[column_tile]);
    }
}

/*  A 32-byte sub-slab is one mxfp8e5m2 block, a code per byte, scaled by each row's word. */
NUMKONG_DEVICE void nk_dots_mxfp8e5m2_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                             nk_u32_t const b[8][2],
                                                             nk_cross_scaled_shared_ampere_t const *shared,
                                                             unsigned stage, unsigned sub_slab) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2;
    unsigned const warp_row = (warp >> 1) * 64 + group, warp_column = (warp & 1) * 64 + group;
    nk_u32_t b_scales[8], b_codes[8][2];
#pragma unroll 8
    for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
        b_scales[column_tile] = shared->scales[stage][1][warp_column + column_tile * 8][sub_slab];
        b_codes[column_tile][0] = nk_cross_mask_e5m2x4_blackwellrtx_(b[column_tile][0], b_scales[column_tile]);
        b_codes[column_tile][1] = nk_cross_mask_e5m2x4_blackwellrtx_(b[column_tile][1], b_scales[column_tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile) {
        nk_u32_t const top = shared->scales[stage][0][warp_row + row_tile * 16][sub_slab];
        nk_u32_t const bottom = shared->scales[stage][0][warp_row + row_tile * 16 + 8][sub_slab];
        nk_u32_t const a_codes[4] = {nk_cross_mask_e5m2x4_blackwellrtx_(a[row_tile][0], top),
                                     nk_cross_mask_e5m2x4_blackwellrtx_(a[row_tile][1], bottom),
                                     nk_cross_mask_e5m2x4_blackwellrtx_(a[row_tile][2], top),
                                     nk_cross_mask_e5m2x4_blackwellrtx_(a[row_tile][3], bottom)};
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_mxfp8e5m2_blackwellrtx_(accumulators[row_tile][column_tile], a_codes, b_codes[column_tile][0],
                                           b_codes[column_tile][1], lane & 1 ? bottom : top, b_scales[column_tile]);
    }
}

/*  A 32-byte sub-slab is one mxfp6e2m3 block, a code per byte, scaled by each row's word. */
NUMKONG_DEVICE void nk_dots_mxfp6e2m3_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                             nk_u32_t const b[8][2],
                                                             nk_cross_scaled_shared_ampere_t const *shared,
                                                             unsigned stage, unsigned sub_slab) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2;
    unsigned const warp_row = (warp >> 1) * 64 + group, warp_column = (warp & 1) * 64 + group;
    nk_u32_t b_scales[8], b_codes[8][2];
#pragma unroll 8
    for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
        b_scales[column_tile] = shared->scales[stage][1][warp_column + column_tile * 8][sub_slab];
        b_codes[column_tile][0] = nk_cross_mask_ue8m0_blackwellrtx_(b[column_tile][0], b_scales[column_tile]);
        b_codes[column_tile][1] = nk_cross_mask_ue8m0_blackwellrtx_(b[column_tile][1], b_scales[column_tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile) {
        nk_u32_t const top = shared->scales[stage][0][warp_row + row_tile * 16][sub_slab];
        nk_u32_t const bottom = shared->scales[stage][0][warp_row + row_tile * 16 + 8][sub_slab];
        nk_u32_t const a_codes[4] = {nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][0], top),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][1], bottom),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][2], top),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][3], bottom)};
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_mxfp6e2m3_blackwellrtx_(accumulators[row_tile][column_tile], a_codes, b_codes[column_tile][0],
                                           b_codes[column_tile][1], lane & 1 ? bottom : top, b_scales[column_tile]);
    }
}

/*  A 32-byte sub-slab is one mxfp6e3m2 block, a code per byte, scaled by each row's word. */
NUMKONG_DEVICE void nk_dots_mxfp6e3m2_multiply_blackwellrtx_(nk_fui32_t accumulators[4][8][4], nk_u32_t const a[4][4],
                                                             nk_u32_t const b[8][2],
                                                             nk_cross_scaled_shared_ampere_t const *shared,
                                                             unsigned stage, unsigned sub_slab) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2;
    unsigned const warp_row = (warp >> 1) * 64 + group, warp_column = (warp & 1) * 64 + group;
    nk_u32_t b_scales[8], b_codes[8][2];
#pragma unroll 8
    for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
        b_scales[column_tile] = shared->scales[stage][1][warp_column + column_tile * 8][sub_slab];
        b_codes[column_tile][0] = nk_cross_mask_ue8m0_blackwellrtx_(b[column_tile][0], b_scales[column_tile]);
        b_codes[column_tile][1] = nk_cross_mask_ue8m0_blackwellrtx_(b[column_tile][1], b_scales[column_tile]);
    }
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile) {
        nk_u32_t const top = shared->scales[stage][0][warp_row + row_tile * 16][sub_slab];
        nk_u32_t const bottom = shared->scales[stage][0][warp_row + row_tile * 16 + 8][sub_slab];
        nk_u32_t const a_codes[4] = {nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][0], top),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][1], bottom),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][2], top),
                                     nk_cross_mask_ue8m0_blackwellrtx_(a[row_tile][3], bottom)};
#pragma unroll 8
        for (unsigned column_tile = 0; column_tile != 8; ++column_tile)
            nk_mma_mxfp6e3m2_blackwellrtx_(accumulators[row_tile][column_tile], a_codes, b_codes[column_tile][0],
                                           b_codes[column_tile][1], lane & 1 ? bottom : top, b_scales[column_tile]);
    }
}

#pragma endregion Multiplies

#pragma region Tiles

/** Walks @p piece of a E5M2 tile into @p accumulators and the running norms of @p position ,
 *  clearing both when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e5m2_blackwellrtx_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                             nk_diagonal_band_t band,
                                                             nk_cross_tile_arguments_t const *arguments,
                                                             nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                             nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        position->row_norm.f = 0, position->column_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        __syncthreads();
        nk_byte_t *a_stage = shared->stages[read_stage][0], *b_stage = shared->stages[read_stage][1];
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
            nk_dots_e5m2_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
        }
        nk_cross_prefetch_ampere_(shared, arguments, first_row, first_column, slab, end_slab, write_stage);
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_stage_norm_e5m2_ampere_(a_stage, &position->row_norm.f);
            if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e5m2_ampere_(b_stage, &position->column_norm.f);
        }
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e5m2_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e5m2_blackwellrtx_(&shared, metric, band, arguments, piece, accumulators,
                                                       &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t row_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                           position.norm_scale),
                   column_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.column_norm.f,
                                                              position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_ampere_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             row_norm, column_norm);
            continue;
        }
        nk_cross_tile_store_ampere_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, row_norm, column_norm,
                                    arguments);
    }
}

/** Walks @p piece of a E4M3 tile into @p accumulators and the running norms of @p position ,
 *  clearing both when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e4m3_blackwellrtx_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                             nk_diagonal_band_t band,
                                                             nk_cross_tile_arguments_t const *arguments,
                                                             nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                             nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 65536.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        position->row_norm.f = 0, position->column_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        __syncthreads();
        nk_byte_t *a_stage = shared->stages[read_stage][0], *b_stage = shared->stages[read_stage][1];
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
            nk_dots_e4m3_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
        }
        nk_cross_prefetch_ampere_(shared, arguments, first_row, first_column, slab, end_slab, write_stage);
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_stage_norm_e4m3_ampere_(a_stage, &position->row_norm.f);
            if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e4m3_ampere_(b_stage, &position->column_norm.f);
        }
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e4m3_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e4m3_blackwellrtx_(&shared, metric, band, arguments, piece, accumulators,
                                                       &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t row_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                           position.norm_scale),
                   column_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.column_norm.f,
                                                              position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_ampere_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             row_norm, column_norm);
            continue;
        }
        nk_cross_tile_store_ampere_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, row_norm, column_norm,
                                    arguments);
    }
}

/** Walks @p piece of a E3M2 tile into @p accumulators and the running norms of @p position ,
 *  clearing both when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e3m2_blackwellrtx_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                             nk_diagonal_band_t band,
                                                             nk_cross_tile_arguments_t const *arguments,
                                                             nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                             nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 16777216.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        position->row_norm.f = 0, position->column_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        __syncthreads();
        nk_byte_t *a_stage = shared->stages[read_stage][0], *b_stage = shared->stages[read_stage][1];
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
            nk_dots_e3m2_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
        }
        nk_cross_prefetch_ampere_(shared, arguments, first_row, first_column, slab, end_slab, write_stage);
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_stage_norm_e3m2_ampere_(a_stage, &position->row_norm.f);
            if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e3m2_ampere_(b_stage, &position->column_norm.f);
        }
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e3m2_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e3m2_blackwellrtx_(&shared, metric, band, arguments, piece, accumulators,
                                                       &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t row_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                           position.norm_scale),
                   column_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.column_norm.f,
                                                              position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_ampere_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             row_norm, column_norm);
            continue;
        }
        nk_cross_tile_store_ampere_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, row_norm, column_norm,
                                    arguments);
    }
}

/** Walks @p piece of a E2M3 tile into @p accumulators and the running norms of @p position ,
 *  clearing both when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m3_blackwellrtx_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                             nk_diagonal_band_t band,
                                                             nk_cross_tile_arguments_t const *arguments,
                                                             nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                             nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 0.015625f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        position->row_norm.u = 0, position->column_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        __syncthreads();
        nk_byte_t *a_stage = shared->stages[read_stage][0], *b_stage = shared->stages[read_stage][1];
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
            nk_dots_e2m3_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
        }
        nk_cross_prefetch_ampere_(shared, arguments, first_row, first_column, slab, end_slab, write_stage);
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_stage_norm_e2m3_ampere_(a_stage, &position->row_norm.u);
            if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e2m3_ampere_(b_stage, &position->column_norm.u);
        }
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e2m3_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e2m3_blackwellrtx_(&shared, metric, band, arguments, piece, accumulators,
                                                       &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t row_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, position.row_norm.u, 0,
                                                           position.norm_scale),
                   column_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, position.column_norm.u, 0,
                                                              position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_ampere_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             row_norm, column_norm);
            continue;
        }
        nk_cross_tile_store_ampere_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, row_norm, column_norm,
                                    arguments);
    }
}

/** Walks @p piece of a E2M1 tile into @p accumulators and the running norms of @p position ,
 *  clearing both when the piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m1_blackwellrtx_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                             nk_diagonal_band_t band,
                                                             nk_cross_tile_arguments_t const *arguments,
                                                             nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                             nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 0.25f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        position->row_norm.u = 0, position->column_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        __syncthreads();
        nk_byte_t *a_stage = shared->stages[read_stage][0], *b_stage = shared->stages[read_stage][1];
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
            nk_dots_e2m1_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
        }
        nk_cross_prefetch_ampere_(shared, arguments, first_row, first_column, slab, end_slab, write_stage);
        if (metric != nk_cross_metric_dot_k) {
            nk_cross_stage_norm_e2m1_ampere_(a_stage, &position->row_norm.u);
            if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e2m1_ampere_(b_stage, &position->column_norm.u);
        }
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e2m1_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e2m1_blackwellrtx_(&shared, metric, band, arguments, piece, accumulators,
                                                       &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t row_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, position.row_norm.u, 0,
                                                           position.norm_scale),
                   column_norm = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, position.column_norm.u, 0,
                                                              position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_ampere_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             row_norm, column_norm);
            continue;
        }
        nk_cross_tile_store_ampere_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, row_norm, column_norm,
                                    arguments);
    }
}

/** Stores this thread's A and B row's 8 UE4M3 scales of one slab into stage @p stage as they are,
 *  a 64-deep step's four per word, lowest block in the low byte. */
NUMKONG_DEVICE void nk_cross_scaled_store_nvfp4_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared, unsigned stage,
                                                              unsigned char const codes[2][8]) {
#pragma unroll 2
    for (unsigned side = 0; side != 2; ++side)
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step)
            shared->scales[stage][side][threadIdx.x][step] = codes[side][step * 4] | (codes[side][step * 4 + 1] << 8) |
                                                             (codes[side][step * 4 + 2] << 16) |
                                                             ((nk_u32_t)codes[side][step * 4 + 3] << 24);
}

/** Whether both operands' scale rows start at 8-byte boundaries, so each slab's copies as one. */
NUMKONG_DEVICE int nk_cross_scales_aligned_blackwellrtx_(nk_cross_tile_arguments_t const *arguments) {
    return ((((nk_size_t)arguments->a_scales) | arguments->a_scales_stride | ((nk_size_t)arguments->b_scales) |
             arguments->b_scales_stride) &
            7) == 0;
}

/** Issues the copies of this thread's A and B row's 8 UE4M3 scales of slab @p slab into its stage
 *  of the ring as they are, zeros past the rows and past @p blocks, or nothing from @p end_slab on,
 *  for the stage's group to commit. */
NUMKONG_DEVICE void nk_cross_scaled_copy_nvfp4_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                             nk_cross_tile_arguments_t const *arguments,
                                                             nk_size_t first_row, nk_size_t first_column,
                                                             nk_size_t blocks, nk_size_t slab, nk_size_t end_slab) {
    if (slab >= end_slab) return;
    unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
    nk_size_t const row = first_row + threadIdx.x, column = first_column + threadIdx.x, first = slab * 8;
    nk_u32_t const valid = first < blocks ? (nk_u32_t)(blocks - first < 8 ? blocks - first : 8) : 0;
    int const row_inside = row < arguments->rows_end, column_inside = column < arguments->column_count;
    nk_copy_b64_async_ampere_(
        nk_shared_address_ampere_(shared->scales[stage][0][threadIdx.x]),
        row_inside ? arguments->a_scales + row * arguments->a_scales_stride + first : arguments->a_scales,
        row_inside ? valid : 0);
    nk_copy_b64_async_ampere_(
        nk_shared_address_ampere_(shared->scales[stage][1][threadIdx.x]),
        column_inside ? arguments->b_scales + column * arguments->b_scales_stride + first : arguments->b_scales,
        column_inside ? valid : 0);
}

/** Where the output at row @p tile_row and column @p tile_column of a half tile sits in the idle
 *  code ring, its columns swizzled by row so the fragment writes and row reads avoid conflicts. */
NUMKONG_DEVICE unsigned nk_cross_staged_index_blackwellrtx_(unsigned tile_row, unsigned tile_column) {
    return (tile_row & 63) * nk_cross_tile_ampere_k + (tile_column ^ ((tile_row & 7) << 3));
}

/** Writes this warp's accumulators into @p staged in pairs of adjacent columns. */
NUMKONG_DEVICE void nk_cross_tile_stage_pairs_blackwellrtx_(nk_f32_t *staged, nk_fui32_t accumulators[4][8][4]) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, group = lane >> 2, quad = lane & 3;
    unsigned const warp_column = (warp & 1) * 64;
#pragma unroll 4
    for (unsigned row_tile = 0; row_tile != 4; ++row_tile)
#pragma unroll 2
        for (unsigned row_half = 0; row_half != 2; ++row_half)
#pragma unroll 8
            for (unsigned column_tile = 0; column_tile != 8; ++column_tile) {
                float2 const pair = {accumulators[row_tile][column_tile][row_half * 2].f,
                                     accumulators[row_tile][column_tile][row_half * 2 + 1].f};
                *(float2 *)&staged[nk_cross_staged_index_blackwellrtx_(
                    row_tile * 16 + row_half * 8 + group, warp_column + column_tile * 8 + quad * 2)] = pair;
            }
}

/** Writes the accumulators of the warps over rows 64 · @p half on into @p staged once every warp
 *  is past the ring, and publishes them for the row-wise writes. */
NUMKONG_DEVICE void nk_cross_tile_stage_blackwellrtx_(nk_f32_t *staged, nk_fui32_t accumulators[4][8][4],
                                                      unsigned half) {
    __syncthreads();
    if ((threadIdx.x >> 6) == half) nk_cross_tile_stage_pairs_blackwellrtx_(staged, accumulators);
    __syncthreads();
}

/** The wide dot and squared norms of the staged @p total at row @p tile_row and column
 *  @p tile_column of the tile. */
NUMKONG_DEVICE void nk_cross_scaled_wide_blackwellrtx_(nk_cross_scaled_shared_ampere_t const *shared,
                                                       nk_cross_scaled_factors_simt_t const *factors,
                                                       nk_cross_wide_sum_t const (*norms)[nk_cross_tile_ampere_k],
                                                       nk_cross_metric_t metric, nk_f32_t total, unsigned tile_row,
                                                       unsigned tile_column, nk_cross_wide_sum_t *dot,
                                                       nk_cross_wide_sum_t *a_sumsq, nk_cross_wide_sum_t *b_sumsq) {
    nk_cross_scaled_wide_simt_(total, norms ? 0 : shared->bases[0][tile_row], norms ? 0 : shared->bases[1][tile_column],
                               0, 0, factors, dot, a_sumsq, b_sumsq);
    if (norms && metric != nk_cross_metric_dot_k)
        *a_sumsq = nk_cross_wide_times_cuda_(norms[0][tile_row], factors->a_squares),
        *b_sumsq = nk_cross_wide_times_cuda_(norms[1][tile_column], factors->b_squares);
}

/** Writes the 4 @p results from @p column on into @p output, those inside the band columns from
 *  @p column_begin to @p column_end, as one vector where all 4 are and @p vectors allows. */
NUMKONG_DEVICE void nk_cross_scaled_write_blackwellrtx_(nk_f32_t *output, nk_f32_t const results[4], nk_size_t column,
                                                        nk_size_t column_begin, nk_size_t column_end, int vectors) {
    if (vectors && column >= column_begin && column + 4 <= column_end) {
        *(float4 *)output = make_float4(results[0], results[1], results[2], results[3]);
        return;
    }
#pragma unroll 4
    for (unsigned lane = 0; lane != 4; ++lane)
        if (column + lane >= column_begin && column + lane < column_end) output[lane] = results[lane];
}

/** The 4 outputs of the staged @p lanes of row @p tile_row from @p first_tile_column on: their
 *  metrics into @p results for a whole tile, else their wide partials into a cut piece's
 *  @p partials , as two 16-byte stores. */
NUMKONG_DEVICE void nk_cross_scaled_lanes_blackwellrtx_(nk_cross_scaled_shared_ampere_t const *shared,
                                                        nk_cross_scaled_factors_simt_t const *factors,
                                                        nk_cross_wide_sum_t const (*norms)[nk_cross_tile_ampere_k],
                                                        nk_cross_metric_t metric, nk_f32_t const lanes[4],
                                                        unsigned tile_row, unsigned first_tile_column,
                                                        nk_cross_wide_sum_t *partials, nk_f32_t results[4]) {
    nk_cross_wide_sum_t dots[4];
#pragma unroll 4
    for (unsigned lane = 0; lane != 4; ++lane) {
        if (partials) {
            dots[lane].sum = lanes[lane];
            dots[lane].exponent = norms ? 0 : shared->bases[0][tile_row] + shared->bases[1][first_tile_column + lane];
            continue;
        }
        nk_cross_wide_sum_t a_sumsq, b_sumsq;
        nk_cross_scaled_wide_blackwellrtx_(shared, factors, norms, metric, lanes[lane], tile_row,
                                           first_tile_column + lane, &dots[lane], &a_sumsq, &b_sumsq);
        results[lane] = nk_cross_scaled_metric_cuda_(metric, dots[lane], a_sumsq, b_sumsq);
    }
    if (!partials) return;
    uint4 *words = (uint4 *)partials;
    words[0] = make_uint4(__float_as_uint(dots[0].sum), (nk_u32_t)dots[0].exponent, __float_as_uint(dots[1].sum),
                          (nk_u32_t)dots[1].exponent);
    words[1] = make_uint4(__float_as_uint(dots[2].sum), (nk_u32_t)dots[2].exponent, __float_as_uint(dots[3].sum),
                          (nk_u32_t)dots[3].exponent);
}

/**
 *  @brief Writes the tile's outputs times both tensor scales, each warp one row at a time and each
 *      thread 4 of its columns, from the accumulators staged in the idle code ring.
 *  @param[in] norms The rows' and columns' squared norms of a NVFP4 tile for a normalized
 *      @p metric , or null for a UE8M0 tile, whose @p shared bases and spreads apply instead.
 *  @param[in] slot The slot of a cut piece, whose wide partial dots fill it in rows of the tile, or
 *      null for a whole tile, whose outputs go to C.
 *
 *  A UE8M0 tile's piece then overwrites, on these same threads, the cells that
 *  @c nk_cross_exact_cell_blackwellrtx_ finds with their exact dots over its blocks.
 */
NUMKONG_DEVICE void nk_cross_tile_store_scaled_blackwellrtx_(
    nk_cross_scaled_shared_ampere_t *shared, nk_fui32_t accumulators[4][8][4],
    nk_cross_scaled_factors_simt_t const *factors, nk_cross_wide_sum_t const (*norms)[nk_cross_tile_ampere_k],
    nk_cross_metric_t metric, nk_diagonal_band_t band, nk_size_t first_row, nk_size_t first_column, nk_byte_t *slot,
    nk_cross_tile_arguments_t const *arguments) {
    nk_f32_t *staged = (nk_f32_t *)shared->codes;
    unsigned const first_tile_column = (threadIdx.x & 31) * 4;
    nk_size_t const column = first_column + first_tile_column;
    int const vectors = ((((nk_size_t)arguments->c) | arguments->c_stride) & 15) == 0;
    // Kept rolled: each half restages the ring, and unrolled copies would only grow the kernel.
#pragma unroll 1
    for (unsigned half = 0; half != 2; ++half) {
        nk_cross_tile_stage_blackwellrtx_(staged, accumulators, half);
        nk_size_t const rows_left = arguments->rows_end - first_row;
        unsigned const rows_end = rows_left < half * 64 + 64 ? (unsigned)rows_left : half * 64 + 64;
        // Kept rolled: the row count varies by tile, so unrolled copies only grow the kernel.
#pragma unroll 1
        for (unsigned tile_row = half * 64 + (threadIdx.x >> 5); tile_row < rows_end; tile_row += 4) {
            nk_size_t const row = first_row + tile_row;
            float4 const totals = *(
                float4 const *)&staged[nk_cross_staged_index_blackwellrtx_(tile_row, first_tile_column)];
            nk_f32_t const lanes[4] = {totals.x, totals.y, totals.z, totals.w};
            nk_cross_wide_sum_t *partials = slot ? (nk_cross_wide_sum_t *)slot + tile_row * nk_cross_tile_ampere_k +
                                                       first_tile_column
                                                 : NUMKONG_NULL;
            nk_f32_t results[4];
            nk_cross_scaled_lanes_blackwellrtx_(shared, factors, norms, metric, lanes, tile_row, first_tile_column,
                                                partials, results);
            if (slot) continue;
            nk_size_t column_begin, column_end;
            nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
            nk_f32_t *output = (nk_f32_t *)nk_advance_bytes_(arguments->c, row * arguments->c_stride);
            nk_cross_scaled_write_blackwellrtx_(output + column, results, column, column_begin, column_end, vectors);
        }
    }
}

/** Writes the exact @p dot of output @p row , @p column , and the squared norms a metric takes, as
 *  @c nk_cross_store_exact_cuda_ does, or into a cut piece's @p slot at the cell's place in the
 *  tile from @p first_row and @p first_column . */
NUMKONG_DEVICE void nk_cross_store_exact_blackwellrtx_(nk_cross_metric_t metric,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_scaled_factors_simt_t const *factors, nk_byte_t *slot,
                                                       nk_size_t first_row, nk_size_t first_column, nk_size_t row,
                                                       nk_size_t column, nk_cross_wide_sum_t dot,
                                                       nk_cross_wide_sum_t a_sumsq, nk_cross_wide_sum_t b_sumsq) {
    if (!slot) {
        nk_cross_store_exact_cuda_(metric, arguments, factors, row, column, dot, a_sumsq, b_sumsq);
        return;
    }
    nk_cross_scaled_apply_factors_cuda_(factors, &dot, &a_sumsq, &b_sumsq);
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)slot;
    partials[(row - first_row) * nk_cross_tile_ampere_k + column - first_column] = dot;
}

/** Advances @p cell over the 128 outputs this thread writes of a UE8M0 tile, as the scaled store
 *  lays them out, to the next whose bases spread past what the products hold, at @p row and
 *  @p column of C. @return Whether one remains. */
NUMKONG_DEVICE int nk_cross_exact_cell_blackwellrtx_(nk_cross_scaled_shared_ampere_t const *shared,
                                                     nk_cross_tile_arguments_t const *arguments,
                                                     nk_diagonal_band_t band, nk_size_t first_row,
                                                     nk_size_t first_column, unsigned *cell, nk_size_t *row,
                                                     nk_size_t *column) {
    for (; *cell != nk_cross_tile_ampere_k; ++*cell) {
        unsigned const tile_row = (*cell >> 2) * 4 + (threadIdx.x >> 5);
        unsigned const tile_column = (threadIdx.x & 31) * 4 + (*cell & 3);
        if (!nk_cross_scaled_exceeds_simt_(shared->spreads[0][tile_row], shared->spreads[1][tile_column], 0)) continue;
        nk_size_t column_begin, column_end;
        *row = first_row + tile_row, *column = first_column + tile_column;
        nk_diagonal_band_row_range_simt_(band, (nk_i64_t)*row, arguments->column_count, &column_begin, &column_end);
        if (*row < arguments->rows_end && *column >= column_begin && *column < column_end) return 1;
    }
    return 0;
}

/** Walks @p piece of a NVFP4 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and summing the tile's norms into @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_nvfp4_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                              nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                              nk_cross_tile_arguments_t const *arguments,
                                                              nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                              nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 16;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    int const aligned = nk_cross_scales_aligned_blackwellrtx_(arguments);
    if (piece.opens) {
        // The slab loop's barriers publish the norms before the epilogue reads them.
        if (metric != nk_cross_metric_dot_k)
            nk_cross_scaled_norms_nvfp4_ampere_(arguments, first_row, first_column, shared->norms);
        nk_cross_accumulators_clear_ampere_(accumulators);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    unsigned char codes[2][8];
    if (aligned)
#pragma unroll nk_cross_scaled_stages_ampere_k - 1
        for (unsigned ahead = 0; ahead != nk_cross_scaled_stages_ampere_k - 1; ++ahead)
            nk_cross_scaled_copy_nvfp4_blackwellrtx_(shared, arguments, first_row, first_column, blocks,
                                                     first_slab + ahead, end_slab);
    nk_cross_scaled_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    if (!aligned) {
        nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first_slab * 8, 8, codes);
        nk_cross_scaled_store_nvfp4_blackwellrtx_(shared, first_slab % nk_cross_scaled_stages_ampere_k, codes);
    }
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
        unsigned const next = stage + 1 == nk_cross_scaled_stages_ampere_k ? 0 : stage + 1;
        nk_wait_async_ampere_(nk_cross_scaled_stages_ampere_k - 2);
        __syncthreads();
        // The next slab's codes and scales load while this one multiplies.
        nk_size_t const ahead = slab + nk_cross_scaled_stages_ampere_k - 1;
        if (aligned)
            nk_cross_scaled_copy_nvfp4_blackwellrtx_(shared, arguments, first_row, first_column, blocks, ahead,
                                                     end_slab);
        nk_cross_scaled_stage_ampere_(shared, arguments, first_row, first_column, ahead, end_slab);
        if (!aligned)
            nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, (slab + 1) * 8, 8, codes);
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(shared->codes[stage][0], shared->codes[stage][1], sub_slab, a_fragments,
                                            b_fragments);
            nk_dots_nvfp4_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments, shared, stage, sub_slab);
        }
        if (!aligned) nk_cross_scaled_store_nvfp4_blackwellrtx_(shared, next, codes);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_nvfp4_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_cross_dynamic_shared_ampere_[];
    nk_cross_scaled_shared_ampere_t *shared = (nk_cross_scaled_shared_ampere_t *)nk_cross_dynamic_shared_ampere_;
    nk_fui32_t accumulators[4][8][4];
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's reads of its ring and norms retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_nvfp4_blackwellrtx_(shared, metric, band, arguments, piece, accumulators,
                                                        &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_cross_tile_store_scaled_blackwellrtx_(shared, accumulators, &factors, shared->norms, metric, band, first_row,
                                                 first_column, slot, arguments);
    }
}

/** Stores this thread's A and B row's 2 UE8M0 scales of one slab, rebased, a 32-deep step's byte
 *  per word, into stage @p stage. */
NUMKONG_DEVICE void nk_cross_scaled_store_ue8m0_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared, unsigned stage,
                                                              nk_byte_t const codes[2][8]) {
#pragma unroll 2
    for (unsigned side = 0; side != 2; ++side)
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step)
            shared->scales[stage][side][threadIdx.x][step] = nk_ue8m0_rebased_simt_(codes[side][step],
                                                                                    shared->bases[side][threadIdx.x]);
}

/** Stores this thread's A and B row's 4 UE8M0 scales of one slab, rebased, a 64-deep step's two per
 *  word, lower block in the low byte, into stage @p stage. */
NUMKONG_DEVICE void nk_cross_scaled_store_mxfp4_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared, unsigned stage,
                                                              unsigned char const codes[2][8]) {
#pragma unroll 2
    for (unsigned side = 0; side != 2; ++side) {
        nk_i32_t const base = shared->bases[side][threadIdx.x];
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step)
            shared->scales[stage][side][threadIdx.x][step] = nk_ue8m0_rebased_simt_(codes[side][step * 2], base) |
                                                             (nk_ue8m0_rebased_simt_(codes[side][step * 2 + 1], base)
                                                              << 8);
    }
}

/** Walks @p piece of a MXFP4 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp4_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                              nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                              nk_cross_tile_arguments_t const *arguments,
                                                              nk_cross_piece_t piece, nk_fui32_t accumulators[4][8][4],
                                                              nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column, &piece,
                                             4);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    unsigned char codes[2][8];
    nk_cross_scaled_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first_slab * 4, 4, codes);
    nk_cross_scaled_store_mxfp4_blackwellrtx_(shared, first_slab % nk_cross_scaled_stages_ampere_k, codes);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
        unsigned const next = stage + 1 == nk_cross_scaled_stages_ampere_k ? 0 : stage + 1;
        nk_wait_async_ampere_(nk_cross_scaled_stages_ampere_k - 2);
        __syncthreads();
        // The next slab's codes and scales load while this one multiplies.
        nk_cross_scaled_stage_ampere_(shared, arguments, first_row, first_column,
                                      slab + nk_cross_scaled_stages_ampere_k - 1, end_slab);
        nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, (slab + 1) * 4, 4, codes);
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(shared->codes[stage][0], shared->codes[stage][1], sub_slab, a_fragments,
                                            b_fragments);
            nk_dots_mxfp4_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments, shared, stage, sub_slab);
        }
        nk_cross_scaled_store_mxfp4_blackwellrtx_(shared, next, codes);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp4_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_cross_dynamic_shared_ampere_[];
    nk_cross_scaled_shared_ampere_t *shared = (nk_cross_scaled_shared_ampere_t *)nk_cross_dynamic_shared_ampere_;
    nk_fui32_t accumulators[4][8][4];
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring and of the bases must retire before refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp4_blackwellrtx_(shared, metric, band, arguments, piece, accumulators,
                                                        &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
        nk_cross_tile_store_scaled_blackwellrtx_(shared, accumulators, &factors, NUMKONG_NULL, metric, band, first_row,
                                                 first_column, slot, arguments);
        nk_size_t row, column;
        for (unsigned cell = 0;
             nk_cross_exact_cell_blackwellrtx_(shared, arguments, band, first_row, first_column, &cell, &row, &column);
             ++cell) {
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp4_cuda_(
                arguments->a + row * arguments->a_stride + first_block * 16,
                arguments->a_scales + row * arguments->a_scales_stride + first_block,
                arguments->b + column * arguments->b_stride + first_block * 16,
                arguments->b_scales + column * arguments->b_scales_stride + first_block, (end_block - first_block) * 32,
                &a_sumsq, &b_sumsq);
            nk_cross_store_exact_blackwellrtx_(metric, arguments, &factors, slot, first_row, first_column, row, column,
                                               dot, a_sumsq, b_sumsq);
        }
    }
}

/** Walks @p piece of a MXFP8E4M3 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e4m3_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                                  nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                                  nk_cross_tile_arguments_t const *arguments,
                                                                  nk_cross_piece_t piece,
                                                                  nk_fui32_t accumulators[4][8][4],
                                                                  nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column, &piece,
                                             2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    unsigned char codes[2][8];
    nk_cross_scaled_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first_slab * 2, 2, codes);
    nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, first_slab % nk_cross_scaled_stages_ampere_k, codes);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
        unsigned const next = stage + 1 == nk_cross_scaled_stages_ampere_k ? 0 : stage + 1;
        nk_wait_async_ampere_(nk_cross_scaled_stages_ampere_k - 2);
        __syncthreads();
        // The next slab's codes and scales load while this one multiplies.
        nk_cross_scaled_stage_ampere_(shared, arguments, first_row, first_column,
                                      slab + nk_cross_scaled_stages_ampere_k - 1, end_slab);
        nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, (slab + 1) * 2, 2, codes);
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(shared->codes[stage][0], shared->codes[stage][1], sub_slab, a_fragments,
                                            b_fragments);
            nk_dots_mxfp8e4m3_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments, shared, stage, sub_slab);
        }
        nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, next, codes);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp8e4m3_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_cross_dynamic_shared_ampere_[];
    nk_cross_scaled_shared_ampere_t *shared = (nk_cross_scaled_shared_ampere_t *)nk_cross_dynamic_shared_ampere_;
    nk_fui32_t accumulators[4][8][4];
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring and of the bases must retire before refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp8e4m3_blackwellrtx_(shared, metric, band, arguments, piece, accumulators,
                                                            &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        nk_cross_tile_store_scaled_blackwellrtx_(shared, accumulators, &factors, NUMKONG_NULL, metric, band, first_row,
                                                 first_column, slot, arguments);
        nk_size_t row, column;
        for (unsigned cell = 0;
             nk_cross_exact_cell_blackwellrtx_(shared, arguments, band, first_row, first_column, &cell, &row, &column);
             ++cell) {
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp8e4m3_cuda_(
                arguments->a + row * arguments->a_stride + first_block * 32,
                arguments->a_scales + row * arguments->a_scales_stride + first_block,
                arguments->b + column * arguments->b_stride + first_block * 32,
                arguments->b_scales + column * arguments->b_scales_stride + first_block, (end_block - first_block) * 32,
                &a_sumsq, &b_sumsq);
            nk_cross_store_exact_blackwellrtx_(metric, arguments, &factors, slot, first_row, first_column, row, column,
                                               dot, a_sumsq, b_sumsq);
        }
    }
}

/** Walks @p piece of a MXFP8E5M2 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e5m2_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                                  nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                                  nk_cross_tile_arguments_t const *arguments,
                                                                  nk_cross_piece_t piece,
                                                                  nk_fui32_t accumulators[4][8][4],
                                                                  nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column, &piece,
                                             2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    unsigned char codes[2][8];
    nk_cross_scaled_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first_slab * 2, 2, codes);
    nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, first_slab % nk_cross_scaled_stages_ampere_k, codes);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
        unsigned const next = stage + 1 == nk_cross_scaled_stages_ampere_k ? 0 : stage + 1;
        nk_wait_async_ampere_(nk_cross_scaled_stages_ampere_k - 2);
        __syncthreads();
        // The next slab's codes and scales load while this one multiplies.
        nk_cross_scaled_stage_ampere_(shared, arguments, first_row, first_column,
                                      slab + nk_cross_scaled_stages_ampere_k - 1, end_slab);
        nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, (slab + 1) * 2, 2, codes);
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(shared->codes[stage][0], shared->codes[stage][1], sub_slab, a_fragments,
                                            b_fragments);
            nk_dots_mxfp8e5m2_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments, shared, stage, sub_slab);
        }
        nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, next, codes);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp8e5m2_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_cross_dynamic_shared_ampere_[];
    nk_cross_scaled_shared_ampere_t *shared = (nk_cross_scaled_shared_ampere_t *)nk_cross_dynamic_shared_ampere_;
    nk_fui32_t accumulators[4][8][4];
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring and of the bases must retire before refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp8e5m2_blackwellrtx_(shared, metric, band, arguments, piece, accumulators,
                                                            &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        nk_cross_tile_store_scaled_blackwellrtx_(shared, accumulators, &factors, NUMKONG_NULL, metric, band, first_row,
                                                 first_column, slot, arguments);
        nk_size_t row, column;
        for (unsigned cell = 0;
             nk_cross_exact_cell_blackwellrtx_(shared, arguments, band, first_row, first_column, &cell, &row, &column);
             ++cell) {
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp8e5m2_cuda_(
                arguments->a + row * arguments->a_stride + first_block * 32,
                arguments->a_scales + row * arguments->a_scales_stride + first_block,
                arguments->b + column * arguments->b_stride + first_block * 32,
                arguments->b_scales + column * arguments->b_scales_stride + first_block, (end_block - first_block) * 32,
                &a_sumsq, &b_sumsq);
            nk_cross_store_exact_blackwellrtx_(metric, arguments, &factors, slot, first_row, first_column, row, column,
                                               dot, a_sumsq, b_sumsq);
        }
    }
}

/** Walks @p piece of a MXFP6E2M3 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e2m3_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                                  nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                                  nk_cross_tile_arguments_t const *arguments,
                                                                  nk_cross_piece_t piece,
                                                                  nk_fui32_t accumulators[4][8][4],
                                                                  nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column, &piece,
                                             2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    unsigned char codes[2][8];
    nk_cross_scaled_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first_slab * 2, 2, codes);
    nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, first_slab % nk_cross_scaled_stages_ampere_k, codes);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
        unsigned const next = stage + 1 == nk_cross_scaled_stages_ampere_k ? 0 : stage + 1;
        nk_wait_async_ampere_(nk_cross_scaled_stages_ampere_k - 2);
        __syncthreads();
        // The next slab's codes and scales load while this one multiplies.
        nk_cross_scaled_stage_ampere_(shared, arguments, first_row, first_column,
                                      slab + nk_cross_scaled_stages_ampere_k - 1, end_slab);
        nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, (slab + 1) * 2, 2, codes);
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(shared->codes[stage][0], shared->codes[stage][1], sub_slab, a_fragments,
                                            b_fragments);
            nk_dots_mxfp6e2m3_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments, shared, stage, sub_slab);
        }
        nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, next, codes);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp6e2m3_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_cross_dynamic_shared_ampere_[];
    nk_cross_scaled_shared_ampere_t *shared = (nk_cross_scaled_shared_ampere_t *)nk_cross_dynamic_shared_ampere_;
    nk_fui32_t accumulators[4][8][4];
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring and of the bases must retire before refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp6e2m3_blackwellrtx_(shared, metric, band, arguments, piece, accumulators,
                                                            &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        nk_cross_tile_store_scaled_blackwellrtx_(shared, accumulators, &factors, NUMKONG_NULL, metric, band, first_row,
                                                 first_column, slot, arguments);
        nk_size_t row, column;
        for (unsigned cell = 0;
             nk_cross_exact_cell_blackwellrtx_(shared, arguments, band, first_row, first_column, &cell, &row, &column);
             ++cell) {
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp6e2m3_cuda_(
                arguments->a + row * arguments->a_stride + first_block * 32,
                arguments->a_scales + row * arguments->a_scales_stride + first_block,
                arguments->b + column * arguments->b_stride + first_block * 32,
                arguments->b_scales + column * arguments->b_scales_stride + first_block, (end_block - first_block) * 32,
                &a_sumsq, &b_sumsq);
            nk_cross_store_exact_blackwellrtx_(metric, arguments, &factors, slot, first_row, first_column, row, column,
                                               dot, a_sumsq, b_sumsq);
        }
    }
}

/** Walks @p piece of a MXFP6E3M2 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e3m2_blackwellrtx_(nk_cross_scaled_shared_ampere_t *shared,
                                                                  nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                                  nk_cross_tile_arguments_t const *arguments,
                                                                  nk_cross_piece_t piece,
                                                                  nk_fui32_t accumulators[4][8][4],
                                                                  nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column, &piece,
                                             2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    unsigned char codes[2][8];
    nk_cross_scaled_prologue_ampere_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first_slab * 2, 2, codes);
    nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, first_slab % nk_cross_scaled_stages_ampere_k, codes);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        unsigned const stage = slab % nk_cross_scaled_stages_ampere_k;
        unsigned const next = stage + 1 == nk_cross_scaled_stages_ampere_k ? 0 : stage + 1;
        nk_wait_async_ampere_(nk_cross_scaled_stages_ampere_k - 2);
        __syncthreads();
        // The next slab's codes and scales load while this one multiplies.
        nk_cross_scaled_stage_ampere_(shared, arguments, first_row, first_column,
                                      slab + nk_cross_scaled_stages_ampere_k - 1, end_slab);
        nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, (slab + 1) * 2, 2, codes);
#pragma unroll 2
        for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
            nk_u32_t a_fragments[4][4], b_fragments[8][2];
            nk_cross_load_fragments_ampere_(shared->codes[stage][0], shared->codes[stage][1], sub_slab, a_fragments,
                                            b_fragments);
            nk_dots_mxfp6e3m2_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments, shared, stage, sub_slab);
        }
        nk_cross_scaled_store_ue8m0_blackwellrtx_(shared, next, codes);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp6e3m2_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_cross_dynamic_shared_ampere_[];
    nk_cross_scaled_shared_ampere_t *shared = (nk_cross_scaled_shared_ampere_t *)nk_cross_dynamic_shared_ampere_;
    nk_fui32_t accumulators[4][8][4];
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring and of the bases must retire before refills.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp6e3m2_blackwellrtx_(shared, metric, band, arguments, piece, accumulators,
                                                            &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
        nk_cross_tile_store_scaled_blackwellrtx_(shared, accumulators, &factors, NUMKONG_NULL, metric, band, first_row,
                                                 first_column, slot, arguments);
        nk_size_t row, column;
        for (unsigned cell = 0;
             nk_cross_exact_cell_blackwellrtx_(shared, arguments, band, first_row, first_column, &cell, &row, &column);
             ++cell) {
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp6e3m2_cuda_(
                arguments->a + row * arguments->a_stride + first_block * 32,
                arguments->a_scales + row * arguments->a_scales_stride + first_block,
                arguments->b + column * arguments->b_stride + first_block * 32,
                arguments->b_scales + column * arguments->b_scales_stride + first_block, (end_block - first_block) * 32,
                &a_sumsq, &b_sumsq);
            nk_cross_store_exact_blackwellrtx_(metric, arguments, &factors, slot, first_row, first_column, row, column,
                                               dot, a_sumsq, b_sumsq);
        }
    }
}

#pragma endregion Tiles

#if NUMKONG_TARGET_BLACKWELLRTX
#if NUMKONG_FAMILY_DOTS

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_cuda_(e5m2, blackwellrtx, e5m2, e5m2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e5m2, blackwellrtx, e5m2_blackwellrtx, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_cuda_(e4m3, blackwellrtx, e4m3, e4m3, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e4m3, blackwellrtx, e4m3_blackwellrtx, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_cuda_(e3m2, blackwellrtx, e3m2, e3m2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e3m2, blackwellrtx, e3m2_blackwellrtx, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_cuda_(e2m3, blackwellrtx, e2m3, e2m3, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e2m3, blackwellrtx, e2m3_blackwellrtx, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_cuda_(e2m1, blackwellrtx, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e2m1, blackwellrtx, e2m1_blackwellrtx, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion E2M1

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_size_simt_(nvfp4, blackwellrtx, e2m1x2, cross_wide_sum, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2)
nk_define_cross_packed_shape_cuda_(nvfp4, blackwellrtx)
nk_define_cross_pack_rows_cuda_(nvfp4, blackwellrtx, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_nvfp4_cuda_, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, nvfp4, blackwellrtx, nvfp4_blackwellrtx, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion NVFP4

#pragma region MXFP4

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_size_simt_(mxfp4, blackwellrtx, e2m1x2, cross_wide_sum, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2)
nk_define_cross_packed_shape_cuda_(mxfp4, blackwellrtx)
nk_define_cross_pack_rows_cuda_(mxfp4, blackwellrtx, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp4_cuda_, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp4, blackwellrtx, mxfp4_blackwellrtx, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion MXFP4

#pragma region MXFP6E2M3

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_size_simt_(mxfp6e2m3, blackwellrtx, e2m3, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp6e2m3, blackwellrtx)
nk_define_cross_pack_rows_cuda_(mxfp6e2m3, blackwellrtx, e2m3, e2m3, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp6e2m3_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp6e2m3, blackwellrtx, mxfp6e2m3_blackwellrtx, e2m3, e2m3, f32,
                      /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP6E2M3

#pragma region MXFP6E3M2

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_size_simt_(mxfp6e3m2, blackwellrtx, e3m2, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp6e3m2, blackwellrtx)
nk_define_cross_pack_rows_cuda_(mxfp6e3m2, blackwellrtx, e3m2, e3m2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp6e3m2_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp6e3m2, blackwellrtx, mxfp6e3m2_blackwellrtx, e3m2, e3m2, f32,
                      /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP6E3M2

#pragma region MXFP8E4M3

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_size_simt_(mxfp8e4m3, blackwellrtx, e4m3, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp8e4m3, blackwellrtx)
nk_define_cross_pack_rows_cuda_(mxfp8e4m3, blackwellrtx, e4m3, e4m3, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp8e4m3_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp8e4m3, blackwellrtx, mxfp8e4m3_blackwellrtx, e4m3, e4m3, f32,
                      /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP8E4M3

#pragma region MXFP8E5M2

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_size_simt_(mxfp8e5m2, blackwellrtx, e5m2, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp8e5m2, blackwellrtx)
nk_define_cross_pack_rows_cuda_(mxfp8e5m2, blackwellrtx, e5m2, e5m2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp8e5m2_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp8e5m2, blackwellrtx, mxfp8e5m2_blackwellrtx, e5m2, e5m2, f32,
                      /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP8E5M2
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_BLACKWELLRTX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_BLACKWELLRTX_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_DOTS_BLACKWELLRTX_CUH
