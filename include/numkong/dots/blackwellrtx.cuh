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
 *  2⁰, at four times the 16-bit rate, straight from packed nibble pairs. Only the 12.x family
 *  carries these instructions, so every other device pass traps.
 */
#ifndef NUMKONG_DOTS_BLACKWELLRTX_CUH
#define NUMKONG_DOTS_BLACKWELLRTX_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELLRTX_

#include "numkong/dots/ampere.cuh"

#if defined(__cplusplus)
extern "C" {
#endif

/*  Each dtype launches the Ampere shape under its own stem, so the generators paste it. */
enum {
    nk_cross_threads_e5m2_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e5m2_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_threads_e4m3_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e4m3_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_threads_e3m2_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e3m2_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_threads_e2m3_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e2m3_blackwellrtx_k = nk_cross_tile_ampere_k,
    nk_cross_threads_e2m1_blackwellrtx_k = nk_cross_threads_ampere_k,
    nk_cross_tile_e2m1_blackwellrtx_k = nk_cross_tile_ampere_k,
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

#pragma endregion Multiplies

#pragma region Tiles

NUMKONG_DEVICE void nk_cross_tile_e5m2_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_ampere_(band, arguments, tile, &first_row, &first_column)) continue;
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_f32_t row_real_norm = 0, column_real_norm = 0;
        nk_cross_prologue_ampere_(&shared, arguments, first_row, first_column);
        unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
        for (nk_size_t slab = 0; slab < arguments->depth_slabs; ++slab) {
            nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
            __syncthreads();
            unsigned char *a_stage = shared.stages[read_stage][0], *b_stage = shared.stages[read_stage][1];
#pragma unroll 2
            for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
                nk_u32_t a_fragments[4][4], b_fragments[8][2];
                nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
                nk_dots_e5m2_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
            }
            nk_cross_prefetch_ampere_(&shared, arguments, first_row, first_column, slab, write_stage);
            if (metric != nk_cross_metric_dot_k) {
                nk_cross_stage_norm_e5m2_ampere_(a_stage, &row_real_norm);
                if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e5m2_ampere_(b_stage, &column_real_norm);
            }
            read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
            write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
        }
        nk_cross_tile_store_ampere_(
            &shared, accumulators, nk_cross_epilogue_f32_k, 1.0f, nk_cross_norm_f32_k, metric, band, first_row,
            first_column, nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, row_real_norm, 1.0f),
            nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, column_real_norm, 1.0f), arguments);
    }
}

NUMKONG_DEVICE void nk_cross_tile_e4m3_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_ampere_(band, arguments, tile, &first_row, &first_column)) continue;
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_f32_t row_real_norm = 0, column_real_norm = 0;
        nk_cross_prologue_ampere_(&shared, arguments, first_row, first_column);
        unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
        for (nk_size_t slab = 0; slab < arguments->depth_slabs; ++slab) {
            nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
            __syncthreads();
            unsigned char *a_stage = shared.stages[read_stage][0], *b_stage = shared.stages[read_stage][1];
#pragma unroll 2
            for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
                nk_u32_t a_fragments[4][4], b_fragments[8][2];
                nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
                nk_dots_e4m3_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
            }
            nk_cross_prefetch_ampere_(&shared, arguments, first_row, first_column, slab, write_stage);
            if (metric != nk_cross_metric_dot_k) {
                nk_cross_stage_norm_e4m3_ampere_(a_stage, &row_real_norm);
                if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e4m3_ampere_(b_stage, &column_real_norm);
            }
            read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
            write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
        }
        nk_cross_tile_store_ampere_(
            &shared, accumulators, nk_cross_epilogue_f32_k, 1.0f, nk_cross_norm_f32_k, metric, band, first_row,
            first_column, nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, row_real_norm, 65536.0f),
            nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, column_real_norm, 65536.0f), arguments);
    }
}

NUMKONG_DEVICE void nk_cross_tile_e3m2_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_ampere_(band, arguments, tile, &first_row, &first_column)) continue;
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_f32_t row_real_norm = 0, column_real_norm = 0;
        nk_cross_prologue_ampere_(&shared, arguments, first_row, first_column);
        unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
        for (nk_size_t slab = 0; slab < arguments->depth_slabs; ++slab) {
            nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
            __syncthreads();
            unsigned char *a_stage = shared.stages[read_stage][0], *b_stage = shared.stages[read_stage][1];
#pragma unroll 2
            for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
                nk_u32_t a_fragments[4][4], b_fragments[8][2];
                nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
                nk_dots_e3m2_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
            }
            nk_cross_prefetch_ampere_(&shared, arguments, first_row, first_column, slab, write_stage);
            if (metric != nk_cross_metric_dot_k) {
                nk_cross_stage_norm_e3m2_ampere_(a_stage, &row_real_norm);
                if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e3m2_ampere_(b_stage, &column_real_norm);
            }
            read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
            write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
        }
        nk_cross_tile_store_ampere_(
            &shared, accumulators, nk_cross_epilogue_f32_k, 1.0f, nk_cross_norm_f32_k, metric, band, first_row,
            first_column, nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, row_real_norm, 16777216.0f),
            nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, column_real_norm, 16777216.0f), arguments);
    }
}

NUMKONG_DEVICE void nk_cross_tile_e2m3_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_ampere_(band, arguments, tile, &first_row, &first_column)) continue;
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_u32_t row_integer_norm = 0, column_integer_norm = 0;
        nk_cross_prologue_ampere_(&shared, arguments, first_row, first_column);
        unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
        for (nk_size_t slab = 0; slab < arguments->depth_slabs; ++slab) {
            nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
            __syncthreads();
            unsigned char *a_stage = shared.stages[read_stage][0], *b_stage = shared.stages[read_stage][1];
#pragma unroll 2
            for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
                nk_u32_t a_fragments[4][4], b_fragments[8][2];
                nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
                nk_dots_e2m3_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
            }
            nk_cross_prefetch_ampere_(&shared, arguments, first_row, first_column, slab, write_stage);
            if (metric != nk_cross_metric_dot_k) {
                nk_cross_stage_norm_e2m3_ampere_(a_stage, &row_integer_norm);
                if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e2m3_ampere_(b_stage, &column_integer_norm);
            }
            read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
            write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
        }
        nk_cross_tile_store_ampere_(
            &shared, accumulators, nk_cross_epilogue_f32_k, 1.0f, nk_cross_norm_f32_k, metric, band, first_row,
            first_column, nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, row_integer_norm, 0, 0.015625f),
            nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, column_integer_norm, 0, 0.015625f), arguments);
    }
}

NUMKONG_DEVICE void nk_cross_tile_e2m1_blackwellrtx_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments) {
    __shared__ __align__(128) nk_cross_shared_ampere_t shared;
    nk_fui32_t accumulators[4][8][4];

    for (nk_size_t tile = blockIdx.x; tile < arguments->tiles; tile += gridDim.x) {
        // The previous tile's last ring reads must retire before this tile's prologue refills it.
        __syncthreads();
        nk_size_t first_row, first_column;
        if (!nk_cross_tile_origin_ampere_(band, arguments, tile, &first_row, &first_column)) continue;
        nk_cross_accumulators_clear_ampere_(accumulators);
        nk_u32_t row_integer_norm = 0, column_integer_norm = 0;
        nk_cross_prologue_ampere_(&shared, arguments, first_row, first_column);
        unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
        for (nk_size_t slab = 0; slab < arguments->depth_slabs; ++slab) {
            nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
            __syncthreads();
            unsigned char *a_stage = shared.stages[read_stage][0], *b_stage = shared.stages[read_stage][1];
#pragma unroll 2
            for (unsigned sub_slab = 0; sub_slab != 2; ++sub_slab) {
                nk_u32_t a_fragments[4][4], b_fragments[8][2];
                nk_cross_load_fragments_ampere_(a_stage, b_stage, sub_slab, a_fragments, b_fragments);
                nk_dots_e2m1_multiply_blackwellrtx_(accumulators, a_fragments, b_fragments);
            }
            nk_cross_prefetch_ampere_(&shared, arguments, first_row, first_column, slab, write_stage);
            if (metric != nk_cross_metric_dot_k) {
                nk_cross_stage_norm_e2m1_ampere_(a_stage, &row_integer_norm);
                if (nk_cross_symmetric_simt_(band)) nk_cross_stage_norm_e2m1_ampere_(b_stage, &column_integer_norm);
            }
            read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
            write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
        }
        nk_cross_tile_store_ampere_(
            &shared, accumulators, nk_cross_epilogue_f32_k, 1.0f, nk_cross_norm_f32_k, metric, band, first_row,
            first_column, nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, row_integer_norm, 0, 0.25f),
            nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, column_integer_norm, 0, 0.25f), arguments);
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
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_BLACKWELLRTX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_BLACKWELLRTX_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_DOTS_BLACKWELLRTX_CUH
