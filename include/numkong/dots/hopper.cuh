/**
 *  @file include/numkong/dots/hopper.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief SIMD-accelerated Batched Dot Products for NVIDIA Hopper, compute capability 9.0.
 *
 *  @sa c/numkong/dots.h
 *  @sa include/numkong/dots/ampere.cuh
 *
 *  Warpgroup <tt>wgmma.mma_async</tt> over shared-memory descriptors, which only the "90a" code carries,
 *  so no other generation compiles these kernels. Two warpgroups own a @b [128,128] output tile, 64
 *  rows each, over the Ampere tile's three-stage <tt>cp.async</tt> ring of 64-byte depth slabs, whose
 *  XOR-swizzled rows are exactly the 64-byte-swizzle K-major layout the tensor cores read, so both
 *  operands stay in shared memory and each slab is two @c m64n128 steps per warpgroup. Once a slab
 *  lands, E2M3, E2M1, I4 and U4 widen in place into 8-bit integers, each thread rewriting one
 *  staged row. Float8 and E3M2 widen into F16, half a row at a time, as Hopper's FP8 MMA keeps only
 *  13 fraction bits of each 32-deep block. The pack pads rows to 16 bytes like the Ampere one, but
 *  keeps every code as it is, E2M3 too, since the widening happens in shared memory.
 */
#ifndef NUMKONG_DOTS_HOPPER_CUH
#define NUMKONG_DOTS_HOPPER_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_HOPPER_

#include "numkong/dots/ampere.cuh" // `nk_cross_shared_ampere_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Configuration

enum {
    nk_cross_tile_hopper_k = 128,
    nk_cross_threads_hopper_k = 256,
    nk_cross_blocks_hopper_k = 1,
    nk_cross_warpgroup_rows_hopper_k = 64,
};

/*  Each dtype launches the one shape under its own stem, so the generators paste it. */
enum {
    nk_cross_threads_bf16_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_bf16_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_bf16_hopper_k = 0,
    nk_cross_slab_bytes_bf16_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_f16_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_f16_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_f16_hopper_k = 0,
    nk_cross_slab_bytes_f16_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e5m2_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_e5m2_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_e5m2_hopper_k = 0,
    nk_cross_slab_bytes_e5m2_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e4m3_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_e4m3_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_e4m3_hopper_k = 0,
    nk_cross_slab_bytes_e4m3_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e3m2_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_e3m2_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_e3m2_hopper_k = 0,
    nk_cross_slab_bytes_e3m2_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e2m3_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_e2m3_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_e2m3_hopper_k = 0,
    nk_cross_slab_bytes_e2m3_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_e2m1_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_e2m1_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_e2m1_hopper_k = 0,
    nk_cross_slab_bytes_e2m1_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_i8_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_i8_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_i8_hopper_k = 0,
    nk_cross_slab_bytes_i8_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_i4_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_i4_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_i4_hopper_k = 0,
    nk_cross_slab_bytes_i4_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_u8_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_u8_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_u8_hopper_k = 0,
    nk_cross_slab_bytes_u8_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_u4_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_u4_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_u4_hopper_k = 0,
    nk_cross_slab_bytes_u4_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_nvfp4_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_nvfp4_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_nvfp4_hopper_k = 0,
    nk_cross_slab_bytes_nvfp4_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp4_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_mxfp4_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_mxfp4_hopper_k = 0,
    nk_cross_slab_bytes_mxfp4_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp8e4m3_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_mxfp8e4m3_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_mxfp8e4m3_hopper_k = 0,
    nk_cross_slab_bytes_mxfp8e4m3_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp6e2m3_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_mxfp6e2m3_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_mxfp6e2m3_hopper_k = 0,
    nk_cross_slab_bytes_mxfp6e2m3_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp6e3m2_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_mxfp6e3m2_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_mxfp6e3m2_hopper_k = 0,
    nk_cross_slab_bytes_mxfp6e3m2_hopper_k = nk_cross_slab_bytes_ampere_k,
    nk_cross_threads_mxfp8e5m2_hopper_k = nk_cross_threads_hopper_k,
    nk_cross_tile_mxfp8e5m2_hopper_k = nk_cross_tile_hopper_k,
    nk_cross_shared_bytes_mxfp8e5m2_hopper_k = 0,
    nk_cross_slab_bytes_mxfp8e5m2_hopper_k = nk_cross_slab_bytes_ampere_k,
};

#pragma endregion Configuration

#pragma region Instructions

NUMKONG_DEVICE void nk_wgmma_fence_hopper_(void) { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }

/*  Orders this thread's generic-proxy writes of shared memory, `cp.async` ones included, before
 *  the async-proxy reads of a later @c wgmma. */
NUMKONG_DEVICE void nk_fence_proxy_async_hopper_(void) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

NUMKONG_DEVICE void nk_wgmma_commit_hopper_(void) { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }

/*  Waits for every @c wgmma group this warp committed; another warp of the warpgroup may still be
 *  reading shared memory until a barrier. */
NUMKONG_DEVICE void nk_wgmma_wait_hopper_(void) { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

NUMKONG_DEVICE void nk_wgmma_bf16_hopper_(nk_fui32_t accumulators[64], nk_u64_t a_descriptor, nk_u64_t b_descriptor,
                                          int accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"                                        //
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "                            //
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, " //
        "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, "  //
        "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, "  //
        "%50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"             //
        ", %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(accumulators[0].f), "+f"(accumulators[1].f), "+f"(accumulators[2].f), "+f"(accumulators[3].f),
          "+f"(accumulators[4].f), "+f"(accumulators[5].f), "+f"(accumulators[6].f), "+f"(accumulators[7].f),
          "+f"(accumulators[8].f), "+f"(accumulators[9].f), "+f"(accumulators[10].f), "+f"(accumulators[11].f),
          "+f"(accumulators[12].f), "+f"(accumulators[13].f), "+f"(accumulators[14].f), "+f"(accumulators[15].f),
          "+f"(accumulators[16].f), "+f"(accumulators[17].f), "+f"(accumulators[18].f), "+f"(accumulators[19].f),
          "+f"(accumulators[20].f), "+f"(accumulators[21].f), "+f"(accumulators[22].f), "+f"(accumulators[23].f),
          "+f"(accumulators[24].f), "+f"(accumulators[25].f), "+f"(accumulators[26].f), "+f"(accumulators[27].f),
          "+f"(accumulators[28].f), "+f"(accumulators[29].f), "+f"(accumulators[30].f), "+f"(accumulators[31].f),
          "+f"(accumulators[32].f), "+f"(accumulators[33].f), "+f"(accumulators[34].f), "+f"(accumulators[35].f),
          "+f"(accumulators[36].f), "+f"(accumulators[37].f), "+f"(accumulators[38].f), "+f"(accumulators[39].f),
          "+f"(accumulators[40].f), "+f"(accumulators[41].f), "+f"(accumulators[42].f), "+f"(accumulators[43].f),
          "+f"(accumulators[44].f), "+f"(accumulators[45].f), "+f"(accumulators[46].f), "+f"(accumulators[47].f),
          "+f"(accumulators[48].f), "+f"(accumulators[49].f), "+f"(accumulators[50].f), "+f"(accumulators[51].f),
          "+f"(accumulators[52].f), "+f"(accumulators[53].f), "+f"(accumulators[54].f), "+f"(accumulators[55].f),
          "+f"(accumulators[56].f), "+f"(accumulators[57].f), "+f"(accumulators[58].f), "+f"(accumulators[59].f),
          "+f"(accumulators[60].f), "+f"(accumulators[61].f), "+f"(accumulators[62].f), "+f"(accumulators[63].f)
        : "l"(a_descriptor), "l"(b_descriptor), "r"(accumulate)
        : "memory");
}

NUMKONG_DEVICE void nk_wgmma_f16_hopper_(nk_fui32_t accumulators[64], nk_u64_t a_descriptor, nk_u64_t b_descriptor,
                                         int accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"                                        //
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "                              //
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, " //
        "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, "  //
        "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, "  //
        "%50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"             //
        ", %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(accumulators[0].f), "+f"(accumulators[1].f), "+f"(accumulators[2].f), "+f"(accumulators[3].f),
          "+f"(accumulators[4].f), "+f"(accumulators[5].f), "+f"(accumulators[6].f), "+f"(accumulators[7].f),
          "+f"(accumulators[8].f), "+f"(accumulators[9].f), "+f"(accumulators[10].f), "+f"(accumulators[11].f),
          "+f"(accumulators[12].f), "+f"(accumulators[13].f), "+f"(accumulators[14].f), "+f"(accumulators[15].f),
          "+f"(accumulators[16].f), "+f"(accumulators[17].f), "+f"(accumulators[18].f), "+f"(accumulators[19].f),
          "+f"(accumulators[20].f), "+f"(accumulators[21].f), "+f"(accumulators[22].f), "+f"(accumulators[23].f),
          "+f"(accumulators[24].f), "+f"(accumulators[25].f), "+f"(accumulators[26].f), "+f"(accumulators[27].f),
          "+f"(accumulators[28].f), "+f"(accumulators[29].f), "+f"(accumulators[30].f), "+f"(accumulators[31].f),
          "+f"(accumulators[32].f), "+f"(accumulators[33].f), "+f"(accumulators[34].f), "+f"(accumulators[35].f),
          "+f"(accumulators[36].f), "+f"(accumulators[37].f), "+f"(accumulators[38].f), "+f"(accumulators[39].f),
          "+f"(accumulators[40].f), "+f"(accumulators[41].f), "+f"(accumulators[42].f), "+f"(accumulators[43].f),
          "+f"(accumulators[44].f), "+f"(accumulators[45].f), "+f"(accumulators[46].f), "+f"(accumulators[47].f),
          "+f"(accumulators[48].f), "+f"(accumulators[49].f), "+f"(accumulators[50].f), "+f"(accumulators[51].f),
          "+f"(accumulators[52].f), "+f"(accumulators[53].f), "+f"(accumulators[54].f), "+f"(accumulators[55].f),
          "+f"(accumulators[56].f), "+f"(accumulators[57].f), "+f"(accumulators[58].f), "+f"(accumulators[59].f),
          "+f"(accumulators[60].f), "+f"(accumulators[61].f), "+f"(accumulators[62].f), "+f"(accumulators[63].f)
        : "l"(a_descriptor), "l"(b_descriptor), "r"(accumulate)
        : "memory");
}

NUMKONG_DEVICE void nk_wgmma_i8_hopper_(nk_fui32_t accumulators[64], nk_u64_t a_descriptor, nk_u64_t b_descriptor,
                                        int accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"                                        //
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "                                //
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, " //
        "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, "  //
        "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, "  //
        "%50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"             //
        ", %64, %65, p;\n}\n"
        : "+r"(accumulators[0].u), "+r"(accumulators[1].u), "+r"(accumulators[2].u), "+r"(accumulators[3].u),
          "+r"(accumulators[4].u), "+r"(accumulators[5].u), "+r"(accumulators[6].u), "+r"(accumulators[7].u),
          "+r"(accumulators[8].u), "+r"(accumulators[9].u), "+r"(accumulators[10].u), "+r"(accumulators[11].u),
          "+r"(accumulators[12].u), "+r"(accumulators[13].u), "+r"(accumulators[14].u), "+r"(accumulators[15].u),
          "+r"(accumulators[16].u), "+r"(accumulators[17].u), "+r"(accumulators[18].u), "+r"(accumulators[19].u),
          "+r"(accumulators[20].u), "+r"(accumulators[21].u), "+r"(accumulators[22].u), "+r"(accumulators[23].u),
          "+r"(accumulators[24].u), "+r"(accumulators[25].u), "+r"(accumulators[26].u), "+r"(accumulators[27].u),
          "+r"(accumulators[28].u), "+r"(accumulators[29].u), "+r"(accumulators[30].u), "+r"(accumulators[31].u),
          "+r"(accumulators[32].u), "+r"(accumulators[33].u), "+r"(accumulators[34].u), "+r"(accumulators[35].u),
          "+r"(accumulators[36].u), "+r"(accumulators[37].u), "+r"(accumulators[38].u), "+r"(accumulators[39].u),
          "+r"(accumulators[40].u), "+r"(accumulators[41].u), "+r"(accumulators[42].u), "+r"(accumulators[43].u),
          "+r"(accumulators[44].u), "+r"(accumulators[45].u), "+r"(accumulators[46].u), "+r"(accumulators[47].u),
          "+r"(accumulators[48].u), "+r"(accumulators[49].u), "+r"(accumulators[50].u), "+r"(accumulators[51].u),
          "+r"(accumulators[52].u), "+r"(accumulators[53].u), "+r"(accumulators[54].u), "+r"(accumulators[55].u),
          "+r"(accumulators[56].u), "+r"(accumulators[57].u), "+r"(accumulators[58].u), "+r"(accumulators[59].u),
          "+r"(accumulators[60].u), "+r"(accumulators[61].u), "+r"(accumulators[62].u), "+r"(accumulators[63].u)
        : "l"(a_descriptor), "l"(b_descriptor), "r"(accumulate)
        : "memory");
}

NUMKONG_DEVICE void nk_wgmma_u8_hopper_(nk_fui32_t accumulators[64], nk_u64_t a_descriptor, nk_u64_t b_descriptor,
                                        int accumulate) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"                                        //
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.u8.u8 "                                //
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, " //
        "%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, "  //
        "%34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, "  //
        "%50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"             //
        ", %64, %65, p;\n}\n"
        : "+r"(accumulators[0].u), "+r"(accumulators[1].u), "+r"(accumulators[2].u), "+r"(accumulators[3].u),
          "+r"(accumulators[4].u), "+r"(accumulators[5].u), "+r"(accumulators[6].u), "+r"(accumulators[7].u),
          "+r"(accumulators[8].u), "+r"(accumulators[9].u), "+r"(accumulators[10].u), "+r"(accumulators[11].u),
          "+r"(accumulators[12].u), "+r"(accumulators[13].u), "+r"(accumulators[14].u), "+r"(accumulators[15].u),
          "+r"(accumulators[16].u), "+r"(accumulators[17].u), "+r"(accumulators[18].u), "+r"(accumulators[19].u),
          "+r"(accumulators[20].u), "+r"(accumulators[21].u), "+r"(accumulators[22].u), "+r"(accumulators[23].u),
          "+r"(accumulators[24].u), "+r"(accumulators[25].u), "+r"(accumulators[26].u), "+r"(accumulators[27].u),
          "+r"(accumulators[28].u), "+r"(accumulators[29].u), "+r"(accumulators[30].u), "+r"(accumulators[31].u),
          "+r"(accumulators[32].u), "+r"(accumulators[33].u), "+r"(accumulators[34].u), "+r"(accumulators[35].u),
          "+r"(accumulators[36].u), "+r"(accumulators[37].u), "+r"(accumulators[38].u), "+r"(accumulators[39].u),
          "+r"(accumulators[40].u), "+r"(accumulators[41].u), "+r"(accumulators[42].u), "+r"(accumulators[43].u),
          "+r"(accumulators[44].u), "+r"(accumulators[45].u), "+r"(accumulators[46].u), "+r"(accumulators[47].u),
          "+r"(accumulators[48].u), "+r"(accumulators[49].u), "+r"(accumulators[50].u), "+r"(accumulators[51].u),
          "+r"(accumulators[52].u), "+r"(accumulators[53].u), "+r"(accumulators[54].u), "+r"(accumulators[55].u),
          "+r"(accumulators[56].u), "+r"(accumulators[57].u), "+r"(accumulators[58].u), "+r"(accumulators[59].u),
          "+r"(accumulators[60].u), "+r"(accumulators[61].u), "+r"(accumulators[62].u), "+r"(accumulators[63].u)
        : "l"(a_descriptor), "l"(b_descriptor), "r"(accumulate)
        : "memory");
}

#pragma endregion Instructions

#pragma region Descriptors

/** The layout code of a @c wgmma descriptor for the 64-byte swizzle every staged operand takes. */
enum { nk_smem_swizzle_64_hopper_k = 2 };

/**
 *  @brief The shared-memory descriptor of a @c wgmma operand at @p address in @p layout, with
 *      @p leading_bytes between its groups along the leading dimension and @p stride_bytes between
 *      its 8-row groups.
 *
 *  Bits 0-13 hold the start address in 16-byte units, bits 16-29 and 32-45 both offsets alike, and
 *  bits 62-63 the layout. A K-major swizzled operand ignores the leading offset, and an N-major one
 *  steps it between column groups of the swizzle's width. The 64-byte swizzle XORs address bits 4-5
 *  with bits 7-8, so a start 32 bytes into a row reads the second half of the same rows, and the
 *  base-offset bits stay zero while every staged block starts on a 512-byte boundary.
 */
NUMKONG_DEVICE nk_u64_t nk_smem_descriptor_hopper_(nk_u32_t address, nk_u32_t layout, nk_u32_t leading_bytes,
                                                   nk_u32_t stride_bytes) {
    nk_u64_t const start = (address & 0x3FFFFu) >> 4, leading = leading_bytes >> 4, stride = stride_bytes >> 4;
    return start | (leading << 16) | (stride << 32) | ((nk_u64_t)layout << 62);
}

/** Most registers one @c nk_wgmma_fence_operands_hopper_ pins: an attention output's 4 blocks. */
enum { nk_wgmma_fence_registers_max_hopper_k = 128 };

/** Pins @p count registers between the asynchronous @c wgmma steps and the code around them, so the
 *  compiler moves no read or write of them across a fence or a wait. They are pinned as F32 when
 *  @p sums is @c nk_cross_epilogue_f32_k and as integers otherwise, their type in the MMA, since a
 *  reinterpreting move would read them early. */
NUMKONG_DEVICE void nk_wgmma_fence_operands_hopper_(nk_fui32_t *registers, unsigned count, nk_cross_epilogue_t sums) {
#pragma unroll nk_wgmma_fence_registers_max_hopper_k
    for (unsigned index = 0; index != nk_wgmma_fence_registers_max_hopper_k; ++index) {
        if (index >= count) continue;
        if (sums == nk_cross_epilogue_f32_k) asm volatile("" : "+f"(registers[index].f)::"memory");
        else asm volatile("" : "+r"(registers[index].u)::"memory");
    }
}

#pragma endregion Descriptors

#pragma region Multiplies

/** Adds the two 32-byte depth steps of one slab, the executing warpgroup's 64 A rows of @p stage
 *  against all its B rows, to @p accumulators, as BF16 sums. */
NUMKONG_DEVICE void nk_cross_issue_slab_bf16_hopper_(nk_fui32_t accumulators[64], unsigned char const *stage) {
    nk_u32_t const a_address = nk_shared_address_ampere_(stage + (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k *
                                                                     nk_cross_slab_bytes_ampere_k);
    nk_u32_t const b_address = nk_shared_address_ampere_(stage + nk_cross_stage_bytes_ampere_k);
    nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
    nk_wgmma_fence_hopper_();
    // K-major rows of 64 bytes, the leading offset unread, in 8-row groups 512 bytes apart.
#pragma unroll 2
    for (unsigned step = 0; step != 2; ++step)
        nk_wgmma_bf16_hopper_(
            accumulators, nk_smem_descriptor_hopper_(a_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512),
            nk_smem_descriptor_hopper_(b_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512), 1);
    nk_wgmma_commit_hopper_();
}

/** Adds the two 32-byte depth steps of one slab, the executing warpgroup's 64 A rows of @p stage
 *  against all its B rows, to @p accumulators, as F16 sums. */
NUMKONG_DEVICE void nk_cross_issue_slab_f16_hopper_(nk_fui32_t accumulators[64], unsigned char const *stage) {
    nk_u32_t const a_address = nk_shared_address_ampere_(stage + (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k *
                                                                     nk_cross_slab_bytes_ampere_k);
    nk_u32_t const b_address = nk_shared_address_ampere_(stage + nk_cross_stage_bytes_ampere_k);
    nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
    nk_wgmma_fence_hopper_();
    // K-major rows of 64 bytes, the leading offset unread, in 8-row groups 512 bytes apart.
#pragma unroll 2
    for (unsigned step = 0; step != 2; ++step)
        nk_wgmma_f16_hopper_(
            accumulators, nk_smem_descriptor_hopper_(a_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512),
            nk_smem_descriptor_hopper_(b_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512), 1);
    nk_wgmma_commit_hopper_();
}

/** Adds the two 32-byte depth steps of one slab, the executing warpgroup's 64 A rows of @p stage
 *  against all its B rows, to @p accumulators, as I8 sums. */
NUMKONG_DEVICE void nk_cross_issue_slab_i8_hopper_(nk_fui32_t accumulators[64], unsigned char const *stage) {
    nk_u32_t const a_address = nk_shared_address_ampere_(stage + (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k *
                                                                     nk_cross_slab_bytes_ampere_k);
    nk_u32_t const b_address = nk_shared_address_ampere_(stage + nk_cross_stage_bytes_ampere_k);
    nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_k);
    nk_wgmma_fence_hopper_();
    // K-major rows of 64 bytes, the leading offset unread, in 8-row groups 512 bytes apart.
#pragma unroll 2
    for (unsigned step = 0; step != 2; ++step)
        nk_wgmma_i8_hopper_(accumulators,
                            nk_smem_descriptor_hopper_(a_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512),
                            nk_smem_descriptor_hopper_(b_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512), 1);
    nk_wgmma_commit_hopper_();
}

/** Adds the two 32-byte depth steps of one slab, the executing warpgroup's 64 A rows of @p stage
 *  against all its B rows, to @p accumulators, as U8 sums. */
NUMKONG_DEVICE void nk_cross_issue_slab_u8_hopper_(nk_fui32_t accumulators[64], unsigned char const *stage) {
    nk_u32_t const a_address = nk_shared_address_ampere_(stage + (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k *
                                                                     nk_cross_slab_bytes_ampere_k);
    nk_u32_t const b_address = nk_shared_address_ampere_(stage + nk_cross_stage_bytes_ampere_k);
    nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_k);
    nk_wgmma_fence_hopper_();
    // K-major rows of 64 bytes, the leading offset unread, in 8-row groups 512 bytes apart.
#pragma unroll 2
    for (unsigned step = 0; step != 2; ++step)
        nk_wgmma_u8_hopper_(accumulators,
                            nk_smem_descriptor_hopper_(a_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512),
                            nk_smem_descriptor_hopper_(b_address + 32 * step, nk_smem_swizzle_64_hopper_k, 16, 512), 1);
    nk_wgmma_commit_hopper_();
}

/** Widens this thread's row of @p stage, 64 E2M3 codes, in place into i8 times 8, and publishes the
 *  stage to the tensor cores once every row is done. */
NUMKONG_DEVICE void nk_cross_widen_e2m3_hopper_(unsigned char *stage) {
    uint4 *row = (uint4 *)(stage + threadIdx.x * nk_cross_slab_bytes_ampere_k);
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk) {
        uint4 const codes = row[chunk];
        row[chunk] = make_uint4(nk_e2m3x4_to_i8x4_ampere_(codes.x), nk_e2m3x4_to_i8x4_ampere_(codes.y),
                                nk_e2m3x4_to_i8x4_ampere_(codes.z), nk_e2m3x4_to_i8x4_ampere_(codes.w));
    }
    nk_fence_proxy_async_hopper_();
    __syncthreads();
}

/**
 *  @brief Folds one slab of E2M1 nibble pairs, 128 values per row, in two passes: each widens half
 *      of this thread's row in place into a whole row of 1-byte codes, and issues its two steps.
 *
 *  Widened chunk @c j of a pass comes from raw bytes 8j to 8j + 7 of that half, in the order the
 *  widening leaves its nibbles, which A and B share. The second pass waits for every warp's first
 *  steps before it rewrites the stage.
 */
NUMKONG_DEVICE void nk_cross_multiply_e2m1_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    uint4 raw[4];
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk)
        raw[chunk] = *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                                nk_cross_slab_bytes_ampere_k));
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        if (half) {
            nk_wgmma_wait_hopper_();
            __syncthreads();
        }
#pragma unroll 4
        for (unsigned chunk = 0; chunk != 4; ++chunk) {
            uint4 const codes = raw[half * 2 + chunk / 2];
            uint4 widened;
            nk_e2m1x8_to_i8x8_ampere_(chunk & 1 ? codes.z : codes.x, &widened.x, &widened.y);
            nk_e2m1x8_to_i8x8_ampere_(chunk & 1 ? codes.w : codes.y, &widened.z, &widened.w);
            *(uint4 *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                 nk_cross_slab_bytes_ampere_k)) = widened;
        }
        nk_fence_proxy_async_hopper_();
        __syncthreads();
        nk_cross_issue_slab_i8_hopper_(accumulators, stage);
    }
}

/**
 *  @brief Folds one slab of I4 nibble pairs, 128 values per row, in two passes: each widens half of
 *      this thread's row in place into a whole row of 1-byte codes, and issues its two steps.
 *
 *  Widened chunk @c j of a pass comes from raw bytes 8j to 8j + 7 of that half, in the order the
 *  widening leaves its nibbles, which A and B share. The second pass waits for every warp's first
 *  steps before it rewrites the stage.
 */
NUMKONG_DEVICE void nk_cross_multiply_i4_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    uint4 raw[4];
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk)
        raw[chunk] = *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                                nk_cross_slab_bytes_ampere_k));
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        if (half) {
            nk_wgmma_wait_hopper_();
            __syncthreads();
        }
#pragma unroll 4
        for (unsigned chunk = 0; chunk != 4; ++chunk) {
            uint4 const codes = raw[half * 2 + chunk / 2];
            uint4 widened;
            nk_i4x8_to_i8x8_simt_(chunk & 1 ? codes.z : codes.x, &widened.x, &widened.y);
            nk_i4x8_to_i8x8_simt_(chunk & 1 ? codes.w : codes.y, &widened.z, &widened.w);
            *(uint4 *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                 nk_cross_slab_bytes_ampere_k)) = widened;
        }
        nk_fence_proxy_async_hopper_();
        __syncthreads();
        nk_cross_issue_slab_i8_hopper_(accumulators, stage);
    }
}

/**
 *  @brief Folds one slab of U4 nibble pairs, 128 values per row, in two passes: each widens half of
 *      this thread's row in place into a whole row of 1-byte codes, and issues its two steps.
 *
 *  Widened chunk @c j of a pass comes from raw bytes 8j to 8j + 7 of that half, in the order the
 *  widening leaves its nibbles, which A and B share. The second pass waits for every warp's first
 *  steps before it rewrites the stage.
 */
NUMKONG_DEVICE void nk_cross_multiply_u4_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    uint4 raw[4];
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk)
        raw[chunk] = *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                                nk_cross_slab_bytes_ampere_k));
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        if (half) {
            nk_wgmma_wait_hopper_();
            __syncthreads();
        }
#pragma unroll 4
        for (unsigned chunk = 0; chunk != 4; ++chunk) {
            uint4 const codes = raw[half * 2 + chunk / 2];
            uint4 widened;
            nk_u4x8_to_u8x8_simt_(chunk & 1 ? codes.z : codes.x, &widened.x, &widened.y);
            nk_u4x8_to_u8x8_simt_(chunk & 1 ? codes.w : codes.y, &widened.z, &widened.w);
            *(uint4 *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                 nk_cross_slab_bytes_ampere_k)) = widened;
        }
        nk_fence_proxy_async_hopper_();
        __syncthreads();
        nk_cross_issue_slab_u8_hopper_(accumulators, stage);
    }
}

NUMKONG_DEVICE void nk_dots_bf16_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_issue_slab_bf16_hopper_(accumulators, stage);
}

NUMKONG_DEVICE void nk_dots_f16_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_issue_slab_f16_hopper_(accumulators, stage);
}

/** E5M2 as F16, exact on the F16 MMA, widened in place half a row at a time. */
NUMKONG_DEVICE void nk_dots_e5m2_multiply_hopper_(nk_fui32_t accumulators[64], nk_byte_t *stage) {
    uint4 raw[4];
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk)
        raw[chunk] = *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                                nk_cross_slab_bytes_ampere_k));
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        // The second half waits for every warp's first steps before it rewrites the stage.
        if (half) {
            nk_wgmma_wait_hopper_();
            __syncthreads();
        }
#pragma unroll 4
        for (unsigned chunk = 0; chunk != 4; ++chunk) {
            uint4 const codes = raw[half * 2 + chunk / 2];
            uint4 widened;
            nk_e5m2x4_to_f16x4_ampere_(chunk & 1 ? codes.z : codes.x, &widened.x, &widened.y);
            nk_e5m2x4_to_f16x4_ampere_(chunk & 1 ? codes.w : codes.y, &widened.z, &widened.w);
            *(uint4 *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                 nk_cross_slab_bytes_ampere_k)) = widened;
        }
        nk_fence_proxy_async_hopper_();
        __syncthreads();
        nk_cross_issue_slab_f16_hopper_(accumulators, stage);
    }
}

/** E4M3 as F16 times 2⁻⁸, exact on the F16 MMA, widened in place half a row at a time, so the
 *  products come out times 2⁻¹⁶. */
NUMKONG_DEVICE void nk_dots_e4m3_multiply_hopper_(nk_fui32_t accumulators[64], nk_byte_t *stage) {
    uint4 raw[4];
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk)
        raw[chunk] = *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                                nk_cross_slab_bytes_ampere_k));
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        // The second half waits for every warp's first steps before it rewrites the stage.
        if (half) {
            nk_wgmma_wait_hopper_();
            __syncthreads();
        }
#pragma unroll 4
        for (unsigned chunk = 0; chunk != 4; ++chunk) {
            uint4 const codes = raw[half * 2 + chunk / 2];
            uint4 widened;
            nk_e4m3x4_to_f16x4_ampere_(chunk & 1 ? codes.z : codes.x, &widened.x, &widened.y);
            nk_e4m3x4_to_f16x4_ampere_(chunk & 1 ? codes.w : codes.y, &widened.z, &widened.w);
            *(uint4 *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                 nk_cross_slab_bytes_ampere_k)) = widened;
        }
        nk_fence_proxy_async_hopper_();
        __syncthreads();
        nk_cross_issue_slab_f16_hopper_(accumulators, stage);
    }
}

/** E3M2 as F16 times 2⁻¹², exact on the F16 MMA, widened in place half a row at a time, so the
 *  products come out times 2⁻²⁴. */
NUMKONG_DEVICE void nk_dots_e3m2_multiply_hopper_(nk_fui32_t accumulators[64], nk_byte_t *stage) {
    uint4 raw[4];
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk)
        raw[chunk] = *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                                nk_cross_slab_bytes_ampere_k));
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        // The second half waits for every warp's first steps before it rewrites the stage.
        if (half) {
            nk_wgmma_wait_hopper_();
            __syncthreads();
        }
#pragma unroll 4
        for (unsigned chunk = 0; chunk != 4; ++chunk) {
            uint4 const codes = raw[half * 2 + chunk / 2];
            uint4 widened;
            nk_e3m2x4_to_f16x4_ampere_(chunk & 1 ? codes.z : codes.x, &widened.x, &widened.y);
            nk_e3m2x4_to_f16x4_ampere_(chunk & 1 ? codes.w : codes.y, &widened.z, &widened.w);
            *(uint4 *)(stage + nk_swizzled_offset_xor_line_simt_(threadIdx.x, chunk << 4,
                                                                 nk_cross_slab_bytes_ampere_k)) = widened;
        }
        nk_fence_proxy_async_hopper_();
        __syncthreads();
        nk_cross_issue_slab_f16_hopper_(accumulators, stage);
    }
}

/** E2M3 as i8 times 8, exact on the integer MMA, so the products come out times 64. */
NUMKONG_DEVICE void nk_dots_e2m3_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_widen_e2m3_hopper_(stage);
    nk_cross_issue_slab_i8_hopper_(accumulators, stage);
}

/** E2M1 as i8 times 2, exact on the integer MMA, so the products come out times 4. */
NUMKONG_DEVICE void nk_dots_e2m1_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_multiply_e2m1_hopper_(accumulators, stage);
}

NUMKONG_DEVICE void nk_dots_i8_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_issue_slab_i8_hopper_(accumulators, stage);
}

NUMKONG_DEVICE void nk_dots_u8_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_issue_slab_u8_hopper_(accumulators, stage);
}

NUMKONG_DEVICE void nk_dots_i4_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_multiply_i4_hopper_(accumulators, stage);
}

NUMKONG_DEVICE void nk_dots_u4_multiply_hopper_(nk_fui32_t accumulators[64], unsigned char *stage) {
    nk_cross_multiply_u4_hopper_(accumulators, stage);
}

#pragma endregion Multiplies

#pragma region Tile

NUMKONG_DEVICE void nk_cross_accumulators_clear_hopper_(nk_fui32_t accumulators[64]) {
#pragma unroll 64
    for (unsigned index = 0; index != 64; ++index) accumulators[index].u = 0;
}

/** Fills all but one stage of the ring ahead of slab @p first_slab, with none from @p end_slab on;
 *  the first warpgroup issues every copy, as the Ampere tile's 128 threads do. */
NUMKONG_DEVICE void nk_cross_prologue_hopper_(nk_cross_shared_ampere_t *shared,
                                              nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                              nk_size_t first_column, nk_size_t first_slab, nk_size_t end_slab,
                                              int copies) {
#pragma unroll nk_cross_stages_ampere_k - 1
    for (unsigned stage = 0; stage != nk_cross_stages_ampere_k - 1; ++stage) {
        if (copies && first_slab + stage < end_slab)
            nk_cross_stage_ampere_(shared->stages[stage][0], shared->stages[stage][1], arguments, first_row,
                                   first_column, (first_slab + stage) * nk_cross_slab_bytes_ampere_k);
        nk_commit_async_ampere_();
    }
}

/** Refills the stage every warp is done with, with the slab @p slab + stages − 1 ahead, unless it
 *  reaches @p end_slab. */
NUMKONG_DEVICE void nk_cross_prefetch_hopper_(nk_cross_shared_ampere_t *shared,
                                              nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                              nk_size_t first_column, nk_size_t slab, nk_size_t end_slab,
                                              unsigned write_stage, int copies) {
    nk_size_t const prefetch = slab + nk_cross_stages_ampere_k - 1;
    if (copies && prefetch < end_slab)
        nk_cross_stage_ampere_(shared->stages[write_stage][0], shared->stages[write_stage][1], arguments, first_row,
                               first_column, prefetch * nk_cross_slab_bytes_ampere_k);
    nk_commit_async_ampere_();
}

/**
 *  @brief Writes the output tile once every step is done.
 *  @param[in] epilogue What the accumulators hold and how they reach the output.
 *  @param[in] output_scale Undoes the power of two a widening introduced, or 1.
 *  @param[in] norm How the squared norms are stored and the metric is computed; unused for dots.
 *  @param[in] metric The dot product itself, or a distance from it and the two squared norms.
 *  @param[in] squares Whether this thread squared a staged row, so @p norm_value is its row's.
 *  @param[in] norm_value This thread's finalized squared norm of A row t, or of B row t − 128.
 *
 *  Warpgroup @c w multiplies A rows 64w to 64w + 63 by all 128 B rows, holding accumulator @c i at
 *  row 64w + 16 · warp + 8 · ((i / 2) mod 2) + lane / 4 and column 8 · (i / 4) + 2 · (lane mod 4) +
 *  i mod 2. Row norms, then column norms, go to the ring's first stage after every warp's steps.
 */
NUMKONG_DEVICE void nk_cross_tile_store_hopper_(nk_cross_shared_ampere_t *shared, nk_fui32_t accumulators[64],
                                                nk_cross_epilogue_t epilogue, nk_f32_t output_scale,
                                                nk_cross_norm_t norm, nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                nk_size_t first_row, nk_size_t first_column, int squares,
                                                nk_fui32_t norm_value, nk_cross_tile_arguments_t const *arguments) {
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t *norms = shared->norms;
    if (metric != nk_cross_metric_dot_k) {
        __syncthreads();
        nk_size_t const column = first_column + threadIdx.x - nk_cross_tile_ampere_k;
        nk_u32_t const *column_norms = (nk_u32_t const *)arguments->b_norms;
        if (squares) norms[threadIdx.x] = norm_value;
        else norms[threadIdx.x].u = column < arguments->column_count ? column_norms[column] : 0;
        __syncthreads();
    }

    unsigned const group = lane >> 2, quad = lane & 3;
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
        nk_size_t const row = first_row + tile_row;
        if (row >= arguments->rows_end) continue;
        nk_size_t column_begin, column_end;
        nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
        nk_byte_t *output = (nk_byte_t *)arguments->c + row * arguments->c_stride;
        nk_f32_t *output_f32 = (nk_f32_t *)output;
        nk_u32_t *output_u32 = (nk_u32_t *)output;
        nk_fui32_t row_norm;
        row_norm.u = metric == nk_cross_metric_dot_k ? 0 : norms[tile_row].u;
#pragma unroll nk_cross_tile_ampere_k / 8
        for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
            for (unsigned pair = 0; pair != 2; ++pair) {
                unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
                nk_size_t const column = first_column + tile_column;
                if (column < column_begin || column >= column_end) continue;
                nk_fui32_t const sum = accumulators[column_tile * 4 + half * 2 + pair];
                if (metric == nk_cross_metric_dot_k) {
                    if (epilogue == nk_cross_epilogue_f32_k) output_f32[column] = sum.f * output_scale;
                    else if (epilogue == nk_cross_epilogue_i32_k) output_u32[column] = sum.u;
                    else output_f32[column] = (nk_f32_t)sum.i * output_scale;
                    continue;
                }
                if (nk_cross_symmetric_simt_(band) && column == row) {
                    output_f32[column] = 0.0f;
                    continue;
                }
                nk_fui32_t const column_norm = norms[nk_cross_tile_ampere_k + tile_column];
                nk_f32_t const dot = nk_cross_dot_to_f32_simt_(sum, epilogue, output_scale);
                if (norm != nk_cross_norm_f32_k)
                    output_f32[column] = nk_cross_integer_metric_simt_(metric, norm, sum.u, row_norm.u, column_norm.u);
                else if (metric == nk_cross_metric_angular_k)
                    output_f32[column] = nk_f32_angular_simt_(dot, row_norm.f, column_norm.f);
                else output_f32[column] = nk_f32_euclidean_simt_(dot, row_norm.f, column_norm.f);
            }
    }
}

/** Writes the sums of a cut piece into its @p slot , in rows of the tile, as
 *  @c nk_cross_tile_store_slot_ampere_ does, then this thread's norm of A row t, or of B row
 *  t − 128, after them, for a fold to add up. */
NUMKONG_DEVICE void nk_cross_tile_store_slot_hopper_(nk_byte_t *slot, nk_fui32_t accumulators[64],
                                                     nk_cross_epilogue_t epilogue, nk_f32_t output_scale,
                                                     nk_fui32_t norm_value) {
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    unsigned const group = lane >> 2, quad = lane & 3;
    nk_fui32_t *sums = (nk_fui32_t *)slot, *norms = sums + nk_cross_tile_ampere_k * nk_cross_tile_ampere_k;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            unsigned const tile_column = column_tile * 8 + quad * 2;
            nk_fui32_t const *pair = &accumulators[column_tile * 4 + half * 2];
            // The two columns of a pair sit side by side, so one 8-byte store writes both.
            uint2 *partials = (uint2 *)&sums[tile_row * nk_cross_tile_ampere_k + tile_column];
            *partials = make_uint2(nk_cross_tile_value_ampere_(pair[0], epilogue, output_scale).u,
                                   nk_cross_tile_value_ampere_(pair[1], epilogue, output_scale).u);
        }
    norms[threadIdx.x] = norm_value;
}

/** Walks @p piece of a BF16 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_bf16_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                       nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_bf16_ampere_(stage, &position->row_norm.f);
        nk_dots_bf16_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_bf16_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_bf16_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        if (squares)
            norm_value.f = threadIdx.x < nk_cross_tile_ampere_k
                               ? nk_cross_line_norm_bf16_simt_(arguments->a, arguments->a_stride,
                                                               first_row + threadIdx.x, arguments->rows_end,
                                                               arguments->depth, norm_value.f)
                               : nk_cross_line_norm_bf16_simt_(arguments->b, arguments->b_stride,
                                                               first_column + threadIdx.x - nk_cross_tile_ampere_k,
                                                               arguments->column_count, arguments->depth, norm_value.f);
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
        if (metric != nk_cross_metric_dot_k)
            nk_cross_rescan_cells_bf16_cuda_(band, metric, arguments, first_row, first_column, nk_cross_tile_hopper_k,
                                             shared.norms, shared.norms + nk_cross_tile_ampere_k);
    }
}

/** Walks @p piece of a F16 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_f16_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                      nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                      nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_f16_ampere_(stage, &position->row_norm.f);
        nk_dots_f16_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_f16_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                              nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_f16_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a E5M2 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e5m2_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                       nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_e5m2_ampere_(stage, &position->row_norm.f);
        nk_dots_e5m2_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e5m2_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e5m2_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a E4M3 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e4m3_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                       nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 65536.0f,
    position->norm_scale = 65536.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_e4m3_ampere_(stage, &position->row_norm.f);
        nk_dots_e4m3_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e4m3_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e4m3_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a E3M2 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e3m2_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                       nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 16777216.0f,
    position->norm_scale = 16777216.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.f = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_e3m2_ampere_(stage, &position->row_norm.f);
        nk_dots_e3m2_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e3m2_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e3m2_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, 0, position.row_norm.f,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a E2M3 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m3_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                       nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 0.015625f,
    position->norm_scale = 0.015625f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_e2m3_ampere_(stage, &position->row_norm.u);
        nk_dots_e2m3_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_to_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e2m3_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e2m3_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, position.row_norm.u, 0,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_i32_to_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_i32_to_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a E2M1 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_e2m1_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                       nk_diagonal_band_t band,
                                                       nk_cross_tile_arguments_t const *arguments,
                                                       nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                       nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 0.25f,
    position->norm_scale = 0.25f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_e2m1_ampere_(stage, &position->row_norm.u);
        nk_dots_e2m1_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_to_f32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_e2m1_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                               nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_e2m1_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_f32_k, position.row_norm.u, 0,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_i32_to_f32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_i32_to_f32_k, position.output_scale,
                                    nk_cross_norm_f32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a I8 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_i8_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                     nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments, nk_cross_piece_t piece,
                                                     nk_fui32_t accumulators[64], nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_i8_ampere_(stage, &position->row_norm.u);
        nk_dots_i8_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_i8_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_i8_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_i32_k, position.row_norm.u, 0,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                    nk_cross_norm_i32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a I4 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_i4_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                     nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments, nk_cross_piece_t piece,
                                                     nk_fui32_t accumulators[64], nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_i4_ampere_(stage, &position->row_norm.u);
        nk_dots_i4_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_i4_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_i4_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_i32_k, position.row_norm.u, 0,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                    nk_cross_norm_i32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a U8 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_u8_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                     nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments, nk_cross_piece_t piece,
                                                     nk_fui32_t accumulators[64], nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_u8_ampere_(stage, &position->row_norm.u);
        nk_dots_u8_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_u8_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_u8_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_u32_k, position.row_norm.u, 0,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                    nk_cross_norm_u32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

/** Walks @p piece of a U4 tile into @p accumulators and this thread's running norm, of A row t or
 *  of B row t − 128, kept as the row norm of @p position , clearing both when the piece opens its
 *  tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_u4_hopper_(nk_cross_shared_ampere_t *shared, nk_cross_metric_t metric,
                                                     nk_diagonal_band_t band,
                                                     nk_cross_tile_arguments_t const *arguments, nk_cross_piece_t piece,
                                                     nk_fui32_t accumulators[64], nk_cross_tile_position_t *position) {
    int const copies = threadIdx.x < nk_cross_threads_ampere_k;
    int const squares = metric != nk_cross_metric_dot_k && (copies || nk_cross_symmetric_simt_(band));
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        position->row_norm.u = 0;
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_prologue_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab, copies);

    unsigned read_stage = 0, write_stage = nk_cross_stages_ampere_k - 1;
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(nk_cross_stages_ampere_k - 2);
        nk_fence_proxy_async_hopper_();
        // This stage's copies are in, and every warp is done with the stage refilled below.
        __syncthreads();
        nk_byte_t *stage = shared->stages[read_stage][0];
        if (squares) nk_cross_stage_norm_u4_ampere_(stage, &position->row_norm.u);
        nk_dots_u4_multiply_hopper_(accumulators, stage);
        nk_cross_prefetch_hopper_(shared, arguments, first_row, first_column, slab, end_slab, write_stage, copies);
        nk_wgmma_wait_hopper_();
        nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_i32_k);
        read_stage = read_stage + 1 == nk_cross_stages_ampere_k ? 0 : read_stage + 1;
        write_stage = write_stage + 1 == nk_cross_stages_ampere_k ? 0 : write_stage + 1;
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_u4_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                             nk_cross_tile_arguments_t const *arguments) {
    // A 512-byte boundary starts every stage, as the 64-byte swizzle's zero base offset requires.
    __shared__ __align__(1024) nk_cross_shared_ampere_t shared;

    int const squares = metric != nk_cross_metric_dot_k &&
                        (threadIdx.x < nk_cross_threads_ampere_k || nk_cross_symmetric_simt_(band));
    nk_fui32_t accumulators[64];
    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};

    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of the ring retire before this tile's prologue refills it.
        __syncthreads();
        if (!nk_cross_tile_mainloop_u4_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        nk_fui32_t norm_value = nk_cross_norm_finalize_simt_(nk_cross_norm_u32_k, position.row_norm.u, 0,
                                                             position.norm_scale);
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_u32_t)));
        if (slot) {
            nk_cross_tile_store_slot_hopper_(slot, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                             norm_value);
            continue;
        }
        nk_cross_tile_store_hopper_(&shared, accumulators, nk_cross_epilogue_i32_k, position.output_scale,
                                    nk_cross_norm_u32_k, metric, band, first_row, first_column, squares, norm_value,
                                    arguments);
    }
}

#pragma endregion Tile

/*  Block-scaled tiles widen both operands into BF16 in shared memory, every code times its block's
 *  rebased scale, exact in BF16, one depth step of 32 at a time, and multiply those steps with the
 *  BF16 @c wgmma slab of the plain tiles. Each of the 256 threads widens one staged row, A rows
 *  then B rows, so the widening is shared by the whole tile rather than repeated per warp. One
 *  stage of codes and one widened step fit the static 48 KB beside the scales and the rebasing. */
#pragma region Block Scales

/** Shared memory of a block-scaled tile: one widened BF16 step of 32 depths, A then B, on the
 *  512-byte boundary its swizzle needs, one stage of codes, the rebased F32 scales of the staged
 *  slab for the 128 rows of A and of B, the rows' rebasing, and a NVFP4 tile's squared norms of its
 *  rows and columns. */
typedef struct {
    unsigned char widened[2][nk_cross_stage_bytes_ampere_k];
    unsigned char codes[2][nk_cross_stage_bytes_ampere_k];
    nk_f32_t scales[2][nk_cross_tile_ampere_k][8];
    nk_i32_t bases[2][nk_cross_tile_ampere_k];
    nk_i32_t spreads[2][nk_cross_tile_ampere_k];
    nk_cross_wide_sum_t norms[2][nk_cross_tile_ampere_k];
} nk_cross_scaled_shared_hopper_t;

/** The 16 staged bytes of chunk @p chunk of row @p row of a 64-byte-swizzled stage. */
NUMKONG_DEVICE uint4 nk_cross_staged_chunk_hopper_(unsigned char const *stage, unsigned row, unsigned chunk) {
    return *(uint4 const *)(stage + nk_swizzled_offset_xor_line_simt_(row, chunk << 4, nk_cross_slab_bytes_ampere_k));
}

/** Writes 32 E2M1 @p codes as one widened BF16 row of a 64-byte-swizzled step, the first 16 times
 *  @p first_scale and the rest times @p second_scale . */
NUMKONG_DEVICE void nk_cross_widened_store_e2m1x32_hopper_(nk_byte_t *step, unsigned row, uint4 codes,
                                                           nk_f32_t first_scale, nk_f32_t second_scale) {
    nk_u32_t const words[4] = {codes.x, codes.y, codes.z, codes.w};
    nk_u32_t const scales[2] = {nk_f32_to_bf16_bits_ampere_(first_scale), nk_f32_to_bf16_bits_ampere_(second_scale)};
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk) {
        uint4 pairs;
        nk_e2m1x8_scaled_to_bf16x8_ampere_(words[chunk], scales[chunk / 2], (nk_u32_t *)&pairs);
        *(uint4 *)(step + nk_swizzled_offset_xor_line_simt_(row, chunk << 4, nk_cross_slab_bytes_ampere_k)) = pairs;
    }
}

/** Writes 16 F16 values of @p halves times @p scale as half @p half of one widened BF16 row of a
 *  64-byte-swizzled step, each product rounded once. */
NUMKONG_DEVICE void nk_cross_widened_store_f16x16_hopper_(nk_byte_t *step, unsigned row, unsigned half,
                                                          nk_u32_t const halves[8], nk_f32_t scale) {
#pragma unroll 2
    for (unsigned chunk = 0; chunk != 2; ++chunk) {
        uint4 words;
        nk_u32_t *word = (nk_u32_t *)&words;
#pragma unroll 4
        for (unsigned pair = 0; pair != 4; ++pair) {
            float2 const values = __half22float2(*(__half2 const *)&halves[chunk * 4 + pair]);
            word[pair] = nk_f32_to_bf16_bits_ampere_(values.x * scale) |
                         (nk_f32_to_bf16_bits_ampere_(values.y * scale) << 16);
        }
        *(uint4 *)(step + nk_swizzled_offset_xor_line_simt_(row, (half * 2 + chunk) << 4,
                                                            nk_cross_slab_bytes_ampere_k)) = words;
    }
}

/** Stages slab @p slab's codes from the first 128 threads, each copying for one A and one B row,
 *  or none from @p end_slab on. */
NUMKONG_DEVICE void nk_cross_scaled_stage_codes_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                        nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t slab, nk_size_t end_slab) {
    if (threadIdx.x < nk_cross_threads_ampere_k && slab < end_slab)
        nk_cross_stage_ampere_(shared->codes[0], shared->codes[1], arguments, first_row, first_column,
                               slab * nk_cross_slab_bytes_ampere_k);
    nk_commit_async_ampere_();
}

/** Stages the F32 UE4M3 scales of @p count blocks from @p first, from the first 128
 *  threads, one A and one B row each. */
NUMKONG_DEVICE void nk_cross_scaled_stage_ue4m3_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                        nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t blocks, nk_size_t first,
                                                        unsigned count) {
    if (threadIdx.x >= nk_cross_threads_ampere_k) return;
    unsigned char codes[2][8];
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first, count, codes);
#pragma unroll 2
    for (unsigned side = 0; side != 2; ++side)
#pragma unroll 8
        for (unsigned block = 0; block != 8; ++block)
            shared->scales[side][threadIdx.x][block] = nk_cross_relative_scale_ue4m3_cuda_(codes[side][block], 0);
}

/** Stages the rebased F32 UE8M0 scales of @p count blocks from @p first, from the first 128
 *  threads, one A and one B row each. */
NUMKONG_DEVICE void nk_cross_scaled_stage_ue8m0_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                        nk_cross_tile_arguments_t const *arguments, nk_size_t first_row,
                                                        nk_size_t first_column, nk_size_t blocks, nk_size_t first,
                                                        unsigned count) {
    if (threadIdx.x >= nk_cross_threads_ampere_k) return;
    unsigned char codes[2][8];
    nk_cross_scaled_codes_ampere_(arguments, first_row, first_column, blocks, first, count, codes);
#pragma unroll 2
    for (unsigned side = 0; side != 2; ++side)
#pragma unroll 8
        for (unsigned block = 0; block != 8; ++block)
            shared->scales[side][threadIdx.x][block] = nk_relative_ue8m0_to_f32_ampere_(
                codes[side][block], shared->bases[side][threadIdx.x]);
}

#pragma endregion Block Scales

#pragma region NVFP4 Tiles

/** Widens step @p step of the staged slab, 32 depths of this thread's staged row, A rows from the
 *  first 128 threads and B rows from the rest, times each block's rebased scale, into BF16. */
NUMKONG_DEVICE void nk_cross_widen_nvfp4_hopper_(nk_cross_scaled_shared_hopper_t *shared, unsigned step) {
    unsigned const side = threadIdx.x >> 7, row = threadIdx.x & 127;
    nk_f32_t const *scales = shared->scales[side][row];
    nk_cross_widened_store_e2m1x32_hopper_(shared->widened[side], row,
                                           nk_cross_staged_chunk_hopper_(shared->codes[side], row, step),
                                           scales[step * 2], scales[step * 2 + 1]);
}

/** Writes this thread's columns of output row @p row , at @p tile_row of the tile, from @p half of
 *  its @p accumulators : both bases and the tensor factors applied once, the rows' and columns'
 *  @p norms for a normalized @p metric , and exact sums where spreads leave the rebased window.
 *  A cut piece writes its partial dots into its @p slot instead, the exact ones only if
 *  @p exact_piece . */
NUMKONG_DEVICE void nk_cross_scaled_row_nvfp4_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_scaled_factors_simt_t const *factors,
                                                      nk_cross_wide_sum_t const norms[2][nk_cross_tile_ampere_k],
                                                      nk_fui32_t const accumulators[64], unsigned half,
                                                      unsigned tile_row, nk_size_t row, nk_size_t first_column,
                                                      nk_byte_t *slot, int exact_piece) {
    unsigned const quad = threadIdx.x & 3;
    int const normalized = metric != nk_cross_metric_dot_k;
    nk_size_t column_begin, column_end;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
    nk_byte_t *output = slot ? slot + tile_row * nk_cross_tile_ampere_k * sizeof(nk_cross_wide_sum_t)
                             : (nk_byte_t *)arguments->c + row * arguments->c_stride;
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)output;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            if (slot) {
                partials[tile_column].sum = accumulators[column_tile * 4 + half * 2 + pair].f;
                partials[tile_column].exponent = 0;
                continue;
            }
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[column_tile * 4 + half * 2 + pair].f, 0, 0, 0, 0, factors, &dot,
                                       &a_sumsq, &b_sumsq);
            if (normalized)
                a_sumsq = nk_cross_wide_times_cuda_(norms[0][tile_row], factors->a_squares),
                b_sumsq = nk_cross_wide_times_cuda_(norms[1][tile_column], factors->b_squares);
            nk_cross_store_scaled_cuda_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
}

/** Walks @p piece of a NVFP4 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and summing the tile's norms into @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_nvfp4_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                        nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                        nk_cross_tile_arguments_t const *arguments,
                                                        nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                        nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 16;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    int const normalized = metric != nk_cross_metric_dot_k;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        if (normalized) nk_cross_scaled_norms_nvfp4_ampere_(arguments, first_row, first_column, shared->norms);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_stage_ue4m3_hopper_(shared, arguments, first_row, first_column, blocks, first_slab * 8, 8);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(0);
        // This slab's codes and scales are in.
        __syncthreads();
#pragma unroll 4
        for (unsigned step = 0; step != 4; ++step) {
            nk_cross_widen_nvfp4_hopper_(shared, step);
            nk_fence_proxy_async_hopper_();
            __syncthreads();
            nk_cross_issue_slab_bf16_hopper_(accumulators, shared->widened[0]);
            nk_wgmma_wait_hopper_();
            nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
            // Every warpgroup is done reading the widened step before the next one rewrites it.
            __syncthreads();
        }
        nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, slab + 1, end_slab);
        nk_cross_scaled_stage_ue4m3_hopper_(shared, arguments, first_row, first_column, blocks, (slab + 1) * 8, 8);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_nvfp4_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                nk_cross_tile_arguments_t const *arguments) {
    // The 64-byte swizzle's zero base offset needs the widened step on a 512-byte boundary
    __shared__ __align__(1024) nk_cross_scaled_shared_hopper_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, group = lane >> 2;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t accumulators[64];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of every buffer retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_nvfp4_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        // Without slabs the rebasing and norms need a barrier before other threads' rows read them.
        __syncthreads();
        // The piece starting the depth alone holds the exact dots, which span the whole of it.
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        int const exact_piece = !slot || !piece.first_slab;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            nk_size_t const row = first_row + tile_row;
            if (row >= arguments->rows_end) continue;
            nk_cross_scaled_row_nvfp4_hopper_(metric, band, arguments, &factors, shared.norms, accumulators, half,
                                              tile_row, row, first_column, slot, exact_piece);
        }
    }
}

#pragma endregion NVFP4 Tiles

#pragma region MXFP4 Tiles

/** Widens step @p step of the staged slab, 32 depths of this thread's staged row, A rows from the
 *  first 128 threads and B rows from the rest, times each block's rebased scale, into BF16. */
NUMKONG_DEVICE void nk_cross_widen_mxfp4_hopper_(nk_cross_scaled_shared_hopper_t *shared, unsigned step) {
    unsigned const side = threadIdx.x >> 7, row = threadIdx.x & 127;
    nk_f32_t const *scales = shared->scales[side][row];
    nk_cross_widened_store_e2m1x32_hopper_(shared->widened[side], row,
                                           nk_cross_staged_chunk_hopper_(shared->codes[side], row, step), scales[step],
                                           scales[step]);
}

/** Writes this thread's columns of output row @p row , at @p tile_row of the tile, from @p half of
 *  its @p accumulators : both bases and the tensor factors applied once, and exact sums where
 *  spreads leave the rebased window.
 *  A cut piece writes its partial dots into its @p slot instead, the exact ones over its blocks
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_row_mxfp4_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                      nk_cross_tile_arguments_t const *arguments,
                                                      nk_cross_scaled_factors_simt_t const *factors,
                                                      nk_cross_scaled_shared_hopper_t const *shared,
                                                      nk_fui32_t const accumulators[64], unsigned half,
                                                      unsigned tile_row, nk_size_t row, nk_size_t first_column,
                                                      nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block) {
    unsigned const quad = threadIdx.x & 3;
    nk_size_t column_begin, column_end;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
    nk_byte_t *output = slot ? slot + tile_row * nk_cross_tile_ampere_k * sizeof(nk_cross_wide_sum_t)
                             : (nk_byte_t *)arguments->c + row * arguments->c_stride;
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)output;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[column_tile * 4 + half * 2 + pair].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], 0, 0, factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(shared->spreads[0][tile_row],
                                                            shared->spreads[1][tile_column], 0);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp4_cuda_(
                    arguments->a + row * arguments->a_stride + first_block * 16,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 16,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_cuda_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            if (slot) partials[tile_column] = dot;
            else nk_cross_store_scaled_cuda_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
}

/** Walks @p piece of a MXFP4 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp4_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                        nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                        nk_cross_tile_arguments_t const *arguments,
                                                        nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                        nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        if (threadIdx.x < nk_cross_threads_ampere_k)
            nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column,
                                                 &piece, 4);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, first_slab * 4, 4);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(0);
        // This slab's codes and scales are in.
        __syncthreads();
#pragma unroll 4
        for (unsigned step = 0; step != 4; ++step) {
            nk_cross_widen_mxfp4_hopper_(shared, step);
            nk_fence_proxy_async_hopper_();
            __syncthreads();
            nk_cross_issue_slab_bf16_hopper_(accumulators, shared->widened[0]);
            nk_wgmma_wait_hopper_();
            nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
            // Every warpgroup is done reading the widened step before the next one rewrites it.
            __syncthreads();
        }
        nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, slab + 1, end_slab);
        nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, (slab + 1) * 4, 4);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp4_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                nk_cross_tile_arguments_t const *arguments) {
    // The 64-byte swizzle's zero base offset needs the widened step on a 512-byte boundary
    __shared__ __align__(1024) nk_cross_scaled_shared_hopper_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, group = lane >> 2;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t accumulators[64];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of every buffer retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp4_hopper_(&shared, metric, band, arguments, piece, accumulators, &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        // Without slabs the rebasing still needs a barrier before other threads' rows read it.
        __syncthreads();
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 4;
        nk_size_t const end_block = piece.end_slab * 4 < depth_blocks ? piece.end_slab * 4 : depth_blocks;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            nk_size_t const row = first_row + tile_row;
            if (row < arguments->rows_end)
                nk_cross_scaled_row_mxfp4_hopper_(metric, band, arguments, &factors, &shared, accumulators, half,
                                                  tile_row, row, first_column, slot, first_block, end_block);
        }
    }
}

#pragma endregion MXFP4 Tiles

#pragma region MXFP8E4M3 Tiles

/** Widens step @p step of the staged slab, 32 depths of this thread's staged row, A rows from the
 *  first 128 threads and B rows from the rest, times each block's rebased scale, into BF16. */
NUMKONG_DEVICE void nk_cross_widen_mxfp8e4m3_hopper_(nk_cross_scaled_shared_hopper_t *shared, unsigned step) {
    unsigned const side = threadIdx.x >> 7, row = threadIdx.x & 127;
    // The F16 decode is E4M3 times 2⁻⁸
    nk_f32_t const scale = shared->scales[side][row][step] * 256.0f;
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        uint4 const codes = nk_cross_staged_chunk_hopper_(shared->codes[side], row, step * 2 + half);
        nk_u32_t halves[8];
        nk_e4m3x4_to_f16x4_ampere_(codes.x, &halves[0], &halves[1]);
        nk_e4m3x4_to_f16x4_ampere_(codes.y, &halves[2], &halves[3]);
        nk_e4m3x4_to_f16x4_ampere_(codes.z, &halves[4], &halves[5]);
        nk_e4m3x4_to_f16x4_ampere_(codes.w, &halves[6], &halves[7]);
        nk_cross_widened_store_f16x16_hopper_(shared->widened[side], row, half, halves, scale);
    }
}

/** Writes this thread's columns of output row @p row , at @p tile_row of the tile, from @p half of
 *  its @p accumulators : both bases and the tensor factors applied once, and exact sums where
 *  spreads leave the rebased window.
 *  A cut piece writes its partial dots into its @p slot instead, the exact ones over its blocks
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_row_mxfp8e4m3_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments,
                                                          nk_cross_scaled_factors_simt_t const *factors,
                                                          nk_cross_scaled_shared_hopper_t const *shared,
                                                          nk_fui32_t const accumulators[64], unsigned half,
                                                          unsigned tile_row, nk_size_t row, nk_size_t first_column,
                                                          nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block) {
    unsigned const quad = threadIdx.x & 3;
    nk_size_t column_begin, column_end;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
    nk_byte_t *output = slot ? slot + tile_row * nk_cross_tile_ampere_k * sizeof(nk_cross_wide_sum_t)
                             : (nk_byte_t *)arguments->c + row * arguments->c_stride;
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)output;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[column_tile * 4 + half * 2 + pair].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], 0, 0, factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(shared->spreads[0][tile_row],
                                                            shared->spreads[1][tile_column], 0);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp8e4m3_cuda_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_cuda_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            if (slot) partials[tile_column] = dot;
            else nk_cross_store_scaled_cuda_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
}

/** Walks @p piece of a MXFP8E4M3 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e4m3_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                            nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                            nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        if (threadIdx.x < nk_cross_threads_ampere_k)
            nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column,
                                                 &piece, 2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, first_slab * 2, 2);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(0);
        // This slab's codes and scales are in.
        __syncthreads();
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step) {
            nk_cross_widen_mxfp8e4m3_hopper_(shared, step);
            nk_fence_proxy_async_hopper_();
            __syncthreads();
            nk_cross_issue_slab_bf16_hopper_(accumulators, shared->widened[0]);
            nk_wgmma_wait_hopper_();
            nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
            // Every warpgroup is done reading the widened step before the next one rewrites it.
            __syncthreads();
        }
        nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, slab + 1, end_slab);
        nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, (slab + 1) * 2, 2);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp8e4m3_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                    nk_cross_tile_arguments_t const *arguments) {
    // The 64-byte swizzle's zero base offset needs the widened step on a 512-byte boundary
    __shared__ __align__(1024) nk_cross_scaled_shared_hopper_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, group = lane >> 2;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t accumulators[64];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of every buffer retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp8e4m3_hopper_(&shared, metric, band, arguments, piece, accumulators,
                                                      &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        // Without slabs the rebasing still needs a barrier before other threads' rows read it.
        __syncthreads();
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            nk_size_t const row = first_row + tile_row;
            if (row < arguments->rows_end)
                nk_cross_scaled_row_mxfp8e4m3_hopper_(metric, band, arguments, &factors, &shared, accumulators, half,
                                                      tile_row, row, first_column, slot, first_block, end_block);
        }
    }
}

#pragma endregion MXFP8E4M3 Tiles

#pragma region MXFP6E2M3 Tiles

/** Widens step @p step of the staged slab, 32 depths of this thread's staged row, A rows from the
 *  first 128 threads and B rows from the rest, times each block's rebased scale, into BF16. */
NUMKONG_DEVICE void nk_cross_widen_mxfp6e2m3_hopper_(nk_cross_scaled_shared_hopper_t *shared, unsigned step) {
    unsigned const side = threadIdx.x >> 7, row = threadIdx.x & 127;
    // The F16 decode is E2M3 times 2⁻¹⁴
    nk_f32_t const scale = shared->scales[side][row][step] * 16384.0f;
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        uint4 const codes = nk_cross_staged_chunk_hopper_(shared->codes[side], row, step * 2 + half);
        nk_u32_t halves[8];
        nk_e2m3x4_to_f16x4_ampere_(codes.x, &halves[0], &halves[1]);
        nk_e2m3x4_to_f16x4_ampere_(codes.y, &halves[2], &halves[3]);
        nk_e2m3x4_to_f16x4_ampere_(codes.z, &halves[4], &halves[5]);
        nk_e2m3x4_to_f16x4_ampere_(codes.w, &halves[6], &halves[7]);
        nk_cross_widened_store_f16x16_hopper_(shared->widened[side], row, half, halves, scale);
    }
}

/** Writes this thread's columns of output row @p row , at @p tile_row of the tile, from @p half of
 *  its @p accumulators : both bases and the tensor factors applied once, and exact sums where
 *  spreads leave the rebased window.
 *  A cut piece writes its partial dots into its @p slot instead, the exact ones over its blocks
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_row_mxfp6e2m3_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments,
                                                          nk_cross_scaled_factors_simt_t const *factors,
                                                          nk_cross_scaled_shared_hopper_t const *shared,
                                                          nk_fui32_t const accumulators[64], unsigned half,
                                                          unsigned tile_row, nk_size_t row, nk_size_t first_column,
                                                          nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block) {
    unsigned const quad = threadIdx.x & 3;
    nk_size_t column_begin, column_end;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
    nk_byte_t *output = slot ? slot + tile_row * nk_cross_tile_ampere_k * sizeof(nk_cross_wide_sum_t)
                             : (nk_byte_t *)arguments->c + row * arguments->c_stride;
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)output;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[column_tile * 4 + half * 2 + pair].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], 0, 0, factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(shared->spreads[0][tile_row],
                                                            shared->spreads[1][tile_column], 0);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp6e2m3_cuda_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_cuda_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            if (slot) partials[tile_column] = dot;
            else nk_cross_store_scaled_cuda_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
}

/** Walks @p piece of a MXFP6E2M3 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e2m3_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                            nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                            nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        if (threadIdx.x < nk_cross_threads_ampere_k)
            nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column,
                                                 &piece, 2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, first_slab * 2, 2);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(0);
        // This slab's codes and scales are in.
        __syncthreads();
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step) {
            nk_cross_widen_mxfp6e2m3_hopper_(shared, step);
            nk_fence_proxy_async_hopper_();
            __syncthreads();
            nk_cross_issue_slab_bf16_hopper_(accumulators, shared->widened[0]);
            nk_wgmma_wait_hopper_();
            nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
            // Every warpgroup is done reading the widened step before the next one rewrites it.
            __syncthreads();
        }
        nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, slab + 1, end_slab);
        nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, (slab + 1) * 2, 2);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp6e2m3_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                    nk_cross_tile_arguments_t const *arguments) {
    // The 64-byte swizzle's zero base offset needs the widened step on a 512-byte boundary
    __shared__ __align__(1024) nk_cross_scaled_shared_hopper_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, group = lane >> 2;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t accumulators[64];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of every buffer retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp6e2m3_hopper_(&shared, metric, band, arguments, piece, accumulators,
                                                      &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        // Without slabs the rebasing still needs a barrier before other threads' rows read it.
        __syncthreads();
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            nk_size_t const row = first_row + tile_row;
            if (row < arguments->rows_end)
                nk_cross_scaled_row_mxfp6e2m3_hopper_(metric, band, arguments, &factors, &shared, accumulators, half,
                                                      tile_row, row, first_column, slot, first_block, end_block);
        }
    }
}

#pragma endregion MXFP6E2M3 Tiles

#pragma region MXFP6E3M2 Tiles

/** Widens step @p step of the staged slab, 32 depths of this thread's staged row, A rows from the
 *  first 128 threads and B rows from the rest, times each block's rebased scale, into BF16. */
NUMKONG_DEVICE void nk_cross_widen_mxfp6e3m2_hopper_(nk_cross_scaled_shared_hopper_t *shared, unsigned step) {
    unsigned const side = threadIdx.x >> 7, row = threadIdx.x & 127;
    // The F16 decode is E3M2 times 2⁻¹²
    nk_f32_t const scale = shared->scales[side][row][step] * 4096.0f;
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        uint4 const codes = nk_cross_staged_chunk_hopper_(shared->codes[side], row, step * 2 + half);
        nk_u32_t halves[8];
        nk_e3m2x4_to_f16x4_ampere_(codes.x, &halves[0], &halves[1]);
        nk_e3m2x4_to_f16x4_ampere_(codes.y, &halves[2], &halves[3]);
        nk_e3m2x4_to_f16x4_ampere_(codes.z, &halves[4], &halves[5]);
        nk_e3m2x4_to_f16x4_ampere_(codes.w, &halves[6], &halves[7]);
        nk_cross_widened_store_f16x16_hopper_(shared->widened[side], row, half, halves, scale);
    }
}

/** Writes this thread's columns of output row @p row , at @p tile_row of the tile, from @p half of
 *  its @p accumulators : both bases and the tensor factors applied once, and exact sums where
 *  spreads leave the rebased window.
 *  A cut piece writes its partial dots into its @p slot instead, the exact ones over its blocks
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_row_mxfp6e3m2_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments,
                                                          nk_cross_scaled_factors_simt_t const *factors,
                                                          nk_cross_scaled_shared_hopper_t const *shared,
                                                          nk_fui32_t const accumulators[64], unsigned half,
                                                          unsigned tile_row, nk_size_t row, nk_size_t first_column,
                                                          nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block) {
    unsigned const quad = threadIdx.x & 3;
    nk_size_t column_begin, column_end;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
    nk_byte_t *output = slot ? slot + tile_row * nk_cross_tile_ampere_k * sizeof(nk_cross_wide_sum_t)
                             : (nk_byte_t *)arguments->c + row * arguments->c_stride;
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)output;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[column_tile * 4 + half * 2 + pair].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], 0, 0, factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(shared->spreads[0][tile_row],
                                                            shared->spreads[1][tile_column], 0);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp6e3m2_cuda_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_cuda_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            if (slot) partials[tile_column] = dot;
            else nk_cross_store_scaled_cuda_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
}

/** Walks @p piece of a MXFP6E3M2 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp6e3m2_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                            nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                            nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        if (threadIdx.x < nk_cross_threads_ampere_k)
            nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column,
                                                 &piece, 2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, first_slab * 2, 2);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(0);
        // This slab's codes and scales are in.
        __syncthreads();
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step) {
            nk_cross_widen_mxfp6e3m2_hopper_(shared, step);
            nk_fence_proxy_async_hopper_();
            __syncthreads();
            nk_cross_issue_slab_bf16_hopper_(accumulators, shared->widened[0]);
            nk_wgmma_wait_hopper_();
            nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
            // Every warpgroup is done reading the widened step before the next one rewrites it.
            __syncthreads();
        }
        nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, slab + 1, end_slab);
        nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, (slab + 1) * 2, 2);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp6e3m2_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                    nk_cross_tile_arguments_t const *arguments) {
    // The 64-byte swizzle's zero base offset needs the widened step on a 512-byte boundary
    __shared__ __align__(1024) nk_cross_scaled_shared_hopper_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, group = lane >> 2;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t accumulators[64];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of every buffer retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp6e3m2_hopper_(&shared, metric, band, arguments, piece, accumulators,
                                                      &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        // Without slabs the rebasing still needs a barrier before other threads' rows read it.
        __syncthreads();
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            nk_size_t const row = first_row + tile_row;
            if (row < arguments->rows_end)
                nk_cross_scaled_row_mxfp6e3m2_hopper_(metric, band, arguments, &factors, &shared, accumulators, half,
                                                      tile_row, row, first_column, slot, first_block, end_block);
        }
    }
}

#pragma endregion MXFP6E3M2 Tiles

#pragma region MXFP8E5M2 Tiles

/** Widens step @p step of the staged slab, 32 depths of this thread's staged row, A rows from the
 *  first 128 threads and B rows from the rest, times each block's rebased scale, into BF16. */
NUMKONG_DEVICE void nk_cross_widen_mxfp8e5m2_hopper_(nk_cross_scaled_shared_hopper_t *shared, unsigned step) {
    unsigned const side = threadIdx.x >> 7, row = threadIdx.x & 127;
    nk_f32_t const scale = shared->scales[side][row][step];
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        uint4 const codes = nk_cross_staged_chunk_hopper_(shared->codes[side], row, step * 2 + half);
        nk_u32_t halves[8];
        nk_e5m2x4_to_f16x4_ampere_(codes.x, &halves[0], &halves[1]);
        nk_e5m2x4_to_f16x4_ampere_(codes.y, &halves[2], &halves[3]);
        nk_e5m2x4_to_f16x4_ampere_(codes.z, &halves[4], &halves[5]);
        nk_e5m2x4_to_f16x4_ampere_(codes.w, &halves[6], &halves[7]);
        nk_cross_widened_store_f16x16_hopper_(shared->widened[side], row, half, halves, scale);
    }
}

/** Writes this thread's columns of output row @p row , at @p tile_row of the tile, from @p half of
 *  its @p accumulators : both bases and the tensor factors applied once, and exact sums where
 *  spreads leave the rebased window.
 *  A cut piece writes its partial dots into its @p slot instead, the exact ones over its blocks
 *  @p first_block to @p end_block . */
NUMKONG_DEVICE void nk_cross_scaled_row_mxfp8e5m2_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                          nk_cross_tile_arguments_t const *arguments,
                                                          nk_cross_scaled_factors_simt_t const *factors,
                                                          nk_cross_scaled_shared_hopper_t const *shared,
                                                          nk_fui32_t const accumulators[64], unsigned half,
                                                          unsigned tile_row, nk_size_t row, nk_size_t first_column,
                                                          nk_byte_t *slot, nk_size_t first_block, nk_size_t end_block) {
    unsigned const quad = threadIdx.x & 3;
    nk_size_t column_begin, column_end;
    nk_diagonal_band_row_range_simt_(band, (nk_i64_t)row, arguments->column_count, &column_begin, &column_end);
    nk_byte_t *output = slot ? slot + tile_row * nk_cross_tile_ampere_k * sizeof(nk_cross_wide_sum_t)
                             : (nk_byte_t *)arguments->c + row * arguments->c_stride;
    nk_cross_wide_sum_t *partials = (nk_cross_wide_sum_t *)output;
#pragma unroll nk_cross_tile_ampere_k / 8
    for (unsigned column_tile = 0; column_tile != nk_cross_tile_ampere_k / 8; ++column_tile)
#pragma unroll 2
        for (unsigned pair = 0; pair != 2; ++pair) {
            unsigned const tile_column = column_tile * 8 + quad * 2 + pair;
            nk_size_t const column = first_column + tile_column;
            if (column < column_begin || column >= column_end) continue;
            nk_cross_wide_sum_t dot, a_sumsq, b_sumsq;
            nk_cross_scaled_wide_simt_(accumulators[column_tile * 4 + half * 2 + pair].f, shared->bases[0][tile_row],
                                       shared->bases[1][tile_column], 0, 0, factors, &dot, &a_sumsq, &b_sumsq);
            int const exact = nk_cross_scaled_exceeds_simt_(shared->spreads[0][tile_row],
                                                            shared->spreads[1][tile_column], 0);
            if (exact) {
                dot = nk_cross_scaled_exact_wide_mxfp8e5m2_cuda_(
                    arguments->a + row * arguments->a_stride + first_block * 32,
                    arguments->a_scales + row * arguments->a_scales_stride + first_block,
                    arguments->b + column * arguments->b_stride + first_block * 32,
                    arguments->b_scales + column * arguments->b_scales_stride + first_block,
                    (end_block - first_block) * 32, &a_sumsq, &b_sumsq);
                nk_cross_scaled_apply_factors_cuda_(factors, &dot, &a_sumsq, &b_sumsq);
            }
            if (slot) partials[tile_column] = dot;
            else nk_cross_store_scaled_cuda_(output, column, metric, dot, a_sumsq, b_sumsq);
        }
}

/** Walks @p piece of a MXFP8E5M2 tile into @p accumulators and the first row and column of
 *  @p position , clearing the accumulators and rebasing the tile's scales in @p shared when the
 *  piece opens its tile. @return Whether the piece lies inside @p band . */
NUMKONG_DEVICE int nk_cross_tile_mainloop_mxfp8e5m2_hopper_(nk_cross_scaled_shared_hopper_t *shared,
                                                            nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                            nk_cross_tile_arguments_t const *arguments,
                                                            nk_cross_piece_t piece, nk_fui32_t accumulators[64],
                                                            nk_cross_tile_position_t *position) {
    nk_size_t const first_row = piece.first_row, first_column = piece.first_column, blocks = arguments->depth / 32;
    position->first_row = first_row, position->first_column = first_column, position->output_scale = 1.0f,
    position->norm_scale = 1.0f;
    if (piece.opens) {
        nk_cross_accumulators_clear_hopper_(accumulators);
        if (threadIdx.x < nk_cross_threads_ampere_k)
            nk_cross_scaled_rebase_ue8m0_ampere_(shared->bases, shared->spreads, arguments, first_row, first_column,
                                                 &piece, 2);
    }
    nk_size_t const first_slab = piece.walk_first, end_slab = piece.walk_end;
    nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, first_slab, end_slab);
    nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, first_slab * 2, 2);
    for (nk_size_t slab = first_slab; slab < end_slab; ++slab) {
        nk_wait_async_ampere_(0);
        // This slab's codes and scales are in.
        __syncthreads();
#pragma unroll 2
        for (unsigned step = 0; step != 2; ++step) {
            nk_cross_widen_mxfp8e5m2_hopper_(shared, step);
            nk_fence_proxy_async_hopper_();
            __syncthreads();
            nk_cross_issue_slab_bf16_hopper_(accumulators, shared->widened[0]);
            nk_wgmma_wait_hopper_();
            nk_wgmma_fence_operands_hopper_(accumulators, 64, nk_cross_epilogue_f32_k);
            // Every warpgroup is done reading the widened step before the next one rewrites it.
            __syncthreads();
        }
        nk_cross_scaled_stage_codes_hopper_(shared, arguments, first_row, first_column, slab + 1, end_slab);
        nk_cross_scaled_stage_ue8m0_hopper_(shared, arguments, first_row, first_column, blocks, (slab + 1) * 2, 2);
    }
    return 1;
}

NUMKONG_DEVICE void nk_cross_tile_mxfp8e5m2_hopper_(nk_cross_metric_t metric, nk_diagonal_band_t band,
                                                    nk_cross_tile_arguments_t const *arguments) {
    // The 64-byte swizzle's zero base offset needs the widened step on a 512-byte boundary
    __shared__ __align__(1024) nk_cross_scaled_shared_hopper_t shared;
    nk_cross_scaled_factors_simt_t const factors = nk_cross_scaled_factors_cuda_(arguments);
    unsigned const lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, group = lane >> 2;
    unsigned const warpgroup_row = (threadIdx.x >> 7) * nk_cross_warpgroup_rows_hopper_k;
    nk_fui32_t accumulators[64];

    nk_cross_tile_position_t position = {0, 0, {0}, {0}, 0, 0};
    nk_cross_piece_t piece;
    for (nk_size_t step = 0; nk_cross_piece_simt_(band, arguments, blockIdx.x, gridDim.x, step, &piece); ++step) {
        // The previous tile's last reads of every buffer retire before this tile refills them.
        __syncthreads();
        if (!nk_cross_tile_mainloop_mxfp8e5m2_hopper_(&shared, metric, band, arguments, piece, accumulators,
                                                      &position) ||
            !piece.closes)
            continue;
        nk_size_t const first_row = position.first_row, first_column = position.first_column;
        // Without slabs the rebasing still needs a barrier before other threads' rows read it.
        __syncthreads();
        nk_byte_t *slot = nk_cross_piece_slot_simt_(
            arguments, &piece, blockIdx.x,
            nk_cross_slot_bytes_simt_(nk_cross_tile_ampere_k, nk_cross_tile_ampere_k, sizeof(nk_cross_wide_sum_t)));
        nk_size_t const depth_blocks = arguments->depth / 32, first_block = piece.first_slab * 2;
        nk_size_t const end_block = piece.end_slab * 2 < depth_blocks ? piece.end_slab * 2 : depth_blocks;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const tile_row = warpgroup_row + warp * 16 + half * 8 + group;
            nk_size_t const row = first_row + tile_row;
            if (row < arguments->rows_end)
                nk_cross_scaled_row_mxfp8e5m2_hopper_(metric, band, arguments, &factors, &shared, accumulators, half,
                                                      tile_row, row, first_column, slot, first_block, end_block);
        }
    }
}

#pragma endregion MXFP8E5M2 Tiles

#if NUMKONG_TARGET_HOPPER
#if NUMKONG_FAMILY_DOTS

#pragma region BF16

#if NUMKONG_DTYPE_BF16
/** Rescans the norms of a BF16 pack near F32's range, after the pack kernel wrote them. */
static __global__ void __launch_bounds__(nk_cross_pack_threads_cuda_k, 1)
    nk_dots_pack_bf16_hopper_finish_kernel_(nk_byte_t const *b, nk_size_t column_count, nk_size_t depth, nk_size_t,
                                            nk_size_t b_stride, nk_byte_t *b_packed, nk_size_t columns_begin,
                                            nk_size_t columns_end, nk_size_t depth_values_padded) {
    nk_cross_pack_finish_bf16_simt_(b, column_count, depth, b_stride, b_packed, columns_begin, columns_end,
                                    depth_values_padded);
}
nk_define_cross_pack_cuda_(bf16, hopper, bf16, bf16, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1,
                           (void const *)nk_dots_pack_bf16_hopper_finish_kernel_)
nk_define_cross_pack_transposed_simt_(bf16, hopper, /*depth_simd_dimensions=*/8,
                                      (void const *)nk_dots_pack_bf16_hopper_finish_kernel_, cuda)
nk_define_cross_cuda_(dot, bf16, hopper, bf16_hopper, bf16, bf16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion BF16

#pragma region F16

#if NUMKONG_DTYPE_F16
nk_define_cross_pack_cuda_(f16, hopper, f16, f16, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_pack_transposed_simt_(f16, hopper, /*depth_simd_dimensions=*/8, NUMKONG_NULL, cuda)
nk_define_cross_cuda_(dot, f16, hopper, f16_hopper, f16, f16, f32, /*depth_simd_dimensions=*/8,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion F16

#pragma region E5M2

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_cuda_(e5m2, hopper, e5m2, e5m2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e5m2, hopper, e5m2_hopper, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E5M2

#pragma region E4M3

#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_cuda_(e4m3, hopper, e4m3, e4m3, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e4m3, hopper, e4m3_hopper, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E4M3

#pragma region E3M2

#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_cuda_(e3m2, hopper, e3m2, e3m2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e3m2, hopper, e3m2_hopper, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E3M2

#pragma region E2M3

#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_cuda_(e2m3, hopper, e2m3, e2m3, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e2m3, hopper, e2m3_hopper, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion E2M3

#pragma region E2M1

#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_cuda_(e2m1, hopper, e2m1x2, e2m1x2, nk_load_b8_simt_, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, e2m1, hopper, e2m1_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion E2M1

#pragma region I8

#if NUMKONG_DTYPE_I8
nk_define_cross_pack_cuda_(i8, hopper, i8, i8, nk_load_b8_simt_, /*norm_value_type=*/u32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, i8, hopper, i8_hopper, i8, i8, i32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion I8

#pragma region I4

#if NUMKONG_DTYPE_I4
nk_define_cross_pack_cuda_(i4, hopper, i4x2, i4x2, nk_load_b8_simt_, /*norm_value_type=*/u32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, i4, hopper, i4_hopper, i4x2, i4x2, i32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion I4

#pragma region U8

#if NUMKONG_DTYPE_U8
nk_define_cross_pack_cuda_(u8, hopper, u8, u8, nk_load_b8_simt_, /*norm_value_type=*/u32,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, u8, hopper, u8_hopper, u8, u8, u32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion U8

#pragma region U4

#if NUMKONG_DTYPE_U4
nk_define_cross_pack_cuda_(u4, hopper, u4x2, u4x2, nk_load_b8_simt_, /*norm_value_type=*/u32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, u4, hopper, u4_hopper, u4x2, u4x2, u32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion U4

#pragma region NVFP4

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_size_simt_(nvfp4, hopper, e2m1x2, cross_wide_sum, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2)
nk_define_cross_packed_shape_cuda_(nvfp4, hopper)
nk_define_cross_pack_rows_cuda_(nvfp4, hopper, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_nvfp4_cuda_, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, nvfp4, hopper, nvfp4_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion NVFP4

#pragma region MXFP4

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_size_simt_(mxfp4, hopper, e2m1x2, cross_wide_sum, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2)
nk_define_cross_packed_shape_cuda_(mxfp4, hopper)
nk_define_cross_pack_rows_cuda_(mxfp4, hopper, e2m1x2, e2m1x2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp4_cuda_, /*depth_simd_dimensions=*/32,
                                /*dimensions_per_value=*/2, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp4, hopper, mxfp4_hopper, e2m1x2, e2m1x2, f32, /*depth_simd_dimensions=*/32,
                      /*dimensions_per_value=*/2)
#endif

#pragma endregion MXFP4

#pragma region MXFP8E4M3

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_size_simt_(mxfp8e4m3, hopper, e4m3, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp8e4m3, hopper)
nk_define_cross_pack_rows_cuda_(mxfp8e4m3, hopper, e4m3, e4m3, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp8e4m3_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp8e4m3, hopper, mxfp8e4m3_hopper, e4m3, e4m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP8E4M3

#pragma region MXFP6E2M3

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_size_simt_(mxfp6e2m3, hopper, e2m3, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp6e2m3, hopper)
nk_define_cross_pack_rows_cuda_(mxfp6e2m3, hopper, e2m3, e2m3, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp6e2m3_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp6e2m3, hopper, mxfp6e2m3_hopper, e2m3, e2m3, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP6E2M3

#pragma region MXFP6E3M2

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_size_simt_(mxfp6e3m2, hopper, e3m2, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp6e3m2, hopper)
nk_define_cross_pack_rows_cuda_(mxfp6e3m2, hopper, e3m2, e3m2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp6e3m2_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp6e3m2, hopper, mxfp6e3m2_hopper, e3m2, e3m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP6E3M2

#pragma region MXFP8E5M2

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_size_simt_(mxfp8e5m2, hopper, e5m2, cross_wide_sum, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1)
nk_define_cross_packed_shape_cuda_(mxfp8e5m2, hopper)
nk_define_cross_pack_rows_cuda_(mxfp8e5m2, hopper, e5m2, e5m2, nk_load_b8_simt_, cross_wide_sum,
                                nk_cross_scaled_pack_norm_mxfp8e5m2_cuda_, /*depth_simd_dimensions=*/16,
                                /*dimensions_per_value=*/1, NUMKONG_NULL)
nk_define_cross_cuda_(dot, mxfp8e5m2, hopper, mxfp8e5m2_hopper, e5m2, e5m2, f32, /*depth_simd_dimensions=*/16,
                      /*dimensions_per_value=*/1)
#endif

#pragma endregion MXFP8E5M2
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_HOPPER

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_HOPPER_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_DOTS_HOPPER_CUH
