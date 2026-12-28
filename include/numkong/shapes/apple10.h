/**
 *  @file include/numkong/shapes/apple10.h
 *  @author Ash Vardanian
 *  @date October 24, 2026
 *  @brief Chamfer, Hausdorff and superposed RMSD of F16 clouds for Apple GPUs of Metal family 10,
 *      launched from C.
 *
 *  @sa include/numkong/shapes.h
 *  @sa include/numkong/shapes/apple10.metal, the kernels this embeds
 *  @sa include/numkong/shapes/blackwell.cuh, the CUDA sibling
 *
 *  Every signature matches @c metal's, whose launcher and memory contract these reuse. The kernels
 *  travel as their own `.metal` source, embedded after `metal.metal`, whose pack readers and SVD
 *  they call, and compile on the device at first use under Metal 4.0, the first language version
 *  to offer the tensor operations they multiply with.
 */
#ifndef NUMKONG_SHAPES_APPLE10_H
#define NUMKONG_SHAPES_APPLE10_H

#if NUMKONG_ARCH_METAL_
#if NUMKONG_ARCH_METAL_APPLE10_
#include "numkong/shapes/metal.h" // `nk_shapes_launch_metal_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif

/** The MSL source of every kernel below, compiled once per device. */
static char const nk_shapes_source_apple10_[] = {
#embed "numkong/types.metal" suffix(, )
#embed "numkong/alignments/metal.metal" suffix(, )
#embed "numkong/shapes/metal.metal" suffix(, )
#embed "numkong/shapes/apple10.metal" suffix(, 0)
};

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

/** Frames per side of an RMSD tile, as the kernels stage them. */
enum { nk_rmsds_frames_apple10_k = 21 };

#if NUMKONG_TARGET_APPLE10
#if NUMKONG_FAMILY_SHAPES
#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_apple10(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_apple10(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    return nk_shapes_launch_metal_(nk_shapes_source_apple10_, "nk_chamfers_packed_f16_apple10_kernel_", NUMKONG_NULL,
                                   (rows_end - rows_begin) * columns, nk_shapes_packs_from_metal_(a_packed, rows_begin),
                                   b_packed, rows_end - rows_begin, columns,
                                   (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride), results_stride,
                                   rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points,
                                   column_points, *limit, NUMKONG_NULL, 0, 0, 0, stream);
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_apple10(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                         nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    return nk_shapes_launch_metal_(nk_shapes_source_apple10_, "nk_hausdorffs_packed_f16_apple10_kernel_", NUMKONG_NULL,
                                   (rows_end - rows_begin) * columns, nk_shapes_packs_from_metal_(a_packed, rows_begin),
                                   b_packed, rows_end - rows_begin, columns,
                                   (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride), results_stride,
                                   rotations ? rotations + rows_begin * columns * 9 : NUMKONG_NULL, row_points,
                                   column_points, *limit, NUMKONG_NULL, 0, 0, 0, stream);
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_apple10(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    nk_shapes_packed_host_t const *const a_side = (nk_shapes_packed_host_t const *)a_host;
    nk_shapes_packed_host_t const *const b_side = (nk_shapes_packed_host_t const *)b_host;
    nk_shapes_packs_t const a_packed = nk_shapes_packs_serial_(a_device);
    nk_shapes_packs_t const b_packed = nk_shapes_packs_serial_(b_device);
    nk_size_t const rows = (nk_size_t)a_side->clouds;
    nk_size_t const columns = (nk_size_t)b_side->clouds;
    nk_size_t const row_points = (nk_size_t)a_side->largest_points;
    nk_size_t const column_points = (nk_size_t)b_side->largest_points;
    if (rows_end > rows) rows_end = rows;
    if (rows_begin > rows_end) rows_begin = rows_end;
    if (rows_begin == rows_end || !columns) return nk_success_k;
    nk_size_t const tiles = nk_size_divide_round_up_(rows_end - rows_begin, nk_rmsds_frames_apple10_k) *
                            nk_size_divide_round_up_(columns, nk_rmsds_frames_apple10_k);
    return nk_shapes_launch_metal_(
        nk_shapes_source_apple10_, "nk_rmsds_packed_f16_apple10_kernel_", NUMKONG_NULL, tiles,
        nk_shapes_packs_from_metal_(a_packed, rows_begin), b_packed, rows_end - rows_begin, columns,
        (nk_f32_t *)nk_advance_bytes_(results, rows_begin * results_stride), results_stride, NUMKONG_NULL, row_points,
        column_points, NUMKONG_F32_INF, NUMKONG_NULL, 0, 0, 0, stream);
}
#endif
#endif // NUMKONG_FAMILY_SHAPES

#endif // NUMKONG_TARGET_APPLE10

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_ARCH_METAL_APPLE10_
#endif // NUMKONG_ARCH_METAL_
#endif // NUMKONG_SHAPES_APPLE10_H
