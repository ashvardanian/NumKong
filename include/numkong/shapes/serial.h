/**
 *  @file include/numkong/shapes/serial.h
 *  @author Ash Vardanian
 *  @date December 27, 2025
 *  @brief Many-to-many shape distances between 3D point clouds for SIMD-free CPUs.
 *
 *  @sa c/numkong/shapes.h
 *
 *  Capabilities without a pack of their own pack through the routine here. All solve exact
 *  transport through the one network simplex here, pricing the tiles it hands out in their own
 *  lanes: a northwest-corner tree rooted at the first row point, block pricing, and the leaving
 *  arc by Cunningham's rule, which keeps the tree strongly feasible, so degenerate pivots never
 *  cycle on any capability. Equal clouds take the assignment by successive shortest paths here
 *  instead, each capability relaxing the rows it hands out in its own lanes.
 */
#ifndef NUMKONG_SHAPES_SERIAL_H
#define NUMKONG_SHAPES_SERIAL_H

#include "numkong/types.h"             // `nk_u32_t`
#include "numkong/cast/serial.h"       // `nk_f16_to_f32_serial_`, `nk_f32_to_f16_serial_`
#include "numkong/scalar/serial.h"     // `nk_sqrt_f32_serial_`, `nk_rsqrt_f64_serial_`, `nk_f64_two_sum_serial_`
#include "numkong/alignments/serial.h" // `nk_svd3x3_f64_serial_`, `nk_warping_row_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Byte boundary every axis of a pack and every array of a transport workspace starts on, within a
 *  buffer on an @c nk_default_alignment_k boundary. */
enum { nk_shapes_alignment_k = 64 };

/** Header for @c f16 clouds, followed by the three axes in @c f16. */
typedef struct nk_shapes_packed_header_f32_t {

    /** Number of 3D points. */
    nk_u32_t points;

    /** Mean input point. */
    nk_f32_t centroid[3];

    /** Unit quaternion (x, y, z, w) of 𝑄, rotating centered inputs onto the principal axes. */
    nk_f32_t frame[4];

    /** What the rotated inputs were divided by: their RMS distance from the centroid, or 1. */
    nk_f32_t scale;

    /** Descending eigenvalues of the packed points' second moments. */
    nk_f32_t spreads[3];

    /** Largest packed point norm. */
    nk_f32_t max_radius;

    /** A quarter of the RMS radius a normalized pack divided by when it overflowed into an infinite
     *  @c scale , which unpacking restores through, or 0. */
    nk_f32_t quarter_scale;
} nk_shapes_packed_header_f32_t;

/** Header for @c f32 and @c f64 clouds, followed by the three axes in the input type. */
typedef struct nk_shapes_packed_header_f64_t {

    /** Number of 3D points. */
    nk_u64_t points;

    /** Mean input point. */
    nk_f64_t centroid[3];

    /** Unit quaternion (x, y, z, w) of 𝑄, rotating centered inputs onto the principal axes. */
    nk_f64_t frame[4];

    /** What the rotated inputs were divided by: their RMS distance from the centroid, or 1. */
    nk_f64_t scale;

    /** Descending eigenvalues of the packed points' second moments. */
    nk_f64_t spreads[3];

    /** Largest packed point norm. */
    nk_f64_t max_radius;

    /** A quarter of the RMS radius a normalized pack divided by when it overflowed into an infinite
     *  @c scale , which unpacking restores through, or 0. */
    nk_f64_t quarter_scale;
} nk_shapes_packed_header_f64_t;

/** The x array of a pack of @c f16 points, with the elements from each axis to the next. */
NUMKONG_INLINE nk_f16_t const *nk_shapes_packed_axes_f16_serial_(void const *packed, nk_size_t *axis_stride) {
    nk_size_t const points = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f32_t),
                                                                 nk_shapes_alignment_k);
    *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_f16_t), nk_shapes_alignment_k) / sizeof(nk_f16_t);
    return (nk_f16_t const *)nk_advance_bytes_const_(packed, header_bytes);
}

/** The x array of a pack of @c f32 points, with the elements from each axis to the next. */
NUMKONG_INLINE nk_f32_t const *nk_shapes_packed_axes_f32_serial_(void const *packed, nk_size_t *axis_stride) {
    nk_size_t const points = (nk_size_t)((nk_shapes_packed_header_f64_t const *)packed)->points;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f64_t),
                                                                 nk_shapes_alignment_k);
    *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_f32_t), nk_shapes_alignment_k) / sizeof(nk_f32_t);
    return (nk_f32_t const *)nk_advance_bytes_const_(packed, header_bytes);
}

/** The x array of a pack of @c f64 points, with the elements from each axis to the next. */
NUMKONG_INLINE nk_f64_t const *nk_shapes_packed_axes_f64_serial_(void const *packed, nk_size_t *axis_stride) {
    nk_size_t const points = (nk_size_t)((nk_shapes_packed_header_f64_t const *)packed)->points;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f64_t),
                                                                 nk_shapes_alignment_k);
    *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_f64_t), nk_shapes_alignment_k) / sizeof(nk_f64_t);
    return (nk_f64_t const *)nk_advance_bytes_const_(packed, header_bytes);
}

/** The host block of a pack, followed by the head its device block starts with: the byte offset of
 *  every cloud's pack from the device block, then the first point of every cloud and the total,
 *  then every cloud's pose, a copy of its pack's header. Host code reads it, and kernels read only
 *  the device block, which repeats the head and the poses before the packs. */
typedef struct nk_shapes_packed_host_t {

    /** Clouds of the pack, the rows or columns of every verb. */
    nk_u64_t clouds;

    /** Most points among them, which sizes workspaces and launches. */
    nk_u64_t largest_points;
} nk_shapes_packed_host_t;

/** Bytes of the head of a pack of @p clouds: their pack offsets, first points and the total. */
NUMKONG_INLINE nk_size_t nk_shapes_head_bytes_serial_(nk_size_t clouds) {
    return nk_size_round_up_to_multiple_(clouds * sizeof(nk_u64_t) + (clouds + 1) * sizeof(nk_u32_t),
                                         nk_default_alignment_k);
}

/** Bytes of the poses of @p clouds, one pack header of @p pose_bytes each. */
NUMKONG_INLINE nk_size_t nk_shapes_poses_bytes_serial_(nk_size_t clouds, nk_size_t pose_bytes) {
    return nk_size_round_up_to_multiple_(clouds * pose_bytes, nk_default_alignment_k);
}

/** The head a host block carries for its device block. */
NUMKONG_INLINE nk_byte_t *nk_shapes_host_head_serial_(void const *packed_host) {
    return (nk_byte_t *)packed_host +
           nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_host_t), nk_shapes_alignment_k);
}

/** The poses after a head of @p clouds, in a host block past its record and in a device block. */
NUMKONG_INLINE nk_byte_t *nk_shapes_head_poses_serial_(void const *head, nk_size_t clouds) {
    return (nk_byte_t *)head + nk_shapes_head_bytes_serial_(clouds);
}

/** The first points of every cloud a head holds, after their pack offsets. */
NUMKONG_INLINE nk_u32_t *nk_shapes_head_offsets_serial_(void const *head, nk_size_t clouds) {
    return (nk_u32_t *)nk_advance_bytes_const_(head, clouds * sizeof(nk_u64_t));
}

/** The clouds of a device block from cloud @c begin on, as kernels find them. */
typedef struct nk_shapes_packs_t {
    nk_byte_t const *device;
    nk_u64_t begin;
} nk_shapes_packs_t;

/** The pack of cloud @p index of @p packs. */
NUMKONG_INLINE void const *nk_shapes_pack_serial_(nk_shapes_packs_t packs, nk_size_t index) {
    nk_u64_t const *const pack_offsets = (nk_u64_t const *)packs.device;
    return packs.device + pack_offsets[packs.begin + index];
}

/** Every cloud of @p packed_device. */
NUMKONG_INLINE nk_shapes_packs_t nk_shapes_packs_serial_(void const *packed_device) {
    nk_shapes_packs_t packs;
    packs.device = (nk_byte_t const *)packed_device, packs.begin = 0;
    return packs;
}

/** The points of cloud @p index of @p packed_host. */
NUMKONG_INLINE nk_size_t nk_shapes_cloud_points_serial_(void const *packed_host, nk_size_t index) {
    nk_u32_t const *offsets = nk_shapes_head_offsets_serial_(
        nk_shapes_host_head_serial_(packed_host), (nk_size_t)((nk_shapes_packed_host_t const *)packed_host)->clouds);
    return offsets[index + 1] - offsets[index];
}

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

/*  Every product rounds before its sum, so each capability rounds in serial's order. NVCC's front
 *  end warns on both pragmas, and its device code rounds products by intrinsics anyway. */
#if defined(__clang__) && !defined(__NVCC__)
#pragma STDC FP_CONTRACT OFF // float_control is ignored on WebAssembly, LoongArch and GPUs
#elif defined(__GNUC__) && !defined(__NVCC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off) // MSVC keeps no stack for it, and off is its /fp:precise default
#endif

/* Size bias for release. Gated on NDEBUG so Debug builds keep -O0 for stepping. */
#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("s", on)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
#endif

/** A cloud's centroid and the 6 unique entries of its covariance in the order Jacobi takes them,
 *  xx, yx, yy, zx, zy and zz, returning the RMS distance from the centroid, or 0 when every point
 *  coincides, as the rounded centroid of coincident points still leaves a spread. Every product
 *  sits in a statement of its own, as Clang contracts only within one and GCC's ISO modes not at
 *  all, so the arithmetic rounds alike on machines with and without FMA units. */
NUMKONG_INLINE nk_f32_t nk_shapes_moments_f16_serial_(nk_f16_t const *points, nk_size_t count, nk_f32_t *centroid,
                                                      nk_f32_t *covariance) {
    nk_f32_t x, y, z, product, sum_x = 0, sum_y = 0, sum_z = 0, first[3];
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    nk_f16_to_f32_serial_(points + 0, &first[0]), nk_f16_to_f32_serial_(points + 1, &first[1]);
    nk_f16_to_f32_serial_(points + 2, &first[2]);
    int coincident = 1;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_f16_to_f32_serial_(points + index * 3 + 0, &x), nk_f16_to_f32_serial_(points + index * 3 + 1, &y);
        nk_f16_to_f32_serial_(points + index * 3 + 2, &z);
        sum_x += x, sum_y += y, sum_z += z;
        coincident &= x == first[0] && y == first[1] && z == first[2];
    }
    nk_f32_t const points_count = (nk_f32_t)count;
    centroid[0] = sum_x / points_count, centroid[1] = sum_y / points_count, centroid[2] = sum_z / points_count;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_f16_to_f32_serial_(points + index * 3 + 0, &x), nk_f16_to_f32_serial_(points + index * 3 + 1, &y);
        nk_f16_to_f32_serial_(points + index * 3 + 2, &z);
        x -= centroid[0], y -= centroid[1], z -= centroid[2];
        product = x * x, covariance[0] += product, product = y * x, covariance[1] += product;
        product = y * y, covariance[2] += product, product = z * x, covariance[3] += product;
        product = z * y, covariance[4] += product, product = z * z, covariance[5] += product;
    }
    for (int entry = 0; entry != 6; ++entry) covariance[entry] /= points_count;
    return coincident ? 0 : nk_sqrt_f32_serial_(covariance[0] + covariance[2] + covariance[5]);
}

/** @copydoc nk_shapes_moments_f16_serial_ */
NUMKONG_INLINE nk_f64_t nk_shapes_moments_f32_serial_(nk_f32_t const *points, nk_size_t count, nk_f64_t *centroid,
                                                      nk_f64_t *covariance) {
    nk_f64_t x, y, z, product, sum_x = 0, sum_y = 0, sum_z = 0;
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    nk_f64_t const first[3] = {points[0], points[1], points[2]};
    int coincident = 1;
    for (nk_size_t index = 0; index != count; ++index) {
        x = points[index * 3 + 0], y = points[index * 3 + 1], z = points[index * 3 + 2];
        sum_x += x, sum_y += y, sum_z += z;
        coincident &= x == first[0] && y == first[1] && z == first[2];
    }
    nk_f64_t const points_count = (nk_f64_t)count;
    centroid[0] = sum_x / points_count, centroid[1] = sum_y / points_count, centroid[2] = sum_z / points_count;
    for (nk_size_t index = 0; index != count; ++index) {
        x = points[index * 3 + 0], y = points[index * 3 + 1], z = points[index * 3 + 2];
        x -= centroid[0], y -= centroid[1], z -= centroid[2];
        product = x * x, covariance[0] += product, product = y * x, covariance[1] += product;
        product = y * y, covariance[2] += product, product = z * x, covariance[3] += product;
        product = z * y, covariance[4] += product, product = z * z, covariance[5] += product;
    }
    for (int entry = 0; entry != 6; ++entry) covariance[entry] /= points_count;
    return coincident ? 0 : nk_sqrt_f64_serial_(covariance[0] + covariance[2] + covariance[5]);
}

/** Whether @p x is finite, read from its exponent bits, which fast-math flags can't fold. */
NUMKONG_INLINE int nk_shapes_finite_f64_serial_(nk_f64_t x) {
    nk_u64_t bits;
    nk_copy_bytes_(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/** @copydoc nk_shapes_finite_f64_serial_ */
NUMKONG_INLINE int nk_shapes_finite_f32_serial_(nk_f32_t x) {
    nk_u32_t bits;
    nk_copy_bytes_(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

/** The moments of a cloud of @c f64 points, like the @c f32 ones with the centroid and the
 *  covariance summed by TwoSum and Dot2. Past 2²⁵⁰ Jacobi's products of squares would overflow, so
 *  such a cloud's covariance sums its centered points times the power of two that brings its
 *  largest coordinate to [1, 2), which keeps the frame it fixes, and so does its centroid when its
 *  plain sums overflow. */
NUMKONG_INLINE nk_f64_t nk_shapes_moments_f64_serial_(nk_f64_t const *points, nk_size_t count, nk_f64_t *centroid,
                                                      nk_f64_t *covariance) {
    nk_f64_t x, y, z, sums[3] = {0, 0, 0}, sum_compensations[3] = {0, 0, 0}, largest = 0;
    nk_f64_t compensations[6] = {0, 0, 0, 0, 0, 0};
    centroid[0] = 0, centroid[1] = 0, centroid[2] = 0;
    for (int entry = 0; entry != 6; ++entry) covariance[entry] = 0;
    if (!count) return 0;
    int coincident = 1;
    for (nk_size_t index = 0; index != count; ++index) {
        // A Dot2 step by one is a TwoSum
        for (int axis = 0; axis != 3; ++axis) {
            nk_dot2_f64_serial_(&sums[axis], &sum_compensations[axis], points[index * 3 + axis], 1);
            nk_f64_t const magnitude = nk_f64_abs_(points[index * 3 + axis]);
            largest = magnitude > largest ? magnitude : largest;
        }
        coincident &= points[index * 3 + 0] == points[0] && points[index * 3 + 1] == points[1] &&
                      points[index * 3 + 2] == points[2];
    }
    nk_fui64_t prescale, magnitude;
    prescale.f = 1, magnitude.f = largest;
    // The top binade takes 2⁻¹⁰²², the least normal power, which brings it to [2, 4) instead
    nk_u64_t const exponent = magnitude.u >> 52;
    if (largest > 0x1p250 && exponent < 2047) prescale.u = (exponent == 2046 ? 1ull : 2046ull - exponent) << 52;
    // Sums past the range of f64, or Dot2 splits overflowing near it, restart over the coordinates
    // times the prescale
    int overflowed = 0;
    for (int axis = 0; axis != 3; ++axis)
        overflowed |= !nk_shapes_finite_f64_serial_(sums[axis]) ||
                      !nk_shapes_finite_f64_serial_(sum_compensations[axis]);
    if (overflowed && nk_shapes_finite_f64_serial_(largest)) {
        for (int axis = 0; axis != 3; ++axis) sums[axis] = 0, sum_compensations[axis] = 0;
        for (nk_size_t index = 0; index != count * 3; ++index)
            nk_dot2_f64_serial_(&sums[index % 3], &sum_compensations[index % 3], points[index] * prescale.f, 1);
    }
    nk_f64_t const points_count = (nk_f64_t)count, unscale = overflowed ? prescale.f : 1;
    for (int axis = 0; axis != 3; ++axis)
        centroid[axis] = (sums[axis] + sum_compensations[axis]) / points_count / unscale;
    for (nk_size_t index = 0; index != count; ++index) {
        x = points[index * 3 + 0] * prescale.f - centroid[0] * prescale.f;
        y = points[index * 3 + 1] * prescale.f - centroid[1] * prescale.f;
        z = points[index * 3 + 2] * prescale.f - centroid[2] * prescale.f;
        nk_dot2_f64_serial_(&covariance[0], &compensations[0], x, x);
        nk_dot2_f64_serial_(&covariance[1], &compensations[1], y, x);
        nk_dot2_f64_serial_(&covariance[2], &compensations[2], y, y);
        nk_dot2_f64_serial_(&covariance[3], &compensations[3], z, x);
        nk_dot2_f64_serial_(&covariance[4], &compensations[4], z, y);
        nk_dot2_f64_serial_(&covariance[5], &compensations[5], z, z);
    }
    for (int entry = 0; entry != 6; ++entry)
        covariance[entry] = (covariance[entry] + compensations[entry]) / points_count;
    return coincident ? 0 : nk_sqrt_f64_serial_(covariance[0] + covariance[2] + covariance[5]) / prescale.f;
}

/** The 6 unique second moments of a pack's stored points in the order Jacobi takes them, xx, yx,
 *  yy, zx, zy and zz, each divided by the count, returning the largest squared norm. */
NUMKONG_INLINE nk_f32_t nk_shapes_packed_moments_f16_serial_(nk_f16_t const *packed_x, nk_size_t axis_stride,
                                                             nk_size_t count, nk_f32_t *moments) {
    nk_f32_t x, y, z, product, max_norm_squared = 0;
    for (int entry = 0; entry != 6; ++entry) moments[entry] = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_f16_to_f32_serial_(packed_x + index, &x), nk_f16_to_f32_serial_(packed_x + axis_stride + index, &y);
        nk_f16_to_f32_serial_(packed_x + 2 * axis_stride + index, &z);
        nk_f32_t const xx = x * x, yy = y * y, zz = z * z, norm_squared = xx + yy + zz;
        moments[0] += xx, moments[2] += yy, moments[5] += zz;
        product = y * x, moments[1] += product, product = z * x, moments[3] += product;
        product = z * y, moments[4] += product;
        max_norm_squared = norm_squared > max_norm_squared ? norm_squared : max_norm_squared;
    }
    for (int entry = 0; entry != 6; ++entry) moments[entry] /= (nk_f32_t)count;
    return max_norm_squared;
}

/** @copydoc nk_shapes_packed_moments_f16_serial_ */
NUMKONG_INLINE nk_f64_t nk_shapes_packed_moments_f32_serial_(nk_f32_t const *packed_x, nk_size_t axis_stride,
                                                             nk_size_t count, nk_f64_t *moments) {
    nk_f64_t x, y, z, product, max_norm_squared = 0;
    for (int entry = 0; entry != 6; ++entry) moments[entry] = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        x = packed_x[index], y = packed_x[axis_stride + index], z = packed_x[2 * axis_stride + index];
        nk_f64_t const xx = x * x, yy = y * y, zz = z * z, norm_squared = xx + yy + zz;
        moments[0] += xx, moments[2] += yy, moments[5] += zz;
        product = y * x, moments[1] += product, product = z * x, moments[3] += product;
        product = z * y, moments[4] += product;
        max_norm_squared = norm_squared > max_norm_squared ? norm_squared : max_norm_squared;
    }
    for (int entry = 0; entry != 6; ++entry) moments[entry] /= (nk_f64_t)count;
    return max_norm_squared;
}

/** The second moments of a pack of @c f64 points, like the @c f32 ones summed by Dot2. */
NUMKONG_INLINE nk_f64_t nk_shapes_packed_moments_f64_serial_(nk_f64_t const *packed_x, nk_size_t axis_stride,
                                                             nk_size_t count, nk_f64_t *moments) {
    nk_f64_t compensations[6] = {0, 0, 0, 0, 0, 0}, max_norm_squared = 0;
    for (int entry = 0; entry != 6; ++entry) moments[entry] = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_f64_t const x = packed_x[index], y = packed_x[axis_stride + index], z = packed_x[2 * axis_stride + index];
        nk_f64_t const xx = x * x, yy = y * y, zz = z * z, norm_squared = xx + yy + zz;
        nk_dot2_f64_serial_(&moments[0], &compensations[0], x, x);
        nk_dot2_f64_serial_(&moments[1], &compensations[1], y, x);
        nk_dot2_f64_serial_(&moments[2], &compensations[2], y, y);
        nk_dot2_f64_serial_(&moments[3], &compensations[3], z, x);
        nk_dot2_f64_serial_(&moments[4], &compensations[4], z, y);
        nk_dot2_f64_serial_(&moments[5], &compensations[5], z, z);
        max_norm_squared = norm_squared > max_norm_squared ? norm_squared : max_norm_squared;
    }
    for (int entry = 0; entry != 6; ++entry) moments[entry] = (moments[entry] + compensations[entry]) / (nk_f64_t)count;
    return max_norm_squared;
}

/** Sorts the eigenvectors of a Jacobi @p quaternion by the diagonal of @p spreads into @p basis
 *  rows, reporting neighboring eigenvalues within @p tie_tolerance . Tied eigenvalues leave their
 *  eigenvectors to rounding, so the caller settles them by higher moments: rows a and b span the
 *  tied plane and c the third axis, in a proper order. */
NUMKONG_INLINE void nk_shapes_sorted_basis_f32_serial_(nk_f32_t const *spreads, nk_f32_t const *quaternion,
                                                       nk_f32_t tie_tolerance, nk_f32_t *basis, int *upper_tied,
                                                       int *lower_tied) {
    nk_f32_t axes[9];
    nk_quaternion_to_mat3x3_f32_serial_(quaternion, axes);
    nk_f32_t eigenvalue_0 = spreads[0], eigenvalue_1 = spreads[2], eigenvalue_2 = spreads[5];
    /* Each swap moves one eigenvector and negates the other, so the axes stay a rotation */
    int should_swap = eigenvalue_0 < eigenvalue_1;
    for (int row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f32_serial_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 1]);
    nk_cond_swap_f32_serial_(should_swap, &eigenvalue_0, &eigenvalue_1);
    should_swap = eigenvalue_0 < eigenvalue_2;
    for (int row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f32_serial_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 2]);
    nk_cond_swap_f32_serial_(should_swap, &eigenvalue_0, &eigenvalue_2);
    should_swap = eigenvalue_1 < eigenvalue_2;
    for (int row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f32_serial_(should_swap, &axes[row * 3 + 1], &axes[row * 3 + 2]);
    nk_cond_swap_f32_serial_(should_swap, &eigenvalue_1, &eigenvalue_2);
    nk_f32_t const tie = tie_tolerance * eigenvalue_0;
    *upper_tied = eigenvalue_0 - eigenvalue_1 <= tie, *lower_tied = eigenvalue_1 - eigenvalue_2 <= tie;
    int const first = *upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) basis[row * 3 + cell] = axes[cell * 3 + (first + row) % 3];
}

/** The frame 𝑄 of one cloud with its matrix @p axes , from the @p basis of
 *  @ref nk_shapes_sorted_basis_f32_serial_ after any settling. */
NUMKONG_INLINE void nk_shapes_frame_f32_serial_(nk_f32_t const *basis, int upper_tied, nk_f32_t *frame,
                                                nk_f32_t *axes) {
    int const first = upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) axes[cell * 3 + (first + row) % 3] = basis[row * 3 + cell];
    /* Shepperd's method divides by the largest of 4w², 4x², 4y² and 4z² */
    nk_f32_t const trace = axes[0] + axes[4] + axes[8];
    nk_f32_t quaternion[4], divisor;
    if (trace > 0) {
        divisor = 2 * nk_sqrt_f32_serial_(trace + 1);
        quaternion[0] = (axes[7] - axes[5]) / divisor, quaternion[1] = (axes[2] - axes[6]) / divisor;
        quaternion[2] = (axes[3] - axes[1]) / divisor, quaternion[3] = divisor / 4;
    }
    else if (axes[0] > axes[4] && axes[0] > axes[8]) {
        divisor = 2 * nk_sqrt_f32_serial_(1 + axes[0] - axes[4] - axes[8]);
        quaternion[0] = divisor / 4, quaternion[1] = (axes[1] + axes[3]) / divisor;
        quaternion[2] = (axes[2] + axes[6]) / divisor, quaternion[3] = (axes[7] - axes[5]) / divisor;
    }
    else if (axes[4] > axes[8]) {
        divisor = 2 * nk_sqrt_f32_serial_(1 + axes[4] - axes[0] - axes[8]);
        quaternion[0] = (axes[1] + axes[3]) / divisor, quaternion[1] = divisor / 4;
        quaternion[2] = (axes[5] + axes[7]) / divisor, quaternion[3] = (axes[2] - axes[6]) / divisor;
    }
    else {
        divisor = 2 * nk_sqrt_f32_serial_(1 + axes[8] - axes[0] - axes[4]);
        quaternion[0] = (axes[2] + axes[6]) / divisor, quaternion[1] = (axes[5] + axes[7]) / divisor;
        quaternion[2] = divisor / 4, quaternion[3] = (axes[3] - axes[1]) / divisor;
    }
    nk_f32_t const inverse_norm = nk_rsqrt_f32_serial_(
        nk_sum_two_products_f32_serial_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_serial_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    /* The header holds the frame 𝑄 = Vᵀ, whose quaternion is the conjugate of V's */
    frame[0] = -quaternion[0] * inverse_norm, frame[1] = -quaternion[1] * inverse_norm;
    frame[2] = -quaternion[2] * inverse_norm, frame[3] = quaternion[3] * inverse_norm;
    nk_quaternion_to_mat3x3_f32_serial_(frame, axes);
}

/** Closes a pack's header from the Jacobi diagonal of its stored points' @p moments and from
 *  @p max_radius , their largest norm. */
NUMKONG_INLINE void nk_shapes_close_pack_f32_serial_(nk_shapes_packed_header_f32_t *header, nk_size_t count,
                                                     nk_f32_t const *centroid, nk_f32_t *moments, nk_f32_t max_radius) {
    nk_cond_swap_f32_serial_(moments[0] < moments[2], &moments[0], &moments[2]);
    nk_cond_swap_f32_serial_(moments[0] < moments[5], &moments[0], &moments[5]);
    nk_cond_swap_f32_serial_(moments[2] < moments[5], &moments[2], &moments[5]);
    header->points = (nk_u32_t)count;
    header->centroid[0] = centroid[0], header->centroid[1] = centroid[1], header->centroid[2] = centroid[2];
    header->spreads[0] = moments[0], header->spreads[1] = moments[2], header->spreads[2] = moments[5];
    // A non-finite stored point leaves the spreads non-finite, and the largest radius NaN
    header->max_radius = nk_shapes_finite_f32_serial_(moments[0] + moments[2] + moments[5]) ? max_radius
                                                                                            : nk_f32_nan_();
}

/** Sorts the eigenvectors of a Jacobi @p quaternion by the diagonal of @p spreads into @p basis
 *  rows, reporting neighboring eigenvalues within @p tie_tolerance . Tied eigenvalues leave their
 *  eigenvectors to rounding, so the caller settles them by higher moments: rows a and b span the
 *  tied plane and c the third axis, in a proper order. */
NUMKONG_INLINE void nk_shapes_sorted_basis_f64_serial_(nk_f64_t const *spreads, nk_f64_t const *quaternion,
                                                       nk_f64_t tie_tolerance, nk_f64_t *basis, int *upper_tied,
                                                       int *lower_tied) {
    nk_f64_t axes[9];
    nk_quaternion_to_mat3x3_f64_serial_(quaternion, axes);
    nk_f64_t eigenvalue_0 = spreads[0], eigenvalue_1 = spreads[2], eigenvalue_2 = spreads[5];
    /* Each swap moves one eigenvector and negates the other, so the axes stay a rotation */
    int should_swap = eigenvalue_0 < eigenvalue_1;
    for (int row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f64_serial_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 1]);
    nk_cond_swap_f64_serial_(should_swap, &eigenvalue_0, &eigenvalue_1);
    should_swap = eigenvalue_0 < eigenvalue_2;
    for (int row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f64_serial_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 2]);
    nk_cond_swap_f64_serial_(should_swap, &eigenvalue_0, &eigenvalue_2);
    should_swap = eigenvalue_1 < eigenvalue_2;
    for (int row = 0; row != 3; ++row)
        nk_conditional_negating_swap_f64_serial_(should_swap, &axes[row * 3 + 1], &axes[row * 3 + 2]);
    nk_cond_swap_f64_serial_(should_swap, &eigenvalue_1, &eigenvalue_2);
    nk_f64_t const tie = tie_tolerance * eigenvalue_0;
    *upper_tied = eigenvalue_0 - eigenvalue_1 <= tie, *lower_tied = eigenvalue_1 - eigenvalue_2 <= tie;
    int const first = *upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) basis[row * 3 + cell] = axes[cell * 3 + (first + row) % 3];
}

/** The frame 𝑄 of one cloud with its matrix @p axes , from the @p basis of
 *  @ref nk_shapes_sorted_basis_f64_serial_ after any settling. */
NUMKONG_INLINE void nk_shapes_frame_f64_serial_(nk_f64_t const *basis, int upper_tied, nk_f64_t *frame,
                                                nk_f64_t *axes) {
    int const first = upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) axes[cell * 3 + (first + row) % 3] = basis[row * 3 + cell];
    /* Shepperd's method divides by the largest of 4w², 4x², 4y² and 4z² */
    nk_f64_t const trace = axes[0] + axes[4] + axes[8];
    nk_f64_t quaternion[4], divisor;
    if (trace > 0) {
        divisor = 2 * nk_sqrt_f64_serial_(trace + 1);
        quaternion[0] = (axes[7] - axes[5]) / divisor, quaternion[1] = (axes[2] - axes[6]) / divisor;
        quaternion[2] = (axes[3] - axes[1]) / divisor, quaternion[3] = divisor / 4;
    }
    else if (axes[0] > axes[4] && axes[0] > axes[8]) {
        divisor = 2 * nk_sqrt_f64_serial_(1 + axes[0] - axes[4] - axes[8]);
        quaternion[0] = divisor / 4, quaternion[1] = (axes[1] + axes[3]) / divisor;
        quaternion[2] = (axes[2] + axes[6]) / divisor, quaternion[3] = (axes[7] - axes[5]) / divisor;
    }
    else if (axes[4] > axes[8]) {
        divisor = 2 * nk_sqrt_f64_serial_(1 + axes[4] - axes[0] - axes[8]);
        quaternion[0] = (axes[1] + axes[3]) / divisor, quaternion[1] = divisor / 4;
        quaternion[2] = (axes[5] + axes[7]) / divisor, quaternion[3] = (axes[2] - axes[6]) / divisor;
    }
    else {
        divisor = 2 * nk_sqrt_f64_serial_(1 + axes[8] - axes[0] - axes[4]);
        quaternion[0] = (axes[2] + axes[6]) / divisor, quaternion[1] = (axes[5] + axes[7]) / divisor;
        quaternion[2] = divisor / 4, quaternion[3] = (axes[3] - axes[1]) / divisor;
    }
    nk_f64_t const inverse_norm = nk_rsqrt_f64_serial_(
        nk_sum_two_products_f64_serial_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f64_serial_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    /* The header holds the frame 𝑄 = Vᵀ, whose quaternion is the conjugate of V's */
    frame[0] = -quaternion[0] * inverse_norm, frame[1] = -quaternion[1] * inverse_norm;
    frame[2] = -quaternion[2] * inverse_norm, frame[3] = quaternion[3] * inverse_norm;
    nk_quaternion_to_mat3x3_f64_serial_(frame, axes);
}

/** Closes a pack's header from the Jacobi diagonal of its stored points' @p moments and from
 *  @p max_radius , their largest norm. */
NUMKONG_INLINE void nk_shapes_close_pack_f64_serial_(nk_shapes_packed_header_f64_t *header, nk_size_t count,
                                                     nk_f64_t const *centroid, nk_f64_t *moments, nk_f64_t max_radius) {
    nk_cond_swap_f64_serial_(moments[0] < moments[2], &moments[0], &moments[2]);
    nk_cond_swap_f64_serial_(moments[0] < moments[5], &moments[0], &moments[5]);
    nk_cond_swap_f64_serial_(moments[2] < moments[5], &moments[2], &moments[5]);
    header->points = (nk_u64_t)count;
    header->centroid[0] = centroid[0], header->centroid[1] = centroid[1], header->centroid[2] = centroid[2];
    header->spreads[0] = moments[0], header->spreads[1] = moments[2], header->spreads[2] = moments[5];
    // A non-finite stored point leaves the spreads non-finite, and the largest radius NaN
    header->max_radius = nk_shapes_finite_f64_serial_(moments[0] + moments[2] + moments[5]) ? max_radius
                                                                                            : nk_f64_nan_();
}

/** Whether two packs hold only finite points, as their largest radii tell. Otherwise writes NaN to
 *  @p result and, unless null, to the 9 entries of @p rotation , as a non-finite coordinate
 *  propagates through every kind. */
NUMKONG_INLINE int nk_shapes_packs_finite_f32_serial_(void const *row_packed, void const *column_packed,
                                                      nk_f32_t *result, nk_f32_t *rotation) {
    nk_f32_t const row_radius = ((nk_shapes_packed_header_f32_t const *)row_packed)->max_radius;
    nk_f32_t const column_radius = ((nk_shapes_packed_header_f32_t const *)column_packed)->max_radius;
    if (nk_shapes_finite_f32_serial_(row_radius) & nk_shapes_finite_f32_serial_(column_radius)) return 1;
    *result = nk_f32_nan_();
    if (rotation)
        for (int cell = 0; cell != 9; ++cell) rotation[cell] = nk_f32_nan_();
    return 0;
}

/** @copydoc nk_shapes_packs_finite_f32_serial_ */
NUMKONG_INLINE int nk_shapes_packs_finite_f64_serial_(void const *row_packed, void const *column_packed,
                                                      nk_f64_t *result, nk_f32_t *rotation) {
    nk_f64_t const row_radius = ((nk_shapes_packed_header_f64_t const *)row_packed)->max_radius;
    nk_f64_t const column_radius = ((nk_shapes_packed_header_f64_t const *)column_packed)->max_radius;
    if (nk_shapes_finite_f64_serial_(row_radius) & nk_shapes_finite_f64_serial_(column_radius)) return 1;
    *result = nk_f64_nan_();
    if (rotation)
        for (int cell = 0; cell != 9; ++cell) rotation[cell] = nk_f32_nan_();
    return 0;
}

/** The unit of a pack's points, which its distances multiply them by: the scale of a plain pack
 *  that divided them by a power of two past 1 to keep them and their squares finite, or 1, as
 *  @c nk_shapes_pack_normalized_f64_best keeps normalized scales off such powers. */
NUMKONG_INLINE nk_f32_t nk_shapes_unit_f32_serial_(void const *packed) {
    nk_fui32_t bits;
    bits.f = ((nk_shapes_packed_header_f32_t const *)packed)->scale;
    return bits.u > 0x3F800000u && bits.u < 0x7F800000u && !(bits.u & 0x007FFFFFu) ? bits.f : 1;
}

/** @copydoc nk_shapes_unit_f32_serial_ */
NUMKONG_INLINE nk_f64_t nk_shapes_unit_f64_serial_(void const *packed) {
    nk_fui64_t bits;
    bits.f = ((nk_shapes_packed_header_f64_t const *)packed)->scale;
    return bits.u > 0x3FF0000000000000ull && bits.u < 0x7FF0000000000000ull && !(bits.u & 0x000FFFFFFFFFFFFFull)
               ? bits.f
               : 1;
}

/** The unit two packs' distances share, the larger of their own, with what each pack's points
 *  multiply by onto it in @p factors , row first: powers of two, all 1 for in-range clouds. */
NUMKONG_INLINE nk_f32_t nk_shapes_pair_unit_f32_serial_(void const *row_packed, void const *column_packed,
                                                        nk_f32_t *factors) {
    nk_f32_t const row_unit = nk_shapes_unit_f32_serial_(row_packed);
    nk_f32_t const column_unit = nk_shapes_unit_f32_serial_(column_packed);
    nk_f32_t const unit = row_unit > column_unit ? row_unit : column_unit;
    factors[0] = row_unit / unit, factors[1] = column_unit / unit;
    return unit;
}

/** @copydoc nk_shapes_pair_unit_f32_serial_ */
NUMKONG_INLINE nk_f64_t nk_shapes_pair_unit_f64_serial_(void const *row_packed, void const *column_packed,
                                                        nk_f64_t *factors) {
    nk_f64_t const row_unit = nk_shapes_unit_f64_serial_(row_packed);
    nk_f64_t const column_unit = nk_shapes_unit_f64_serial_(column_packed);
    nk_f64_t const unit = row_unit > column_unit ? row_unit : column_unit;
    factors[0] = row_unit / unit, factors[1] = column_unit / unit;
    return unit;
}

/** What a normalized pack divides by, from the RMS @p radius , as
 *  @c nk_shapes_pack_normalized_f64_best documents it. */
NUMKONG_INLINE nk_f32_t nk_shapes_normalized_scale_f32_serial_(nk_f32_t radius) {
    nk_fui32_t bits;
    bits.f = radius;
    if (bits.u > 0x3F800000u && bits.u < 0x7F800000u && !(bits.u & 0x007FFFFFu)) ++bits.u;
    return bits.u - 1 < 0x7F800000u ? bits.f : 1;
}

/** @copydoc nk_shapes_normalized_scale_f32_serial_ */
NUMKONG_INLINE nk_f64_t nk_shapes_normalized_scale_f64_serial_(nk_f64_t radius) {
    nk_fui64_t bits;
    bits.f = radius;
    if (bits.u > 0x3FF0000000000000ull && bits.u < 0x7FF0000000000000ull && !(bits.u & 0x000FFFFFFFFFFFFFull)) ++bits.u;
    return bits.u - 1 < 0x7FF0000000000000ull ? bits.f : 1;
}

/** What a plain pack of @c f16 points divides them by: 1, unless packing them by 1 stored an
 *  overflowed point while their @p centroid stayed finite. Then the least power of two that brings
 *  their largest centered norm under 65408, so every rotated point rounds into @c f16. */
NUMKONG_INLINE nk_f32_t nk_shapes_safe_scale_f16_serial_(nk_f16_t const *points, nk_size_t count,
                                                         nk_f32_t const *centroid, void const *packed) {
    nk_f32_t const max_radius = ((nk_shapes_packed_header_f32_t const *)packed)->max_radius;
    if (nk_shapes_finite_f32_serial_(max_radius) ||
        !nk_shapes_finite_f32_serial_(centroid[0] + centroid[1] + centroid[2]))
        return 1;
    nk_f32_t centered[3], largest = 0, scale = 1;
    for (nk_size_t index = 0; index != count; ++index) {
        for (int axis = 0; axis != 3; ++axis)
            nk_f16_to_f32_serial_(points + index * 3 + axis, &centered[axis]), centered[axis] -= centroid[axis];
        nk_f32_t const norm_squared = nk_sum_three_squares_f32_serial_(centered[0], centered[1], centered[2]);
        largest = norm_squared > largest ? norm_squared : largest;
    }
    while (nk_sqrt_f32_serial_(largest) > 0x1.ffp15f * scale) scale *= 2;
    return scale;
}

/** What a plain pack of @c f32 points divides them by, as @ref nk_shapes_safe_scale_f16_serial_
 *  picks it, bringing their largest centered norm under 0x1.ffp127. */
NUMKONG_INLINE nk_f64_t nk_shapes_safe_scale_f32_serial_(nk_f32_t const *points, nk_size_t count,
                                                         nk_f64_t const *centroid, void const *packed) {
    nk_f64_t const max_radius = ((nk_shapes_packed_header_f64_t const *)packed)->max_radius;
    if (nk_shapes_finite_f64_serial_(max_radius) ||
        !nk_shapes_finite_f64_serial_(centroid[0] + centroid[1] + centroid[2]))
        return 1;
    nk_f64_t centered[3], largest = 0, scale = 1;
    for (nk_size_t index = 0; index != count; ++index) {
        for (int axis = 0; axis != 3; ++axis) centered[axis] = points[index * 3 + axis] - centroid[axis];
        nk_f64_t const norm_squared = nk_sum_three_squares_f64_serial_(centered[0], centered[1], centered[2]);
        largest = norm_squared > largest ? norm_squared : largest;
    }
    while (nk_sqrt_f64_serial_(largest) > 0x1.ffp127 * scale) scale *= 2;
    return scale;
}

/** What a plain pack of @c f64 points divides them by: 1, unless packing them by 1 left a largest
 *  radius past 2¹⁰⁰, where sums of squares could overflow, while their @p centroid stayed finite,
 *  as their RMS radius need not. Then the least power of two that brings their largest centered
 *  norm under 2¹⁰⁰, each square summed after a 2⁻⁶⁰⁰ prescale, so none overflows. */
NUMKONG_INLINE nk_f64_t nk_shapes_safe_scale_f64_serial_(nk_f64_t const *points, nk_size_t count,
                                                         nk_f64_t const *centroid, void const *packed) {
    nk_f64_t const max_radius = ((nk_shapes_packed_header_f64_t const *)packed)->max_radius;
    // Radii up to 2¹⁰⁰ keep their squares and cubes well inside F64, so need no prescale
    if (nk_shapes_finite_f64_serial_(max_radius) && max_radius <= 0x1p100) return 1;
    if (!nk_shapes_finite_f64_serial_(centroid[0]) || !nk_shapes_finite_f64_serial_(centroid[1]) ||
        !nk_shapes_finite_f64_serial_(centroid[2]))
        return 1;
    nk_f64_t centered[3], largest = 0, scale = 1;
    for (nk_size_t index = 0; index != count; ++index) {
        for (int axis = 0; axis != 3; ++axis)
            centered[axis] = points[index * 3 + axis] * 0x1p-600 - centroid[axis] * 0x1p-600;
        nk_f64_t const norm_squared = nk_sum_three_squares_f64_serial_(centered[0], centered[1], centered[2]);
        largest = norm_squared > largest ? norm_squared : largest;
    }
    while (nk_sqrt_f64_serial_(largest) > 0x1p-500 * scale) scale *= 2;
    return scale;
}

/** The routines settling tied eigenvalues by higher moments, for the serial and SIMT packs. */
#define nk_define_shapes_settle_(input_type, math_type, load_and_convert, compute_sqrt, compute_rsqrt, tie_tolerance,  \
                                 qualifier, suffix)                                                                    \
    qualifier void nk_shapes_centered_##input_type##_##suffix##_(                                                      \
        nk_##input_type##_t const *points, nk_size_t index, nk_##math_type##_t const *centroid,                        \
        nk_##math_type##_t prescale, nk_##math_type##_t *centered) {                                                   \
        load_and_convert(points + index * 3 + 0, &centered[0]),                                                        \
            load_and_convert(points + index * 3 + 1, &centered[1]);                                                    \
        load_and_convert(points + index * 3 + 2, &centered[2]);                                                        \
        for (int axis = 0; axis != 3; ++axis) centered[axis] = centered[axis] * prescale - centroid[axis] * prescale;  \
    }                                                                                                                  \
    /* The power of two, at most 1, bringing every centered coordinate under 8 in f32 or 2⁴⁸ in                    \
     * f64, so the 18th powers that squared harmonics reach stay finite. It reads the points halved,                   \
     * which keeps differences of opposite f64 extremes finite */                                                      \
    qualifier nk_##math_type##_t nk_shapes_settle_prescale_##input_type##_##suffix##_(                                 \
        nk_##input_type##_t const *points, nk_size_t count, nk_##math_type##_t const *centroid) {                      \
        nk_##math_type##_t const ceiling = sizeof(nk_##math_type##_t) == sizeof(nk_f32_t) ? 4 : 0x1p47;                \
        nk_##math_type##_t centered[3], largest = 0, prescale = 1;                                                     \
        for (nk_size_t index = 0; index != count; ++index) {                                                           \
            nk_shapes_centered_##input_type##_##suffix##_(points, index, centroid, 0.5, centered);                     \
            for (int axis = 0; axis != 3; ++axis) {                                                                    \
                nk_##math_type##_t const magnitude = centered[axis] < 0 ? -centered[axis] : centered[axis];            \
                largest = magnitude > largest ? magnitude : largest;                                                   \
            }                                                                                                          \
        }                                                                                                              \
        while (largest * prescale > ceiling) prescale *= 0.5;                                                          \
        return prescale;                                                                                               \
    }                                                                                                                  \
    qualifier nk_##math_type##_t nk_shapes_dot_##input_type##_##suffix##_(nk_##math_type##_t const *left,              \
                                                                          nk_##math_type##_t const *right) {           \
        nk_##math_type##_t sum = left[0] * right[0], product;                                                          \
        product = left[1] * right[1], sum += product;                                                                  \
        product = left[2] * right[2], sum += product;                                                                  \
        return sum;                                                                                                    \
    }                                                                                                                  \
    /* The unit complex number at 1 / order of the angle of (real, imaginary) in (−π, π], as the                   \
     * product of the halvings of that angle that the binary digits of 1 / order pick */                               \
    qualifier void nk_shapes_unit_root_##input_type##_##suffix##_(                                                     \
        nk_##math_type##_t real, nk_##math_type##_t imaginary, int order, nk_##math_type##_t *root) {                  \
        nk_##math_type##_t root_real = 1, root_imaginary = 0, half_real, half_imaginary, product;                      \
        if (order == 1) {                                                                                              \
            root[0] = real, root[1] = imaginary;                                                                       \
            return;                                                                                                    \
        }                                                                                                              \
        int remainder = 1;                                                                                             \
        for (int digit = 0; digit != (int)sizeof(nk_##math_type##_t) * 7; ++digit) {                                   \
            /* Halving through the larger of the half angle's cosine and sine keeps divisors big */                    \
            if (real >= 0) half_real = compute_sqrt((1 + real) / 2), half_imaginary = imaginary / (2 * half_real);     \
            else                                                                                                       \
                half_imaginary = (imaginary < 0 ? -1 : 1) * compute_sqrt((1 - real) / 2),                              \
                half_real = imaginary / (2 * half_imaginary);                                                          \
            real = half_real, imaginary = half_imaginary, remainder *= 2;                                              \
            if (remainder < order) continue;                                                                           \
            remainder -= order;                                                                                        \
            half_real = root_real * real, product = root_imaginary * imaginary, half_real -= product;                  \
            root_imaginary *= real, product = root_real * imaginary, root_imaginary += product, root_real = half_real; \
        }                                                                                                              \
        product = root_real * root_real, half_real = product, product = root_imaginary * root_imaginary;               \
        half_real += product, half_real = compute_rsqrt(half_real);                                                    \
        root[0] = root_real * half_real, root[1] = root_imaginary * half_real;                                         \
    }                                                                                                                  \
    /* Turns basis rows a and b about row c until the first harmonic above the tolerance, a sum                        \
     * of wᵐ over w = x · a + i x · b, or of h × wᵐ over h = x · c, lies along a, and settles the              \
     * m choices of a by the next harmonic that tells them apart. First orients c by Σh³ */                          \
    qualifier void nk_shapes_turn_plane_##input_type##_##suffix##_(nk_##input_type##_t const *points, nk_size_t count, \
                                                                   nk_##math_type##_t const *centroid,                 \
                                                                   nk_##math_type##_t *basis) {                        \
        nk_##math_type##_t centered[3], height, distance, product, cubes = 0, cube_magnitudes = 0;                     \
        nk_##math_type##_t const prescale = nk_shapes_settle_prescale_##input_type##_##suffix##_(points, count,        \
                                                                                                 centroid);            \
        for (nk_size_t index = 0; index != count; ++index) {                                                           \
            nk_shapes_centered_##input_type##_##suffix##_(points, index, centroid, prescale, centered);                \
            height = nk_shapes_dot_##input_type##_##suffix##_(basis + 6, centered);                                    \
            product = height * height, product *= height, cubes += product;                                            \
            distance = compute_sqrt(nk_shapes_dot_##input_type##_##suffix##_(centered, centered));                     \
            product = distance * distance, product *= distance, cube_magnitudes += product;                            \
        }                                                                                                              \
        int const oriented = (cubes < 0 ? -cubes : cubes) > tie_tolerance * cube_magnitudes;                           \
        if (oriented && cubes < 0)                                                                                     \
            for (int cell = 3; cell != 9; ++cell) basis[cell] = -basis[cell];                                          \
        /* Even entries sum wᵐ and odd ones h × wᵐ for m = 1 to 8, beside sums of |w|ᵐ and |x|ᵐ⁺¹ */                   \
        nk_##math_type##_t harmonics[16][2], magnitudes[16];                                                           \
        for (int entry = 0; entry != 16; ++entry)                                                                      \
            harmonics[entry][0] = 0, harmonics[entry][1] = 0, magnitudes[entry] = 0;                                   \
        for (nk_size_t index = 0; index != count; ++index) {                                                           \
            nk_shapes_centered_##input_type##_##suffix##_(points, index, centroid, prescale, centered);                \
            nk_##math_type##_t const along = nk_shapes_dot_##input_type##_##suffix##_(basis, centered),                \
                                     across = nk_shapes_dot_##input_type##_##suffix##_(basis + 3, centered);           \
            height = nk_shapes_dot_##input_type##_##suffix##_(basis + 6, centered);                                    \
            distance = compute_sqrt(nk_shapes_dot_##input_type##_##suffix##_(centered, centered));                     \
            nk_##math_type##_t radius = along * along, power_real = 1, power_imaginary = 0, power_radius = 1;          \
            nk_##math_type##_t power_distance = distance, next;                                                        \
            product = across * across, radius += product, radius = compute_sqrt(radius);                               \
            for (int entry = 0; entry != 16; entry += 2) {                                                             \
                next = power_real * along, product = power_imaginary * across, next -= product;                        \
                power_imaginary *= along, product = power_real * across, power_imaginary += product;                   \
                power_real = next, power_radius *= radius, power_distance *= distance;                                 \
                harmonics[entry][0] += power_real, harmonics[entry][1] += power_imaginary;                             \
                magnitudes[entry] += power_radius, magnitudes[entry + 1] += power_distance;                            \
                product = height * power_real, harmonics[entry + 1][0] += product;                                     \
                product = height * power_imaginary, harmonics[entry + 1][1] += product;                                \
            }                                                                                                          \
        }                                                                                                              \
        /* Unless c is oriented, flipping it conjugates every wᵐ sum and negates its twin, so a                      \
           twin only chooses at odd m, and only harmonics flipping like the chosen root settle */                      \
        int chosen = -1, settling = -1;                                                                                \
        for (int entry = 0; entry != 16 && settling < 0; ++entry) {                                                    \
            int const twin = entry & 1, odd = (entry / 2) % 2 == 0;                                                    \
            if (!oriented && (chosen < 0 ? twin && !odd : twin != ((chosen & 1) && odd))) continue;                    \
            if (chosen >= 0 && (entry / 2 + 1) % (chosen / 2 + 1) == 0) continue;                                      \
            nk_##math_type##_t strength = harmonics[entry][0] * harmonics[entry][0],                                   \
                               threshold = tie_tolerance * magnitudes[entry];                                          \
            product = harmonics[entry][1] * harmonics[entry][1], strength += product, threshold *= threshold;          \
            if (!(strength > threshold)) continue;                                                                     \
            if (chosen < 0) chosen = entry;                                                                            \
            else settling = entry;                                                                                     \
        }                                                                                                              \
        if (chosen < 0) return;                                                                                        \
        int const order = chosen / 2 + 1;                                                                              \
        nk_##math_type##_t root[2], turn[2], candidate[2], power[2], next, score, best_score = 0;                      \
        product = harmonics[chosen][0] * harmonics[chosen][0], next = product;                                         \
        product = harmonics[chosen][1] * harmonics[chosen][1], next += product, next = compute_rsqrt(next);            \
        nk_shapes_unit_root_##input_type##_##suffix##_(harmonics[chosen][0] * next, harmonics[chosen][1] * next,       \
                                                       order, root);                                                   \
        if (settling >= 0) {                                                                                           \
            /* The m candidates for a step by e^(2πi / m), the square of the m-th root of −1 */                        \
            nk_shapes_unit_root_##input_type##_##suffix##_(-1, 0, order, turn);                                        \
            next = turn[0] * turn[0], product = turn[1] * turn[1], next -= product;                                    \
            turn[1] *= turn[0], turn[1] *= 2, turn[0] = next;                                                          \
            candidate[0] = root[0], candidate[1] = root[1];                                                            \
            for (int choice = 0; choice != order; ++choice) {                                                          \
                /* The settling harmonic as the candidate would leave it, × conj(candidate)ⁿ */                        \
                power[0] = harmonics[settling][0], power[1] = harmonics[settling][1];                                  \
                for (int step = 0; step != settling / 2 + 1; ++step) {                                                 \
                    next = power[0] * candidate[0], product = power[1] * candidate[1], next += product;                \
                    power[1] *= candidate[0], product = power[0] * candidate[1], power[1] -= product, power[0] = next; \
                }                                                                                                      \
                score = power[0];                                                                                      \
                if (choice == 0 || score > best_score)                                                                 \
                    best_score = score, root[0] = candidate[0], root[1] = candidate[1];                                \
                next = candidate[0] * turn[0], product = candidate[1] * turn[1], next -= product;                      \
                candidate[1] *= turn[0], product = candidate[0] * turn[1], candidate[1] += product,                    \
                                         candidate[0] = next;                                                          \
            }                                                                                                          \
        }                                                                                                              \
        /* w × conj(root) lays the chosen harmonic along a */                                                          \
        for (int axis = 0; axis != 3; ++axis) {                                                                        \
            nk_##math_type##_t const along = basis[axis], across = basis[3 + axis];                                    \
            nk_##math_type##_t turned = root[0] * along;                                                               \
            product = root[1] * across, turned += product, basis[axis] = turned;                                       \
            turned = root[0] * across, product = root[1] * along, turned -= product, basis[3 + axis] = turned;         \
        }                                                                                                              \
    }                                                                                                                  \
    /* Points basis row c at the point whose direction u maximizes Σ(x · u)³, or Σ(x · u)⁴ when                 \
     * no cubic clears the tolerance, completes a proper basis and turns the plane about c */                          \
    qualifier void nk_shapes_pick_axis_##input_type##_##suffix##_(nk_##input_type##_t const *points, nk_size_t count,  \
                                                                  nk_##math_type##_t const *centroid,                  \
                                                                  nk_##math_type##_t *basis) {                         \
        nk_##math_type##_t centered[3], candidate[3], product, cube_magnitudes = 0, best_cubes = 0, best_quartics = 0; \
        nk_size_t cubes_index = count, quartics_index = count;                                                         \
        nk_##math_type##_t const prescale = nk_shapes_settle_prescale_##input_type##_##suffix##_(points, count,        \
                                                                                                 centroid);            \
        for (nk_size_t candidate_index = 0; candidate_index != count; ++candidate_index) {                             \
            nk_shapes_centered_##input_type##_##suffix##_(points, candidate_index, centroid, prescale, candidate);     \
            nk_##math_type##_t const length_squared = nk_shapes_dot_##input_type##_##suffix##_(candidate, candidate),  \
                                     length = compute_sqrt(length_squared);                                            \
            product = length_squared * length, cube_magnitudes += product;                                             \
            if (!(length_squared > 0)) continue;                                                                       \
            nk_##math_type##_t cubes = 0, quartics = 0;                                                                \
            for (nk_size_t index = 0; index != count; ++index) {                                                       \
                nk_shapes_centered_##input_type##_##suffix##_(points, index, centroid, prescale, centered);            \
                nk_##math_type##_t const projection = nk_shapes_dot_##input_type##_##suffix##_(centered, candidate),   \
                                         square = projection * projection;                                             \
                product = square * projection, cubes += product, product = square * square, quartics += product;       \
            }                                                                                                          \
            product = length_squared * length, cubes /= product, product = length_squared * length_squared;            \
            quartics /= product;                                                                                       \
            if (cubes > best_cubes) best_cubes = cubes, cubes_index = candidate_index;                                 \
            if (quartics > best_quartics) best_quartics = quartics, quartics_index = candidate_index;                  \
        }                                                                                                              \
        nk_size_t const chosen = best_cubes > tie_tolerance * cube_magnitudes ? cubes_index : quartics_index;          \
        if (chosen == count) return;                                                                                   \
        nk_##math_type##_t axis[3], least_alignment = 2, alignment, inverse;                                           \
        nk_shapes_centered_##input_type##_##suffix##_(points, chosen, centroid, prescale, axis);                       \
        inverse = compute_rsqrt(nk_shapes_dot_##input_type##_##suffix##_(axis, axis));                                 \
        axis[0] *= inverse, axis[1] *= inverse, axis[2] *= inverse;                                                    \
        /* a starts from the row least aligned with c, which keeps most of its length */                               \
        int start = 0;                                                                                                 \
        for (int row = 0; row != 3; ++row) {                                                                           \
            alignment = nk_shapes_dot_##input_type##_##suffix##_(basis + row * 3, axis);                               \
            alignment = alignment < 0 ? -alignment : alignment;                                                        \
            if (alignment < least_alignment) least_alignment = alignment, start = row;                                 \
        }                                                                                                              \
        alignment = nk_shapes_dot_##input_type##_##suffix##_(basis + start * 3, axis);                                 \
        for (int cell = 0; cell != 3; ++cell)                                                                          \
            product = alignment * axis[cell], candidate[cell] = basis[start * 3 + cell] - product;                     \
        inverse = compute_rsqrt(nk_shapes_dot_##input_type##_##suffix##_(candidate, candidate));                       \
        for (int cell = 0; cell != 3; ++cell) basis[cell] = candidate[cell] * inverse, basis[6 + cell] = axis[cell];   \
        /* b = c × a completes a proper basis */                                                                       \
        for (int cell = 0; cell != 3; ++cell) {                                                                        \
            int const next = (cell + 1) % 3, after = (cell + 2) % 3;                                                   \
            nk_##math_type##_t cross = axis[next] * basis[after];                                                      \
            product = axis[after] * basis[next], cross -= product, basis[3 + cell] = cross;                            \
        }                                                                                                              \
        nk_shapes_turn_plane_##input_type##_##suffix##_(points, count, centroid, basis);                               \
    }

/** The pack of one cloud from its moments: the header, then the x, y and z arrays of its points
 *  centered, rotated onto the principal axes and divided by @p scale. Every product sits in a
 *  statement of its own, as the moments' do. Tied eigenvalues settle through
 *  @c nk_define_shapes_settle_ . */
#define nk_define_shapes_pack_(input_type, math_type, points_type, load_and_convert, convert_and_store, compute_sqrt, \
                               compute_rsqrt, tie_tolerance)                                                          \
    nk_define_shapes_settle_(input_type, math_type, load_and_convert, compute_sqrt, compute_rsqrt, tie_tolerance,     \
                             NUMKONG_INLINE, serial)                                                                  \
    NUMKONG_INLINE void nk_shapes_pack_##input_type##_serial_(                                                        \
        nk_##input_type##_t const *points, nk_size_t count, nk_##math_type##_t const *centroid,                       \
        nk_##math_type##_t const *covariance, nk_##math_type##_t scale, void *packed) {                               \
        nk_shapes_packed_header_##math_type##_t *header = (nk_shapes_packed_header_##math_type##_t *)packed;          \
        nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_##math_type##_t), \
                                                                     nk_shapes_alignment_k);                          \
        nk_size_t const axis_bytes = nk_size_round_up_to_multiple_(count * sizeof(nk_##input_type##_t),               \
                                                                   nk_shapes_alignment_k);                            \
        nk_u8_t *packed_bytes = (nk_u8_t *)packed;                                                                    \
        for (nk_size_t byte_index = 0; byte_index != header_bytes + 3 * axis_bytes; ++byte_index)                     \
            packed_bytes[byte_index] = 0;                                                                             \
        header->frame[3] = 1, header->scale = scale;                                                                  \
        if (!count) return;                                                                                           \
        nk_size_t const axis_stride = axis_bytes / sizeof(nk_##input_type##_t);                                       \
        nk_##input_type##_t *packed_x = (nk_##input_type##_t *)(packed_bytes + header_bytes);                         \
        nk_##input_type##_t *packed_y = packed_x + axis_stride, *packed_z = packed_y + axis_stride;                   \
        nk_##math_type##_t spreads[6] = {covariance[0], covariance[1], covariance[2],                                 \
                                         covariance[3], covariance[4], covariance[5]};                                \
        nk_##math_type##_t x, y, z, product, quaternion[4], basis[9], axes[9];                                        \
        int upper_tied, lower_tied;                                                                                   \
        nk_jacobi_eigenanalysis_##math_type##_serial_(spreads, quaternion);                                           \
        nk_shapes_sorted_basis_##math_type##_serial_(spreads, quaternion, tie_tolerance, basis, &upper_tied,          \
                                                     &lower_tied);                                                    \
        if (upper_tied && lower_tied) nk_shapes_pick_axis_##input_type##_serial_(points, count, centroid, basis);     \
        else if (upper_tied || lower_tied)                                                                            \
            nk_shapes_turn_plane_##input_type##_serial_(points, count, centroid, basis);                              \
        nk_shapes_frame_##math_type##_serial_(basis, upper_tied, header->frame, axes);                                \
        /* Rescaled clouds halve points before centering, so opposite f64 extremes stay finite,                       \
         * and 𝑄 stays unit, as dividing it by an f64 scale near the range leaves it subnormal */                  \
        nk_##math_type##_t prescale = scale >= 2 ? 0.5 : 1, divisor = scale * prescale;                               \
        /* An RMS past the range, an infinite scale, divides prescaled points by its Dot2 sum */                      \
        if (!nk_shapes_finite_##math_type##_serial_(scale)) {                                                         \
            nk_##math_type##_t centered[3], sum = 0, compensation = 0;                                                \
            prescale = sizeof(nk_##math_type##_t) == sizeof(nk_f32_t) ? 0x1p-60 : 0x1p-600;                           \
            for (nk_size_t index = 0; index != count; ++index) {                                                      \
                nk_shapes_centered_##input_type##_serial_(points, index, centroid, prescale, centered);               \
                for (int axis = 0; axis != 3; ++axis) {                                                               \
                    nk_##math_type##_t const square = centered[axis] * centered[axis], next = sum + square;           \
                    nk_##math_type##_t const recovered = next - sum;                                                  \
                    compensation += (sum - (next - recovered)) + (square - recovered) +                               \
                                    nk_fma_##math_type##_serial_(centered[axis], centered[axis], -square);            \
                    sum = next;                                                                                       \
                }                                                                                                     \
            }                                                                                                         \
            divisor = compute_sqrt((sum + compensation) / (nk_##math_type##_t)count);                                 \
            header->quarter_scale = divisor * ((nk_##math_type##_t)0.25 / prescale);                                  \
        }                                                                                                             \
        /* Narrower inputs divide 𝑄 once, as their wider math type keeps its entries normal */                        \
        int const divides_points = sizeof(nk_##input_type##_t) == sizeof(nk_f64_t);                                   \
        if (!divides_points)                                                                                          \
            for (int cell = 0; cell != 9; ++cell) axes[cell] /= divisor;                                              \
        nk_##math_type##_t rotated[3], moments[6];                                                                    \
        for (nk_size_t index = 0; index != count; ++index) {                                                          \
            load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);               \
            load_and_convert(points + index * 3 + 2, &z);                                                             \
            x = x * prescale - centroid[0] * prescale, y = y * prescale - centroid[1] * prescale;                     \
            z = z * prescale - centroid[2] * prescale;                                                                \
            /* f64 divides each centered point instead, and dividing by 1 changes no bit */                           \
            if (divides_points) x /= divisor, y /= divisor, z /= divisor;                                             \
            for (int axis = 0; axis != 3; ++axis) {                                                                   \
                rotated[axis] = axes[axis * 3 + 0] * x;                                                               \
                product = axes[axis * 3 + 1] * y, rotated[axis] += product;                                           \
                product = axes[axis * 3 + 2] * z, rotated[axis] += product;                                           \
            }                                                                                                         \
            convert_and_store(&rotated[0], packed_x + index), convert_and_store(&rotated[1], packed_y + index);       \
            convert_and_store(&rotated[2], packed_z + index);                                                         \
        }                                                                                                             \
        nk_##math_type##_t const max_norm_squared = nk_shapes_packed_moments_##input_type##_serial_(                  \
            packed_x, axis_stride, count, moments);                                                                   \
        nk_jacobi_eigenanalysis_##math_type##_serial_(moments, quaternion);                                           \
        nk_shapes_close_pack_##math_type##_serial_(header, count, centroid, moments, compute_sqrt(max_norm_squared)); \
    }                                                                                                                 \
    NUMKONG_INLINE void nk_shapes_unpack_##input_type##_serial_(void const *packed, nk_##input_type##_t *points) {    \
        nk_shapes_packed_header_##math_type##_t const *header =                                                       \
            (nk_shapes_packed_header_##math_type##_t const *)packed;                                                  \
        nk_size_t axis_stride;                                                                                        \
        nk_##input_type##_t const *packed_x = nk_shapes_packed_axes_##input_type##_serial_(packed, &axis_stride);     \
        nk_size_t const count = (nk_size_t)header->points;                                                            \
        nk_##math_type##_t axes[9], packed_point[3], restored, product;                                               \
        nk_quaternion_to_mat3x3_##math_type##_serial_(header->frame, axes);                                           \
        nk_##math_type##_t const largest = sizeof(nk_##math_type##_t) == sizeof(nk_f32_t) ? 0x1.fffffep125            \
                                                                                          : 0x1.fffffffffffffp1021;   \
        nk_##math_type##_t reach = header->max_radius * header->scale;                                                \
        for (int axis = 0; axis != 3; ++axis)                                                                         \
            reach += header->centroid[axis] < 0 ? -header->centroid[axis] : header->centroid[axis];                   \
        /* Points that may restore past a quarter of the range restore in clamped quarters */                         \
        int const infinite_scale = !nk_shapes_finite_##math_type##_serial_(header->scale);                            \
        int const quartered = infinite_scale || reach > largest;                                                      \
        nk_##math_type##_t const unit = quartered ? (nk_##math_type##_t)0.25 : 1;                                     \
        nk_##math_type##_t const axes_scale = infinite_scale ? header->quarter_scale : header->scale * unit;          \
        /* Scaling 𝑄 scales every restored offset, and scaling by 1 changes no bit */                                 \
        for (int cell = 0; cell != 9; ++cell) axes[cell] *= axes_scale;                                               \
        for (nk_size_t index = 0; index != count; ++index) {                                                          \
            for (int axis = 0; axis != 3; ++axis)                                                                     \
                load_and_convert(packed_x + axis * axis_stride + index, &packed_point[axis]);                         \
            for (int axis = 0; axis != 3; ++axis) {                                                                   \
                restored = axes[axis] * packed_point[0];                                                              \
                product = axes[3 + axis] * packed_point[1], restored += product;                                      \
                product = axes[6 + axis] * packed_point[2], restored += product;                                      \
                restored += header->centroid[axis] * unit;                                                            \
                /* A NaN fails both comparisons, so the clamp keeps it */                                             \
                if (quartered && restored < -largest) restored = -largest;                                            \
                if (quartered && restored > largest) restored = largest;                                              \
                if (quartered) restored *= 4;                                                                         \
                convert_and_store(&restored, points + index * 3 + axis);                                              \
            }                                                                                                         \
        }                                                                                                             \
    }

/** Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷. */
nk_define_shapes_pack_(f16, f32, u32, nk_f16_to_f32_serial_, nk_f32_to_f16_serial_, nk_sqrt_f32_serial_,
                       nk_rsqrt_f32_serial_, 0x1p-7f)
nk_define_shapes_pack_(f32, f64, u64, nk_assign_from_to_, nk_assign_from_to_, nk_sqrt_f64_serial_, nk_rsqrt_f64_serial_,
                       0x1p-16)
nk_define_shapes_pack_(f64, f64, u64, nk_assign_from_to_, nk_assign_from_to_, nk_sqrt_f64_serial_, nk_rsqrt_f64_serial_,
                       0x1p-16)

/** Restores an @c f16 pack's points in @c f32 , as @c nk_shapes_unpack_f16_serial_ computes them
 *  and with no second rounding, so points past the @c f16 range come back finite. */
NUMKONG_INLINE void nk_shapes_unpack_f16_to_f32_serial_(void const *packed, nk_f32_t *points) {
    nk_shapes_packed_header_f32_t const *header = (nk_shapes_packed_header_f32_t const *)packed;
    nk_size_t axis_stride;
    nk_f16_t const *packed_x = nk_shapes_packed_axes_f16_serial_(packed, &axis_stride);
    nk_size_t const count = (nk_size_t)header->points;
    nk_f32_t axes[9], packed_point[3], restored, product;
    nk_quaternion_to_mat3x3_f32_serial_(header->frame, axes);
    nk_f32_t const largest = 0x1.fffffep125f;
    nk_f32_t reach = header->max_radius * header->scale;
    for (int axis = 0; axis != 3; ++axis)
        reach += header->centroid[axis] < 0 ? -header->centroid[axis] : header->centroid[axis];
    // Points that may restore past a quarter of the range restore in clamped quarters
    int const infinite_scale = !nk_shapes_finite_f32_serial_(header->scale);
    int const quartered = infinite_scale || reach > largest;
    nk_f32_t const unit = quartered ? 0.25f : 1;
    nk_f32_t const axes_scale = infinite_scale ? header->quarter_scale : header->scale * unit;
    // Scaling 𝑄 scales every restored offset, and scaling by 1 changes no bit
    for (int cell = 0; cell != 9; ++cell) axes[cell] *= axes_scale;
    for (nk_size_t index = 0; index != count; ++index) {
        for (int axis = 0; axis != 3; ++axis)
            nk_f16_to_f32_serial_(packed_x + axis * axis_stride + index, &packed_point[axis]);
        for (int axis = 0; axis != 3; ++axis) {
            restored = axes[axis] * packed_point[0];
            product = axes[3 + axis] * packed_point[1], restored += product;
            product = axes[6 + axis] * packed_point[2], restored += product;
            restored += header->centroid[axis] * unit;
            // A NaN fails both comparisons, so the clamp keeps it
            if (quartered && restored < -largest) restored = -largest;
            if (quartered && restored > largest) restored = largest;
            if (quartered) restored *= 4;
            points[index * 3 + axis] = restored;
        }
    }
}

/** What every kind reads from the pack headers: the rotation 𝑄ₐᵀ × inner × 𝑄ᵦ taking the column
 *  cloud onto the row cloud, the best of 8 per-flip distances with its rotation, and the point
 *  counts checked against each side’s bounds. */
#define nk_define_shapes_headers_(math_type, count_type)                                                              \
    NUMKONG_INLINE void nk_shapes_rotation_##math_type##_serial_(                                                     \
        nk_##math_type##_t const *row_frame, nk_##math_type##_t const *inner, nk_##math_type##_t const *column_frame, \
        nk_##math_type##_t *rotation) {                                                                               \
        nk_##math_type##_t row_axes[9], column_axes[9], inner_column[9];                                              \
        nk_quaternion_to_mat3x3_##math_type##_serial_(row_frame, row_axes);                                           \
        nk_quaternion_to_mat3x3_##math_type##_serial_(column_frame, column_axes);                                     \
        for (int row = 0; row != 3; ++row)                                                                            \
            for (int column = 0; column != 3; ++column)                                                               \
                inner_column[row * 3 + column] = inner[row * 3] * column_axes[column] +                               \
                                                 inner[row * 3 + 1] * column_axes[3 + column] +                       \
                                                 inner[row * 3 + 2] * column_axes[6 + column];                        \
        for (int row = 0; row != 3; ++row)                                                                            \
            for (int column = 0; column != 3; ++column)                                                               \
                rotation[row * 3 + column] = row_axes[row] * inner_column[column] +                                   \
                                             row_axes[3 + row] * inner_column[3 + column] +                           \
                                             row_axes[6 + row] * inner_column[6 + column];                            \
    }                                                                                                                 \
    NUMKONG_INLINE void nk_shapes_best_flip_##math_type##_serial_(nk_##math_type##_t const *flip_distances,           \
                                                                  void const *row_packed, void const *column_packed,  \
                                                                  nk_##math_type##_t *result, nk_f32_t *rotation) {   \
        int best_flip = 0;                                                                                            \
        for (int flip = 1; flip != 8; ++flip)                                                                         \
            if (flip_distances[flip] < flip_distances[best_flip]) best_flip = flip;                                   \
        *result = flip_distances[best_flip];                                                                          \
        if (!rotation) return;                                                                                        \
        nk_shapes_packed_header_##math_type##_t const *row_header =                                                   \
            (nk_shapes_packed_header_##math_type##_t const *)row_packed;                                              \
        nk_shapes_packed_header_##math_type##_t const *column_header =                                                \
            (nk_shapes_packed_header_##math_type##_t const *)column_packed;                                           \
        nk_##math_type##_t flip_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                            \
        nk_##math_type##_t pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                            \
        if (row_header->points && column_header->points) {                                                            \
            flip_rotation[0] = (best_flip & 1) ? -1 : 1, flip_rotation[4] = (best_flip & 2) ? -1 : 1;                 \
            flip_rotation[8] = (best_flip & 4) ? -1 : 1;                                                              \
            nk_shapes_rotation_##math_type##_serial_(row_header->frame, flip_rotation, column_header->frame,          \
                                                     pair_rotation);                                                  \
        }                                                                                                             \
        for (int cell = 0; cell != 9; ++cell) rotation[cell] = (nk_f32_t)pair_rotation[cell];                         \
    }                                                                                                                 \
    NUMKONG_INLINE int nk_shapes_points_in_range_##count_type##_(nk_shapes_packs_t packs, nk_size_t count,            \
                                                                 nk_size_t minimum, nk_size_t maximum) {              \
        for (nk_size_t index = 0; index != count; ++index) {                                                          \
            nk_##count_type##_t const points =                                                                        \
                ((nk_shapes_packed_header_##math_type##_t const *)nk_shapes_pack_serial_(packs, index))->points;      \
            if (points < minimum || points > maximum) return 0;                                                       \
        }                                                                                                             \
        return 1;                                                                                                     \
    }                                                                                                                 \
    NUMKONG_INLINE int nk_rmsds_points_fit_##count_type##_(nk_shapes_packs_t a_packed, nk_size_t rows,                \
                                                           nk_shapes_packs_t b_packed, nk_size_t columns,             \
                                                           nk_size_t row_points, nk_size_t column_points) {           \
        nk_##count_type##_t const points =                                                                            \
            ((nk_shapes_packed_header_##math_type##_t const *)nk_shapes_pack_serial_(a_packed, 0))->points;           \
        if (points > row_points || points > column_points) return 0;                                                  \
        nk_size_t const expected = (nk_size_t)points;                                                                 \
        return nk_shapes_points_in_range_##count_type##_(a_packed, rows, expected, expected) &&                       \
               nk_shapes_points_in_range_##count_type##_(b_packed, columns, expected, expected);                      \
    }

nk_define_shapes_headers_(f32, u32)
nk_define_shapes_headers_(f64, u64)

/** One directed pass of Chamfer and Hausdorff under the 8 axis flips: adds each outer point's
 *  distance to its nearest inner point onto @p sums and raises @p maxima to it, each cloud's
 *  points times its factor onto the pair's unit. The squared differences and sums read the same
 *  from either point, so swapped clouds swap the passes. */
#define nk_define_shapes_nearest_(input_type, math_type, load_and_convert, compute_sqrt, infinity)                    \
    NUMKONG_INLINE void nk_shapes_nearest_##input_type##_serial_(                                                     \
        nk_##input_type##_t const *outer_axes, nk_size_t outer_stride, nk_size_t outer_count,                         \
        nk_##input_type##_t const *inner_axes, nk_size_t inner_stride, nk_size_t inner_count,                         \
        nk_##math_type##_t outer_factor, nk_##math_type##_t inner_factor, nk_##math_type##_t *sums,                   \
        nk_##math_type##_t *maxima) {                                                                                 \
        nk_##math_type##_t outer_x, outer_y, outer_z, inner_x, inner_y, inner_z, nearest[8];                          \
        for (nk_size_t outer_index = 0; outer_index != outer_count; ++outer_index) {                                  \
            load_and_convert(outer_axes + outer_index, &outer_x);                                                     \
            load_and_convert(outer_axes + outer_stride + outer_index, &outer_y);                                      \
            load_and_convert(outer_axes + 2 * outer_stride + outer_index, &outer_z);                                  \
            outer_x *= outer_factor, outer_y *= outer_factor, outer_z *= outer_factor;                                \
            for (int flip = 0; flip != 8; ++flip) nearest[flip] = infinity;                                           \
            for (nk_size_t inner_index = 0; inner_index != inner_count; ++inner_index) {                              \
                load_and_convert(inner_axes + inner_index, &inner_x);                                                 \
                load_and_convert(inner_axes + inner_stride + inner_index, &inner_y);                                  \
                load_and_convert(inner_axes + 2 * inner_stride + inner_index, &inner_z);                              \
                inner_x *= inner_factor, inner_y *= inner_factor, inner_z *= inner_factor;                            \
                /* A flip negates an inner axis, turning its difference into a sum */                                 \
                nk_##math_type##_t const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;                     \
                nk_##math_type##_t const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;                     \
                nk_##math_type##_t const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;                     \
                nk_##math_type##_t const minus_xx = minus_x * minus_x, plus_xx = plus_x * plus_x;                     \
                nk_##math_type##_t const minus_yy = minus_y * minus_y, plus_yy = plus_y * plus_y;                     \
                nk_##math_type##_t const minus_zz = minus_z * minus_z, plus_zz = plus_z * plus_z;                     \
                nk_##math_type##_t const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy,    \
                                                      plus_xx + plus_yy};                                             \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    nk_##math_type##_t const distance_squared = planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz); \
                    nearest[flip] = distance_squared < nearest[flip] ? distance_squared : nearest[flip];              \
                }                                                                                                     \
            }                                                                                                         \
            for (int flip = 0; flip != 8; ++flip) {                                                                   \
                nk_##math_type##_t const distance = compute_sqrt(nearest[flip]);                                      \
                sums[flip] += distance;                                                                               \
                maxima[flip] = distance > maxima[flip] ? distance : maxima[flip];                                     \
            }                                                                                                         \
        }                                                                                                             \
    }

nk_define_shapes_nearest_(f16, f32, nk_f16_to_f32_serial_, nk_sqrt_f32_serial_, NUMKONG_F32_INF)
nk_define_shapes_nearest_(f32, f64, nk_assign_from_to_, nk_sqrt_f64_serial_, NUMKONG_F64_INF)

/** One directed pass between @c f64 packs, like the @c f32 one with each flip's sum of roots
 *  compensated, which keeps a Chamfer distance a few roundings off at any cloud size. */
NUMKONG_INLINE void nk_shapes_nearest_f64_serial_(nk_f64_t const *outer_axes, nk_size_t outer_stride,
                                                  nk_size_t outer_count, nk_f64_t const *inner_axes,
                                                  nk_size_t inner_stride, nk_size_t inner_count, nk_f64_t outer_factor,
                                                  nk_f64_t inner_factor, nk_f64_t *sums, nk_f64_t *maxima) {
    nk_f64_t compensations[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
    for (nk_size_t outer_index = 0; outer_index != outer_count; ++outer_index) {
        nk_f64_t const outer_x = outer_axes[outer_index] * outer_factor;
        nk_f64_t const outer_y = outer_axes[outer_stride + outer_index] * outer_factor;
        nk_f64_t const outer_z = outer_axes[2 * outer_stride + outer_index] * outer_factor;
        for (int flip = 0; flip != 8; ++flip) nearest[flip] = NUMKONG_F64_INF;
        for (nk_size_t inner_index = 0; inner_index != inner_count; ++inner_index) {
            nk_f64_t const inner_x = inner_axes[inner_index] * inner_factor;
            nk_f64_t const inner_y = inner_axes[inner_stride + inner_index] * inner_factor;
            nk_f64_t const inner_z = inner_axes[2 * inner_stride + inner_index] * inner_factor;
            // A flip negates an inner axis, turning its difference into a sum
            nk_f64_t const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;
            nk_f64_t const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;
            nk_f64_t const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;
            nk_f64_t const minus_xx = minus_x * minus_x, plus_xx = plus_x * plus_x;
            nk_f64_t const minus_yy = minus_y * minus_y, plus_yy = plus_y * plus_y;
            nk_f64_t const minus_zz = minus_z * minus_z, plus_zz = plus_z * plus_z;
            nk_f64_t const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy, plus_xx + plus_yy};
            for (int flip = 0; flip != 8; ++flip) {
                nk_f64_t const distance_squared = planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz);
                nearest[flip] = distance_squared < nearest[flip] ? distance_squared : nearest[flip];
            }
        }
        for (int flip = 0; flip != 8; ++flip) {
            nk_f64_t const distance = nk_sqrt_f64_serial_(nearest[flip]);
            nk_dot2_f64_serial_(&sums[flip], &compensations[flip], distance, 1);
            maxima[flip] = distance > maxima[flip] ? distance : maxima[flip];
        }
    }
    for (int flip = 0; flip != 8; ++flip) sums[flip] += compensations[flip];
}

/** Appends @p child to the children of @p parent_node in a transport tree. */
NUMKONG_INLINE void nk_shapes_attach_child_serial_(nk_u32_t *tree, nk_size_t tree_stride, nk_u32_t parent_node,
                                                   nk_u32_t child) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    nk_u32_t *first_child = tree + 3 * tree_stride, *next_sibling = tree + 4 * tree_stride;
    nk_u32_t *previous_sibling = tree + 5 * tree_stride;
    nk_u32_t const after = first_child[parent_node];
    next_sibling[child] = after, previous_sibling[child] = no_node;
    if (after != no_node) previous_sibling[after] = child;
    first_child[parent_node] = child;
}

/** Removes @p child from the children of @p parent_node in a transport tree. */
NUMKONG_INLINE void nk_shapes_detach_child_serial_(nk_u32_t *tree, nk_size_t tree_stride, nk_u32_t parent_node,
                                                   nk_u32_t child) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    nk_u32_t *first_child = tree + 3 * tree_stride, *next_sibling = tree + 4 * tree_stride;
    nk_u32_t *previous_sibling = tree + 5 * tree_stride;
    nk_u32_t const before = previous_sibling[child], after = next_sibling[child];
    if (before != no_node) next_sibling[before] = after;
    else first_child[parent_node] = after;
    if (after != no_node) previous_sibling[after] = before;
}

/** Seeds a transport tree with the northwest-corner plan, rooted at the first row point. Row
 *  nodes come first, and each node keeps the flow on the arc to its parent. */
NUMKONG_INLINE void nk_shapes_northwest_corner_serial_(nk_size_t rows, nk_size_t columns, nk_u32_t *tree,
                                                       nk_size_t tree_stride) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = (nk_u32_t)rows, column_nodes = (nk_u32_t)columns;
    nk_u32_t *parent = tree, *flow = tree + tree_stride, *depth = tree + 2 * tree_stride;
    nk_u32_t *first_child = tree + 3 * tree_stride;
    for (nk_u32_t node = 0; node != row_nodes + column_nodes; ++node) first_child[node] = no_node;
    parent[0] = no_node, flow[0] = 0, depth[0] = 0;
    nk_u32_t row = 0, column = 0, supply = column_nodes, demand = row_nodes, newest = row_nodes;
    for (;;) {
        nk_u32_t const shipped = supply < demand ? supply : demand;
        nk_u32_t const above = newest < row_nodes ? row_nodes + column : row;
        parent[newest] = above, flow[newest] = shipped, depth[newest] = depth[above] + 1;
        nk_shapes_attach_child_serial_(tree, tree_stride, above, newest);
        supply -= shipped, demand -= shipped;
        if (row + 1 == row_nodes && column + 1 == column_nodes) return;
        if (!supply && row + 1 != row_nodes) ++row, supply = column_nodes, newest = row;
        else ++column, demand = row_nodes, newest = row_nodes + column;
    }
}

/** Copies the n + m − 1 arcs of a transport tree into the row, column and flow arrays of a plan. */
NUMKONG_INLINE void nk_shapes_tree_arcs_serial_(nk_size_t rows, nk_size_t columns, nk_u32_t const *tree,
                                                nk_size_t tree_stride, nk_u32_t *plan, nk_size_t plan_stride) {
    nk_u32_t const *parent = tree, *flow = tree + tree_stride;
    nk_u32_t const row_nodes = (nk_u32_t)rows, nodes = (nk_u32_t)(rows + columns);
    for (nk_u32_t node = 1; node != nodes; ++node) {
        plan[node - 1] = node < row_nodes ? node : parent[node];
        plan[plan_stride + node - 1] = (node < row_nodes ? parent[node] : node) - row_nodes;
        plan[2 * plan_stride + node - 1] = flow[node];
    }
}

/** Writes the indices of @p count keys in ascending order, by insertion. */
NUMKONG_INLINE void nk_shapes_ascending_order_f32_serial_(nk_f32_t const *keys, nk_size_t count, nk_u32_t *order) {
    for (nk_size_t index = 0; index != count; ++index) {
        nk_size_t slot = index;
        for (; slot && keys[order[slot - 1]] > keys[index]; --slot) order[slot] = order[slot - 1];
        order[slot] = (nk_u32_t)index;
    }
}

NUMKONG_INLINE void nk_shapes_ascending_order_f64_serial_(nk_f64_t const *keys, nk_size_t count, nk_u32_t *order) {
    for (nk_size_t index = 0; index != count; ++index) {
        nk_size_t slot = index;
        for (; slot && keys[order[slot - 1]] > keys[index]; --slot) order[slot] = order[slot - 1];
        order[slot] = (nk_u32_t)index;
    }
}

/** Seeds a transport tree with the northwest-corner plan over the row and column points in the
 *  given orders, hung from the first row point. Orders by x ship between neighbours along that
 *  axis, which opens a solve nearer its optimum than the packed order does. A cut where supply and
 *  demand run out together before row point 0 hangs its column from the row, so rerooting at row
 *  point 0 leaves every zero-flow arc pointing to the root, as Cunningham's rule needs. */
NUMKONG_INLINE void nk_shapes_staircase_serial_(nk_size_t rows, nk_size_t columns, nk_u32_t const *row_order,
                                                nk_u32_t const *column_order, nk_u32_t *tree, nk_size_t tree_stride) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = (nk_u32_t)rows, column_nodes = (nk_u32_t)columns;
    nk_u32_t *parent = tree, *flow = tree + tree_stride, *depth = tree + 2 * tree_stride;
    nk_u32_t const *first_child = tree + 3 * tree_stride, *next_sibling = tree + 4 * tree_stride;
    nk_u32_t root_row = 0;
    while (row_order[root_row]) ++root_row;
    parent[row_order[0]] = no_node, flow[row_order[0]] = 0;
    nk_u32_t row = 0, column = 0, supply = column_nodes, demand = row_nodes, newest = row_nodes + column_order[0];
    for (;;) {
        nk_u32_t const shipped = supply < demand ? supply : demand;
        parent[newest] = newest < row_nodes ? row_nodes + column_order[column] : row_order[row];
        flow[newest] = shipped, supply -= shipped, demand -= shipped;
        if (row + 1 == row_nodes && column + 1 == column_nodes) break;
        if (!supply && (demand || row >= root_row) && row + 1 != row_nodes)
            ++row, supply = column_nodes, newest = row_order[row];
        else ++column, demand = row_nodes, newest = row_nodes + column_order[column];
    }
    // Reversing the path above the first row point makes it the root
    nk_u32_t below = no_node, below_flow = 0;
    for (nk_u32_t node = 0; node != no_node;) {
        nk_u32_t const above = parent[node], above_flow = flow[node];
        parent[node] = below, flow[node] = below_flow;
        below = node, below_flow = above_flow, node = above;
    }
    for (nk_u32_t node = 0; node != row_nodes + column_nodes; ++node) tree[3 * tree_stride + node] = no_node;
    for (nk_u32_t node = 1; node != row_nodes + column_nodes; ++node)
        nk_shapes_attach_child_serial_(tree, tree_stride, parent[node], node);
    depth[0] = 0;
    for (nk_u32_t node = 0;;) {
        if (first_child[node] != no_node) node = first_child[node];
        else {
            while (node && next_sibling[node] == no_node) node = parent[node];
            if (!node) return;
            node = next_sibling[node];
        }
        depth[node] = depth[parent[node]] + 1;
    }
}

/** Copies an assignment's n matches into the row, column and flow arrays of a plan, each carrying
 *  the n units a row point supplies. */
NUMKONG_INLINE void nk_shapes_assignment_arcs_serial_(nk_size_t points, nk_u32_t const *tree, nk_u32_t *plan,
                                                      nk_size_t plan_stride) {
    for (nk_size_t row = 0; row != points; ++row)
        plan[row] = (nk_u32_t)row, plan[plan_stride + row] = tree[row], plan[2 * plan_stride + row] = (nk_u32_t)points;
}

/** The arcs a plan holds: n matches between equal clouds, else the n + m − 1 of a tree. */
NUMKONG_INLINE nk_size_t nk_shapes_plan_arcs_serial_(nk_size_t rows, nk_size_t columns) {
    return rows == columns ? rows : rows + columns - 1;
}

/** The row and column of a plan's arc, returning its flow: a match of an assignment between equal
 *  clouds, else the arc from a tree node to its parent. */
NUMKONG_INLINE nk_u32_t nk_shapes_plan_arc_serial_(nk_u32_t const *tree, nk_size_t tree_stride, nk_size_t rows,
                                                   nk_size_t columns, nk_size_t arc, nk_size_t *row,
                                                   nk_size_t *column) {
    if (rows == columns) {
        *row = arc, *column = tree[arc];
        return (nk_u32_t)columns;
    }
    nk_size_t const node = arc + 1;
    *row = node < rows ? node : tree[node], *column = (node < rows ? tree[node] : node) - rows;
    return tree[tree_stride + node];
}

/** The potentials, reduced costs and tolerances of f16 transport: 64-bit fixed point on the pair's
 *  grid, where every sum is exact. */
typedef nk_i64_t nk_shapes_state_f16_t;

/** The potentials, reduced costs and tolerances of f32 and f64 transport. */
typedef nk_f64_t nk_shapes_state_f64_t;

/** The infinity of f16 transport's state, which a distance, a closed column's mark and a reduced
 *  cost sum under. */
NUMKONG_INLINE nk_i64_t nk_shapes_infinity_f16_serial_(void) { return NUMKONG_I64_MAX / 4; }

/** The infinity of f32 and f64 transport's state. */
NUMKONG_INLINE nk_f64_t nk_shapes_infinity_f64_serial_(void) { return NUMKONG_F64_INF; }

/** The transport workspace for clouds of up to @p row_points and @p column_points: the widened row
 *  and column points and the rotated column points, each as x, y and z arrays @c points_stride
 *  apart; the tree's parent, flow, depth, first child, next and previous sibling arrays,
 *  @c tree_stride apart, with their potentials in the math type's state and the low parts
 *  compensated walks keep after them; and the best proper and improper plans as row, column and
 *  flow arrays, @c plan_stride apart. The Gromov-Wasserstein matrices follow, in @c gromov_bytes,
 *  with 8 bytes a cell: the dense plan, its gradient and a vertex's gradient, @c matrix_stride
 *  apart for @p row_points × @p column_points, then one block of @p row_points² + @p column_points²
 *  for the distances within each cloud. Its layout function carves one when given memory, leaving
 *  null views without it, and returns the bytes up to the matrices either way. An f16 pair lays its
 *  grid in @c cost_scale and @c cost_cap, as its state is 64-bit fixed point. One transport solve
 *  of the network simplex, shared by every capability, which prices the tiles it hands out. An arc
 *  costs ‖aᵢ − R × bⱼ‖² between the row points and the rotated column points, or −Gᵢⱼ when a
 *  Gromov-Wasserstein gradient is given, for the exact plan between uniform weights as integer
 *  masses, each of n row points supplying m units and each of m column points taking n. A solve
 *  starts from the tree in the workspace, a northwest corner or the last solve's plan, and
 *  recomputes its potentials. Costs round in the math type, but potentials and reduced costs stay
 *  in its state, exact 64-bit fixed point on the pair's grid for f16 clouds and f64 for the rest,
 *  so the duals solve the LP of those rounded costs down to the tolerance, where f32 ones would
 *  stop short of near-ties. A tile is @c tile consecutive columns of @c row from @c column, in
 *  row-major order from a cursor that survives pivots, and a block of √(n × m) arcs, at least 10,
 *  may span tiles. Pricing keeps the first least reduced cost across tiles in @c entering_cost,
 *  which also carries the arc's coordinates. A block that found one is priced again from
 *  @c block_row and @c block_column up to it, below @c tie_cost, its cost plus the tolerance, so
 *  the first arc within the tolerance of the block's least enters, as in every solver, and no
 *  rounding orders tied arcs. @c ties counts the second pass's stages: by tiles, then arc by arc
 *  through a tile that held a tied arc. Pivots shift potentials in place, so for @c f64 clouds a
 *  certifying sweep follows, from compensated potentials walked afresh after each pivot, which
 *  @c pivots counts between walks, and @c shipped sums the mass moved. One assignment between equal
 *  clouds by successive shortest paths, shared by every capability, which relaxes the rows it hands
 *  out in its own lanes. Each of n row points ships to one column point over arcs that cost as the
 *  network simplex's do. Row and column potentials u and v keep every reduced cost c − u − v at
 *  zero or above, and a match's at zero. A solve first prices each row from u = 0 with every column
 *  open, taking its least c − v as u, releasing a match that another column undercuts by more than
 *  the tolerance and matching a free row to its least column while that is free; so the same pass
 *  seeds a first solve, where nothing is matched, and repairs a later one after the costs moved.
 *  Each row left free then runs Dijkstra over the reduced costs, relaxing the rows it reaches
 *  through the columns it closes until it closes a free one, lifts the potentials of all it reached
 *  by their distance below that column's and matches along the path back. @c shipped counts the
 *  matches a solve made. The state lies over a transport workspace: u, v, the distances and an
 *  infinity per closed column in its potentials, @c points_stride apart, and in the tree's arrays,
 *  as 64-bit lanes, the matches of rows and of columns, the closed columns in order and the row
 *  each column was reached from. */
#define nk_define_shapes_workspace_(input_type, math_type, count_type)                                                 \
    typedef struct nk_shapes_workspace_##input_type##_serial_t {                                                       \
        nk_##math_type##_t *row_points, *column_points, *rotated_points;                                               \
        nk_shapes_state_##input_type##_t *matrices, *potential;                                                        \
        nk_u32_t *tree, *proper_plan, *improper_plan;                                                                  \
        nk_size_t points_stride, tree_stride, plan_stride, matrix_stride, gromov_bytes;                                \
        nk_f32_t cost_scale, cost_cap;                                                                                 \
    } nk_shapes_workspace_##input_type##_serial_t;                                                                     \
    NUMKONG_INLINE nk_size_t nk_shapes_workspace_##input_type##_serial_(                                               \
        nk_size_t row_points, nk_size_t column_points, nk_u8_t *workspace,                                             \
        nk_shapes_workspace_##input_type##_serial_t *views) {                                                          \
        nk_size_t const points = row_points > column_points ? row_points : column_points;                              \
        nk_size_t const points_bytes = nk_size_round_up_to_multiple_(3 * points * sizeof(nk_##math_type##_t),          \
                                                                     nk_shapes_alignment_k);                           \
        nk_size_t const nodes_bytes = nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t),                     \
                                                                    nk_shapes_alignment_k);                            \
        nk_size_t const potential_bytes = nk_size_round_up_to_multiple_(                                               \
            4 * points * sizeof(nk_shapes_state_##input_type##_t), nk_shapes_alignment_k);                             \
        nk_size_t const plan_bytes = nk_size_round_up_to_multiple_((points ? 2 * points - 1 : 0) * sizeof(nk_u32_t),   \
                                                                   nk_shapes_alignment_k);                             \
        nk_size_t const matrix_bytes = nk_size_round_up_to_multiple_(                                                  \
            row_points * column_points * sizeof(nk_shapes_state_##input_type##_t), nk_shapes_alignment_k);             \
        nk_size_t const distances_bytes = nk_size_round_up_to_multiple_(                                               \
            (row_points * row_points + column_points * column_points) * sizeof(nk_shapes_state_##input_type##_t),      \
            nk_shapes_alignment_k);                                                                                    \
        nk_size_t const transport_bytes = 3 * points_bytes + 6 * nodes_bytes + potential_bytes + 6 * plan_bytes;       \
        views->points_stride = points, views->tree_stride = nodes_bytes / sizeof(nk_u32_t);                            \
        views->plan_stride = plan_bytes / sizeof(nk_u32_t);                                                            \
        views->matrix_stride = matrix_bytes / sizeof(nk_shapes_state_##input_type##_t);                                \
        views->gromov_bytes = 3 * matrix_bytes + distances_bytes;                                                      \
        views->row_points = views->column_points = views->rotated_points = NUMKONG_NULL;                               \
        views->matrices = views->potential = NUMKONG_NULL;                                                             \
        views->tree = views->proper_plan = views->improper_plan = NUMKONG_NULL;                                        \
        if (!workspace) return transport_bytes;                                                                        \
        /* The order matters, as tile tail lanes read past rotated_points, potential and G */                          \
        views->row_points = (nk_##math_type##_t *)workspace;                                                           \
        views->column_points = (nk_##math_type##_t *)(workspace + points_bytes);                                       \
        views->rotated_points = (nk_##math_type##_t *)(workspace + 2 * points_bytes);                                  \
        views->tree = (nk_u32_t *)(workspace + 3 * points_bytes);                                                      \
        views->potential = (nk_shapes_state_##input_type##_t *)(workspace + 3 * points_bytes + 6 * nodes_bytes);       \
        views->proper_plan = (nk_u32_t *)(workspace + 3 * points_bytes + 6 * nodes_bytes + potential_bytes);           \
        views->improper_plan = views->proper_plan + 3 * views->plan_stride;                                            \
        views->matrices = (nk_shapes_state_##input_type##_t *)(workspace + transport_bytes);                           \
        return transport_bytes;                                                                                        \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_shapes_transport_views_##input_type##_serial_(                                       \
        nk_shapes_packs_t a_packed, nk_size_t rows, nk_shapes_packs_t b_packed, nk_size_t columns,                     \
        nk_size_t row_points, nk_size_t column_points, void *workspace, nk_size_t workspace_bytes, int with_matrices,  \
        nk_shapes_workspace_##input_type##_serial_t *views) {                                                          \
        if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;          \
        nk_size_t const transport_bytes = nk_shapes_workspace_##input_type##_serial_(row_points, column_points,        \
                                                                                     NUMKONG_NULL, views);             \
        if (workspace_bytes < transport_bytes + (with_matrices ? views->gromov_bytes : 0))                             \
            return nk_unexpected_dimensions_k;                                                                         \
        nk_shapes_workspace_##input_type##_serial_(row_points, column_points, (nk_u8_t *)workspace, views);            \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    typedef struct nk_shapes_pair_##input_type##_serial_t {                                                            \
        void const *row_packed, *column_packed;                                                                        \
        nk_size_t rows, columns;                                                                                       \
        nk_##math_type##_t inner[9], unit, factors[2];                                                                 \
        nk_shapes_state_##input_type##_t tolerance;                                                                    \
        int swapped;                                                                                                   \
    } nk_shapes_pair_##input_type##_serial_t;                                                                          \
    NUMKONG_INLINE void nk_shapes_pair_rotation_##input_type##_serial_(                                                \
        nk_shapes_pair_##input_type##_serial_t const *pair, nk_f32_t *output) {                                        \
        nk_##math_type##_t pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                             \
        if (pair->rows && pair->columns)                                                                               \
            nk_shapes_rotation_##math_type##_serial_(                                                                  \
                ((nk_shapes_packed_header_##math_type##_t const *)pair->row_packed)->frame, pair->inner,               \
                ((nk_shapes_packed_header_##math_type##_t const *)pair->column_packed)->frame, pair_rotation);         \
        for (int cell = 0; cell != 9; ++cell)                                                                          \
            output[cell] = (nk_f32_t)pair_rotation[pair->swapped ? cell % 3 * 3 + cell / 3 : cell];                    \
    }                                                                                                                  \
    typedef struct nk_shapes_simplex_##input_type##_serial_t {                                                         \
        nk_u32_t *tree;                                                                                                \
        nk_shapes_state_##input_type##_t *potential;                                                                   \
        nk_size_t tree_stride, rows, columns;                                                                          \
        nk_size_t block, block_remaining, scanned;                                                                     \
        nk_size_t row, column, tile;                                                                                   \
        nk_shapes_state_##input_type##_t tolerance, entering_cost;                                                     \
        nk_size_t entering_row, entering_column;                                                                       \
        nk_size_t block_row, block_column, resume_row, resume_column;                                                  \
        nk_shapes_state_##input_type##_t least_cost, tie_cost;                                                         \
        nk_u32_t shipped, pivots;                                                                                      \
        int ties;                                                                                                      \
    } nk_shapes_simplex_##input_type##_serial_t;                                                                       \
    /* Walks a tree from its root, turning each node's @p potential entry from the cost of its arc                     \
     *  to its parent into that node's potential. */                                                                   \
    NUMKONG_INLINE void nk_shapes_tree_potentials_##input_type##_serial_(                                              \
        nk_u32_t const *tree, nk_size_t tree_stride, nk_shapes_state_##input_type##_t *potential, nk_size_t rows) {    \
        nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = (nk_u32_t)rows;                                              \
        nk_u32_t const *parent = tree, *first_child = tree + 3 * tree_stride, *next_sibling = tree + 4 * tree_stride;  \
        nk_u32_t node = 0;                                                                                             \
        potential[0] = 0;                                                                                              \
        for (;;) {                                                                                                     \
            if (first_child[node] != no_node) node = first_child[node];                                                \
            else {                                                                                                     \
                while (node && next_sibling[node] == no_node) node = parent[node];                                     \
                if (!node) return;                                                                                     \
                node = next_sibling[node];                                                                             \
            }                                                                                                          \
            nk_u32_t const above = parent[node];                                                                       \
            potential[node] = node < row_nodes ? potential[above] + potential[node]                                    \
                                               : potential[above] - potential[node];                                   \
        }                                                                                                              \
    }                                                                                                                  \
    /* Opens a solve on a tree, before its first sweep. */                                                             \
    NUMKONG_INLINE void nk_shapes_simplex_start_##input_type##_serial_(                                                \
        nk_shapes_simplex_##input_type##_serial_t *simplex, nk_u32_t *tree, nk_size_t tree_stride,                     \
        nk_shapes_state_##input_type##_t *potential, nk_size_t rows, nk_size_t columns,                                \
        nk_shapes_state_##input_type##_t tolerance) {                                                                  \
        nk_size_t const arcs = rows * columns;                                                                         \
        nk_size_t block = 10;                                                                                          \
        while (block * block < arcs) ++block;                                                                          \
        simplex->tree = tree, simplex->potential = potential;                                                          \
        simplex->tree_stride = tree_stride, simplex->rows = rows, simplex->columns = columns;                          \
        simplex->block = block, simplex->block_remaining = 0, simplex->scanned = 0;                                    \
        simplex->row = 0, simplex->column = 0, simplex->tile = 0;                                                      \
        simplex->tolerance = tolerance, simplex->entering_cost = -tolerance;                                           \
        simplex->entering_row = 0, simplex->entering_column = 0, simplex->ties = 0;                                    \
        simplex->shipped = 0, simplex->pivots = 0;                                                                     \
    }                                                                                                                  \
    /* Brings the priced entering arc into the tree, cuts the blocking one and updates the depths                      \
     *  and potentials of the subtree it cut off. Returns the mass it moved around the cycle. */                       \
    NUMKONG_INLINE nk_u32_t nk_shapes_simplex_pivot_##input_type##_serial_(                                            \
        nk_shapes_simplex_##input_type##_serial_t const *simplex) {                                                    \
        nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = (nk_u32_t)simplex->rows;                                     \
        nk_u32_t *tree = simplex->tree;                                                                                \
        nk_size_t const tree_stride = simplex->tree_stride;                                                            \
        nk_u32_t *parent = tree, *flow = tree + tree_stride, *depth = tree + 2 * tree_stride;                          \
        nk_u32_t const *first_child = tree + 3 * tree_stride, *next_sibling = tree + 4 * tree_stride;                  \
        nk_shapes_state_##input_type##_t *potential = simplex->potential;                                              \
        nk_u32_t const row_node = (nk_u32_t)simplex->entering_row;                                                     \
        nk_u32_t const column_node = (nk_u32_t)(simplex->rows + simplex->entering_column);                             \
        nk_u32_t row_side = row_node, column_side = column_node;                                                       \
        while (row_side != column_side) {                                                                              \
            if (depth[row_side] > depth[column_side]) row_side = parent[row_side];                                     \
            else if (depth[column_side] > depth[row_side]) column_side = parent[column_side];                          \
            else row_side = parent[row_side], column_side = parent[column_side];                                       \
        }                                                                                                              \
        nk_u32_t const join = row_side;                                                                                \
        /* Cunningham's rule: the last blocking arc around join → row → column → join */                               \
        nk_u32_t row_side_flow = no_node, row_side_leaving = no_node;                                                  \
        nk_u32_t column_side_flow = no_node, column_side_leaving = no_node;                                            \
        for (nk_u32_t node = row_node; node != join; node = parent[node])                                              \
            if (node < row_nodes && flow[node] < row_side_flow) row_side_flow = flow[node], row_side_leaving = node;   \
        for (nk_u32_t node = column_node; node != join; node = parent[node])                                           \
            if (node >= row_nodes && flow[node] <= column_side_flow)                                                   \
                column_side_flow = flow[node], column_side_leaving = node;                                             \
        int const leaves_column_side = column_side_flow <= row_side_flow;                                              \
        nk_u32_t const delta = leaves_column_side ? column_side_flow : row_side_flow;                                  \
        nk_u32_t const leaving = leaves_column_side ? column_side_leaving : row_side_leaving;                          \
        for (nk_u32_t node = row_node; node != join; node = parent[node])                                              \
            flow[node] = node < row_nodes ? flow[node] - delta : flow[node] + delta;                                   \
        for (nk_u32_t node = column_node; node != join; node = parent[node])                                           \
            flow[node] = node < row_nodes ? flow[node] + delta : flow[node] - delta;                                   \
        /* The subtree cut off by the leaving arc hangs from the entering one, path reversed */                        \
        nk_u32_t const moved_root = leaves_column_side ? column_node : row_node;                                       \
        nk_u32_t const anchor = leaves_column_side ? row_node : column_node;                                           \
        nk_shapes_state_##input_type##_t const shift = leaves_column_side ? -simplex->entering_cost                    \
                                                                          : simplex->entering_cost;                    \
        nk_u32_t node = moved_root, new_parent = anchor, carried_flow = delta;                                         \
        for (;;) {                                                                                                     \
            nk_u32_t const old_parent = parent[node], old_flow = flow[node];                                           \
            nk_shapes_detach_child_serial_(tree, tree_stride, old_parent, node);                                       \
            parent[node] = new_parent, flow[node] = carried_flow;                                                      \
            nk_shapes_attach_child_serial_(tree, tree_stride, new_parent, node);                                       \
            if (node == leaving) break;                                                                                \
            new_parent = node, carried_flow = old_flow, node = old_parent;                                             \
        }                                                                                                              \
        depth[moved_root] = depth[anchor] + 1, potential[moved_root] += shift;                                         \
        node = moved_root;                                                                                             \
        for (;;) {                                                                                                     \
            if (first_child[node] != no_node) node = first_child[node];                                                \
            else {                                                                                                     \
                while (node != moved_root && next_sibling[node] == no_node) node = parent[node];                       \
                if (node == moved_root) break;                                                                         \
                node = next_sibling[node];                                                                             \
            }                                                                                                          \
            depth[node] = depth[parent[node]] + 1, potential[node] += shift;                                           \
        }                                                                                                              \
        return delta;                                                                                                  \
    }                                                                                                                  \
    /* Moves past the last tile and hands out the next one, pricing any block that found an entering                   \
     *  arc again before it pivots. Returns 0 once a sweep of every arc finds none. */                                 \
    NUMKONG_INLINE int nk_shapes_simplex_next_tile_##input_type##_serial_(                                             \
        nk_shapes_simplex_##input_type##_serial_t *simplex) {                                                          \
        nk_size_t const columns = simplex->columns, arcs = simplex->rows * columns;                                    \
        if (simplex->ties == 1 && simplex->entering_cost < simplex->tie_cost)                                          \
            simplex->ties = 2, simplex->tile = 0, simplex->entering_cost = simplex->tie_cost;                          \
        simplex->column += simplex->tile;                                                                              \
        if (simplex->column == columns)                                                                                \
            simplex->column = 0, simplex->row = simplex->row + 1 == simplex->rows ? 0 : simplex->row + 1;              \
        if (!simplex->ties && !simplex->block_remaining && simplex->entering_cost < -simplex->tolerance) {             \
            simplex->least_cost = simplex->entering_cost,                                                              \
            simplex->tie_cost = simplex->entering_cost + simplex->tolerance;                                           \
            simplex->entering_cost = simplex->tie_cost, simplex->ties = 1;                                             \
            simplex->resume_row = simplex->row, simplex->resume_column = simplex->column;                              \
            simplex->row = simplex->block_row, simplex->column = simplex->block_column;                                \
        }                                                                                                              \
        if (simplex->ties) {                                                                                           \
            int const tied = simplex->entering_cost < simplex->tie_cost;                                               \
            int const on_least_row = simplex->ties == 1 && simplex->row == simplex->entering_row;                      \
            if (!tied && !(on_least_row && simplex->column == simplex->entering_column)) {                             \
                nk_size_t tile = columns - simplex->column;                                                            \
                if (simplex->ties == 2) tile = 1;                                                                      \
                else if (on_least_row && simplex->column < simplex->entering_column)                                   \
                    tile = simplex->entering_column - simplex->column;                                                 \
                simplex->tile = tile;                                                                                  \
                return 1;                                                                                              \
            }                                                                                                          \
            if (!tied) simplex->entering_cost = simplex->least_cost;                                                   \
            simplex->shipped = nk_saturating_add_u32_serial_(simplex->shipped,                                         \
                                                             nk_shapes_simplex_pivot_##input_type##_serial_(simplex)); \
            ++simplex->pivots;                                                                                         \
            simplex->row = simplex->resume_row, simplex->column = simplex->resume_column, simplex->ties = 0;           \
            simplex->entering_cost = -simplex->tolerance, simplex->scanned = 0;                                        \
        }                                                                                                              \
        if (!simplex->block_remaining) {                                                                               \
            if (simplex->scanned == arcs) return 0;                                                                    \
            nk_size_t const unscanned = arcs - simplex->scanned;                                                       \
            simplex->block_remaining = unscanned > simplex->block ? simplex->block : unscanned;                        \
            simplex->scanned += simplex->block_remaining;                                                              \
            simplex->block_row = simplex->row, simplex->block_column = simplex->column;                                \
        }                                                                                                              \
        nk_size_t const row_remaining = columns - simplex->column;                                                     \
        simplex->tile = row_remaining < simplex->block_remaining ? row_remaining : simplex->block_remaining;           \
        simplex->block_remaining -= simplex->tile;                                                                     \
        return 1;                                                                                                      \
    }                                                                                                                  \
    /* Empties the assignment between equal clouds of @p points over a workspace's tree and                            \
     *  potentials, with every column potential at @p floor, which no arc's cost falls below. */                       \
    NUMKONG_INLINE void nk_shapes_assignment_open_##input_type##_serial_(                                              \
        nk_u32_t *tree, nk_size_t tree_stride, nk_shapes_state_##input_type##_t *potential, nk_size_t points_stride,   \
        nk_size_t points, nk_shapes_state_##input_type##_t floor) {                                                    \
        for (nk_size_t point = 0; point != points; ++point)                                                            \
            tree[point] = tree[tree_stride + point] = 0xFFFFFFFFu, potential[points_stride + point] = floor;           \
    }                                                                                                                  \
    typedef struct nk_shapes_assignment_##input_type##_serial_t {                                                      \
        nk_shapes_state_##input_type##_t *row_potentials, *column_potentials, *distances, *closed;                     \
        nk_u64_t *reached_from;                                                                                        \
        nk_u32_t *row_matches, *column_matches, *closed_columns;                                                       \
        nk_size_t points, priced, cursor, row, source, closed_count, nearest_column;                                   \
        nk_shapes_state_##input_type##_t tolerance, base, nearest;                                                     \
        nk_u32_t shipped, sweep_shipped;                                                                               \
    } nk_shapes_assignment_##input_type##_serial_t;                                                                    \
    /* Opens a solve on the assignment in a workspace, before its first row. */                                        \
    NUMKONG_INLINE void nk_shapes_assignment_start_##input_type##_serial_(                                             \
        nk_shapes_assignment_##input_type##_serial_t *assignment, nk_u32_t *tree, nk_size_t tree_stride,               \
        nk_shapes_state_##input_type##_t *potential, nk_size_t points_stride, nk_size_t points,                        \
        nk_shapes_state_##input_type##_t tolerance) {                                                                  \
        assignment->row_potentials = potential, assignment->column_potentials = potential + points_stride;             \
        assignment->distances = potential + 2 * points_stride, assignment->closed = potential + 3 * points_stride;     \
        assignment->row_matches = tree, assignment->column_matches = tree + tree_stride;                               \
        assignment->closed_columns = tree + 2 * tree_stride,                                                           \
        assignment->reached_from = (nk_u64_t *)(tree + 3 * tree_stride);                                               \
        assignment->points = points, assignment->priced = 0, assignment->row = assignment->source = points;            \
        assignment->tolerance = tolerance, assignment->shipped = assignment->sweep_shipped = 0;                        \
        for (nk_size_t column = 0; column != points; ++column) assignment->closed[column] = 0;                         \
    }                                                                                                                  \
    /* Takes the last relaxed row's nearest column and names the next row to relax at @c base, or                      \
     *  returns 0 once every row is matched. */                                                                        \
    NUMKONG_INLINE int nk_shapes_assignment_next_row_##input_type##_serial_(                                           \
        nk_shapes_assignment_##input_type##_serial_t *assignment) {                                                    \
        nk_u32_t const free_node = 0xFFFFFFFFu;                                                                        \
        nk_size_t const points = assignment->points;                                                                   \
        nk_shapes_state_##input_type##_t *distances = assignment->distances;                                           \
        nk_u32_t *row_matches = assignment->row_matches, *column_matches = assignment->column_matches;                 \
        if (assignment->priced != points) {                                                                            \
            if (assignment->row != points) {                                                                           \
                nk_size_t const row = assignment->row, least_column = assignment->nearest_column;                      \
                nk_u32_t const matched = row_matches[row];                                                             \
                assignment->row_potentials[row] = assignment->nearest;                                                 \
                if (matched != free_node && distances[matched] - assignment->nearest > assignment->tolerance)          \
                    row_matches[row] = column_matches[matched] = free_node;                                            \
                if (row_matches[row] == free_node && column_matches[least_column] == free_node) {                      \
                    row_matches[row] = (nk_u32_t)least_column, column_matches[least_column] = (nk_u32_t)row;           \
                    ++assignment->shipped, ++assignment->sweep_shipped;                                                \
                }                                                                                                      \
                ++assignment->priced;                                                                                  \
            }                                                                                                          \
            if (assignment->priced != points) {                                                                        \
                assignment->row = assignment->priced, assignment->base = 0;                                            \
                assignment->row_potentials[assignment->row] = 0;                                                       \
                for (nk_size_t column = 0; column != points; ++column)                                                 \
                    distances[column] = nk_shapes_infinity_##input_type##_serial_();                                   \
                return 1;                                                                                              \
            }                                                                                                          \
            assignment->cursor = 0;                                                                                    \
        }                                                                                                              \
        if (assignment->source != points) {                                                                            \
            nk_size_t const source = assignment->source;                                                               \
            nk_size_t column = assignment->nearest_column;                                                             \
            if (!(assignment->nearest < nk_shapes_infinity_##input_type##_serial_())) {                                \
                /* Costs that compare with nothing, as NaN points give, still match the source */                      \
                for (column = 0; column_matches[column] != free_node;) ++column;                                       \
                assignment->reached_from[column] = source;                                                             \
            }                                                                                                          \
            assignment->closed[column] = nk_shapes_infinity_##input_type##_serial_();                                  \
            assignment->closed_columns[assignment->closed_count++] = (nk_u32_t)column;                                 \
            if (column_matches[column] != free_node) {                                                                 \
                assignment->row = column_matches[column], assignment->base = assignment->nearest;                      \
                return 1;                                                                                              \
            }                                                                                                          \
            nk_shapes_state_##input_type##_t const lift = assignment->nearest;                                         \
            for (nk_size_t closing = 0; closing != assignment->closed_count; ++closing) {                              \
                nk_u32_t const closed_column = assignment->closed_columns[closing];                                    \
                nk_shapes_state_##input_type##_t const delta = lift - distances[closed_column];                        \
                assignment->column_potentials[closed_column] -= delta, assignment->closed[closed_column] = 0;          \
                if (column_matches[closed_column] != free_node)                                                        \
                    assignment->row_potentials[column_matches[closed_column]] += delta;                                \
            }                                                                                                          \
            assignment->row_potentials[source] += lift;                                                                \
            for (;;) {                                                                                                 \
                nk_u32_t const row = (nk_u32_t)assignment->reached_from[column], previous = row_matches[row];          \
                row_matches[row] = (nk_u32_t)column, column_matches[column] = row;                                     \
                if (row == source) break;                                                                              \
                column = previous;                                                                                     \
            }                                                                                                          \
            ++assignment->shipped, ++assignment->sweep_shipped, assignment->source = points;                           \
        }                                                                                                              \
        while (assignment->cursor != points && row_matches[assignment->cursor] != free_node) ++assignment->cursor;     \
        if (assignment->cursor == points) return 0;                                                                    \
        assignment->row = assignment->source = assignment->cursor, assignment->base = 0, assignment->closed_count = 0; \
        for (nk_size_t column = 0; column != points; ++column)                                                         \
            distances[column] = nk_shapes_infinity_##input_type##_serial_();                                           \
        return 1;                                                                                                      \
    }

nk_define_shapes_workspace_(f16, f32, u32)
nk_define_shapes_workspace_(f64, f64, u64)

/** An F32 cost on an f16 pair's grid: capped, with NaN at the cap, scaled by the grid's power of
 *  two and truncated, all exact. */
NUMKONG_INLINE nk_i64_t nk_shapes_fixed_cost_f16_serial_(nk_shapes_workspace_f16_serial_t const *views, nk_f32_t cost) {
    nk_f32_t const capped = cost < views->cost_cap ? cost : views->cost_cap;
    return (nk_i64_t)(capped * views->cost_scale);
}

/** Lays the grid of an f16 pair whose radii sum to the root of @p reach_squared, and returns the
 *  pricing tolerance of @p roundings, each 2⁻⁵¹ of that square, on it. The grid is the 64-bit
 *  fixed point that transport sums costs in exactly: a cost times 2^grid_exponent, truncated. A
 *  cost up to that square lies under 2^(reach_exponent + 1), and the cap, 2^(reach_exponent + 2),
 *  above it. An exponent of 58 − point_bits − reach_exponent puts the cap at 2^(60 − point_bits),
 *  so as the count of @p points is under 2^point_bits, no potential, distance or reduced cost
 *  passes 2⁶¹. Zero radii would pass F32's largest power of two, 2¹²⁷, and stop there. */
NUMKONG_INLINE nk_i64_t nk_shapes_pair_tolerance_f16_serial_(nk_shapes_workspace_f16_serial_t *views,
                                                             nk_f32_t reach_squared, nk_size_t points,
                                                             nk_size_t roundings) {
    int point_bits = 2;
    while (points >> point_bits) ++point_bits;
    int const reach_exponent = nk_f32_exponent_serial_(reach_squared);
    int const grid_exponent = nk_min_of_two(58 - point_bits - reach_exponent, 127);
    views->cost_scale = nk_f32_power_of_two_serial_(grid_exponent);
    views->cost_cap = nk_f32_power_of_two_serial_(nk_min_of_two(reach_exponent + 2, 127));
    return (nk_shapes_fixed_cost_f16_serial_(views, reach_squared) * (nk_i64_t)roundings) >> 51;
}

NUMKONG_INLINE nk_f64_t nk_shapes_pair_tolerance_f64_serial_(nk_shapes_workspace_f64_serial_t *views,
                                                             nk_f64_t reach_squared, nk_size_t points,
                                                             nk_size_t roundings) {
    nk_unused_(views), nk_unused_(points);
    return reach_squared * (nk_f64_t)roundings * nk_accumulation_error_bound(nk_f64_k);
}

/** Like @c nk_shapes_tree_potentials_f64_serial_ with each path's sum compensated, for @c f64
 *  clouds: the low parts of the @p rows + @p columns potentials follow them. */
NUMKONG_INLINE void nk_shapes_tree_potentials_compensated_serial_(nk_u32_t const *tree, nk_size_t tree_stride,
                                                                  nk_f64_t *potential, nk_size_t rows,
                                                                  nk_size_t columns) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = (nk_u32_t)rows;
    nk_u32_t const *parent = tree, *first_child = tree + 3 * tree_stride, *next_sibling = tree + 4 * tree_stride;
    nk_f64_t *compensation = potential + rows + columns;
    nk_u32_t node = 0;
    potential[0] = 0, compensation[0] = 0;
    for (;;) {
        if (first_child[node] != no_node) node = first_child[node];
        else {
            while (node && next_sibling[node] == no_node) node = parent[node];
            if (!node) return;
            node = next_sibling[node];
        }
        nk_u32_t const above = parent[node];
        nk_f64_t const arc_cost = node < row_nodes ? potential[node] : -potential[node];
        potential[node] = potential[above], compensation[node] = compensation[above];
        nk_f64_two_sum_serial_(&potential[node], &compensation[node], arc_cost);
    }
}

/** For @c f64 clouds, whose lifts round past the tolerance: 1 after a sweep that matched anything,
 *  whose rows the caller prices again from the plan it left, or 0 once pricing kept every match. */
NUMKONG_INLINE int nk_shapes_assignment_next_sweep_f64_serial_(nk_shapes_assignment_f64_serial_t *assignment) {
    if (!assignment->sweep_shipped) return 0;
    assignment->sweep_shipped = 0, assignment->priced = 0, assignment->row = assignment->points;
    return 1;
}

/** What a resumable transport search asks its caller for between calls of its @c next: a solve by
 *  the network simplex from the tree in the workspace, a solve by shortest paths from the
 *  assignment in it, or a Frank-Wolfe step of the dense plan and its gradient. */
enum { nk_shapes_solve_simplex_k = 1, nk_shapes_solve_assignment_k, nk_shapes_plan_step_k };

/** An arc's squared distance between a row point and a rotated column point in the math type. */
NUMKONG_INLINE nk_f32_t nk_shapes_point_cost_f16_serial_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t row,
                                                         nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const delta_x = views->row_points[row] - views->rotated_points[column];
    nk_f32_t const delta_y = views->row_points[stride + row] - views->rotated_points[stride + column];
    nk_f32_t const delta_z = views->row_points[2 * stride + row] - views->rotated_points[2 * stride + column];
    return delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
}

NUMKONG_INLINE nk_f64_t nk_shapes_point_cost_f64_serial_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t row,
                                                         nk_size_t column) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const delta_x = views->row_points[row] - views->rotated_points[column];
    nk_f64_t const delta_y = views->row_points[stride + row] - views->rotated_points[stride + column];
    nk_f64_t const delta_z = views->row_points[2 * stride + row] - views->rotated_points[2 * stride + column];
    return delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
}

/** Writes each tree node's arc cost, for @c nk_shapes_tree_potentials_f16_serial_ to sum up. */
NUMKONG_INLINE void nk_shapes_tree_costs_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                     nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_fixed_cost_f16_serial_(
                                                views, nk_shapes_point_cost_f16_serial_(views, row, column));
    }
}

NUMKONG_INLINE void nk_shapes_tree_costs_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                     nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        views->potential[node] = gradient ? -gradient[row * columns + column]
                                          : nk_shapes_point_cost_f64_serial_(views, row, column);
    }
}

/** Scans a tile arc by arc, keeping the first least reduced cost below @p entering_cost. */
NUMKONG_INLINE void nk_shapes_price_tile_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                     nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                     nk_size_t row, nk_size_t column, nk_size_t tile,
                                                     nk_i64_t *entering_cost, nk_size_t *entering_row,
                                                     nk_size_t *entering_column) {
    nk_i64_t const *potential = views->potential;
    for (nk_size_t const end = column + tile; column != end; ++column) {
        nk_i64_t const arc_cost = gradient ? -gradient[row * columns + column]
                                           : nk_shapes_fixed_cost_f16_serial_(
                                                 views, nk_shapes_point_cost_f16_serial_(views, row, column));
        nk_i64_t const reduced_cost = arc_cost - potential[row] + potential[rows + column];
        if (reduced_cost < *entering_cost)
            *entering_cost = reduced_cost, *entering_row = row, *entering_column = column;
    }
}

NUMKONG_INLINE void nk_shapes_price_tile_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                     nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                     nk_size_t row, nk_size_t column, nk_size_t tile,
                                                     nk_f64_t *entering_cost, nk_size_t *entering_row,
                                                     nk_size_t *entering_column) {
    nk_f64_t const *potential = views->potential;
    for (nk_size_t const end = column + tile; column != end; ++column) {
        nk_f64_t const arc_cost = gradient ? -gradient[row * columns + column]
                                           : nk_shapes_point_cost_f64_serial_(views, row, column);
        nk_f64_t const reduced_cost = arc_cost - potential[row] + potential[rows + column];
        if (reduced_cost < *entering_cost)
            *entering_cost = reduced_cost, *entering_row = row, *entering_column = column;
    }
}

/** Like @c nk_shapes_price_tile_f64_serial_ with reduced costs compensated, for @c f64 clouds. */
NUMKONG_INLINE void nk_shapes_price_tile_compensated_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                 nk_f64_t const *gradient, nk_size_t rows,
                                                                 nk_size_t columns, nk_size_t row, nk_size_t column,
                                                                 nk_size_t tile, nk_f64_t *entering_cost,
                                                                 nk_size_t *entering_row, nk_size_t *entering_column) {
    nk_f64_t const *potential = views->potential, *compensation = views->potential + rows + columns;
    for (nk_size_t const end = column + tile; column != end; ++column) {
        nk_f64_t reduced_cost = gradient ? -gradient[row * columns + column]
                                         : nk_shapes_point_cost_f64_serial_(views, row, column);
        nk_f64_t reduced_compensation = compensation[rows + column] - compensation[row];
        nk_f64_two_sum_serial_(&reduced_cost, &reduced_compensation, -potential[row]);
        nk_f64_two_sum_serial_(&reduced_cost, &reduced_compensation, potential[rows + column]);
        reduced_cost += reduced_compensation;
        if (reduced_cost < *entering_cost)
            *entering_cost = reduced_cost, *entering_row = row, *entering_column = column;
    }
}

/** Solves transport over the workspace's points, or over @p gradient when it is given, down to the
 *  absolute @p tolerance. Returns the mass it moved, zero when the plan it began with stands. */
NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                              nk_i64_t const *gradient, nk_size_t rows,
                                                              nk_size_t columns, nk_i64_t tolerance) {
    nk_shapes_simplex_f16_serial_t simplex;
    nk_shapes_simplex_start_f16_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    // One sweep suffices, as pivots keep fixed-point potentials exact
    nk_shapes_tree_costs_f16_serial_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f16_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f16_serial_(&simplex))
        nk_shapes_price_tile_f16_serial_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                         &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                              nk_f64_t const *gradient, nk_size_t rows,
                                                              nk_size_t columns, nk_f64_t tolerance) {
    nk_shapes_simplex_f64_serial_t simplex;
    nk_shapes_simplex_start_f64_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    nk_shapes_tree_costs_f64_serial_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f64_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex))
        nk_shapes_price_tile_f64_serial_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                         &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    return simplex.shipped;
}

/** Like @c nk_shapes_network_simplex_f64_serial_ with the plan certified in compensated sums, for
 *  @c f64 clouds: the first sweep pivots on plain reduced costs, and the certifying sweep prices
 *  compensated from potentials walked afresh after every pivot. */
NUMKONG_INLINE nk_u32_t nk_shapes_network_simplex_compensated_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                          nk_f64_t const *gradient, nk_size_t rows,
                                                                          nk_size_t columns, nk_f64_t tolerance) {
    nk_shapes_simplex_f64_serial_t simplex;
    nk_shapes_simplex_start_f64_serial_(&simplex, views->tree, views->tree_stride, views->potential, rows, columns,
                                        tolerance);
    nk_shapes_tree_costs_f64_serial_(views, gradient, rows, columns);
    nk_shapes_tree_potentials_f64_serial_(views->tree, views->tree_stride, views->potential, rows);
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex))
        nk_shapes_price_tile_f64_serial_(views, gradient, rows, columns, simplex.row, simplex.column, simplex.tile,
                                         &simplex.entering_cost, &simplex.entering_row, &simplex.entering_column);
    // The certifying sweep runs even when plain pricing kept the plan
    simplex.scanned = 0, simplex.tile = 0, simplex.pivots = 1;
    while (nk_shapes_simplex_next_tile_f64_serial_(&simplex)) {
        // A pivot shifts only the high parts, which absorb a shift below half their ulp
        if (simplex.pivots) {
            simplex.pivots = 0;
            nk_shapes_tree_costs_f64_serial_(views, gradient, rows, columns);
            nk_shapes_tree_potentials_compensated_serial_(views->tree, views->tree_stride, views->potential, rows,
                                                          columns);
        }
        nk_shapes_price_tile_compensated_f64_serial_(views, gradient, rows, columns, simplex.row, simplex.column,
                                                     simplex.tile, &simplex.entering_cost, &simplex.entering_row,
                                                     &simplex.entering_column);
    }
    return simplex.shipped;
}

/** The mean cost of the plan in a tree. */
NUMKONG_INLINE nk_f32_t nk_shapes_tree_cost_f16_serial_(nk_shapes_workspace_f16_serial_t const *views, nk_size_t rows,
                                                        nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f32_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f32_t)flow[node] * nk_shapes_point_cost_f16_serial_(views, row, column);
    }
    return cost / (nk_f32_t)(rows * columns);
}

NUMKONG_INLINE nk_f64_t nk_shapes_tree_cost_f64_serial_(nk_shapes_workspace_f64_serial_t const *views, nk_size_t rows,
                                                        nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f64_t cost = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        cost += (nk_f64_t)flow[node] * nk_shapes_point_cost_f64_serial_(views, row, column);
    }
    return cost / (nk_f64_t)(rows * columns);
}

/** The mean cost of the plan in a tree with the sum compensated, for @c f64 clouds. */
NUMKONG_INLINE nk_f64_t nk_shapes_tree_cost_compensated_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                    nk_size_t rows, nk_size_t columns) {
    nk_u32_t const *parent = views->tree, *flow = views->tree + views->tree_stride;
    nk_f64_t cost = 0, compensation = 0;
    for (nk_size_t node = 1; node != rows + columns; ++node) {
        nk_size_t const row = node < rows ? node : parent[node];
        nk_size_t const column = (node < rows ? parent[node] : node) - rows;
        nk_dot2_f64_serial_(&cost, &compensation, (nk_f64_t)flow[node],
                            nk_shapes_point_cost_f64_serial_(views, row, column));
    }
    return (cost + compensation) / (nk_f64_t)(rows * columns);
}

/** Relaxes an assignment's columns through its @c row, reached at distance @c base: a column's
 *  distance falls to the base plus the arc's reduced cost, held at zero against rounding, and the
 *  column remembers the row. Closed columns add their infinity, so they neither fall nor win.
 *  Leaves the least open distance and its first column in @c nearest and @c nearest_column. */
NUMKONG_INLINE void nk_shapes_relax_row_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                    nk_i64_t const *gradient,
                                                    nk_shapes_assignment_f16_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row;
    nk_i64_t const row_potential = assignment->row_potentials[row], base = assignment->base;
    nk_i64_t const *column_potentials = assignment->column_potentials, *closed = assignment->closed;
    nk_i64_t *distances = assignment->distances;
    nk_i64_t nearest = nk_shapes_infinity_f16_serial_();
    nk_size_t nearest_column = 0;
    for (nk_size_t column = 0; column != points; ++column) {
        nk_i64_t const cost = gradient ? -gradient[row * points + column]
                                       : nk_shapes_fixed_cost_f16_serial_(
                                             views, nk_shapes_point_cost_f16_serial_(views, row, column));
        nk_i64_t const reduced = cost - row_potential - column_potentials[column];
        nk_i64_t const reached = base + (reduced > 0 ? reduced : 0) + closed[column];
        if (reached < distances[column]) distances[column] = reached, assignment->reached_from[column] = row;
        nk_i64_t const open_distance = distances[column] + closed[column];
        if (open_distance < nearest) nearest = open_distance, nearest_column = column;
    }
    assignment->nearest = nearest, assignment->nearest_column = nearest_column;
}

NUMKONG_INLINE void nk_shapes_relax_row_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                    nk_f64_t const *gradient,
                                                    nk_shapes_assignment_f64_serial_t *assignment) {
    nk_size_t const points = assignment->points, row = assignment->row;
    nk_f64_t const row_potential = assignment->row_potentials[row], base = assignment->base;
    nk_f64_t const *column_potentials = assignment->column_potentials, *closed = assignment->closed;
    nk_f64_t *distances = assignment->distances;
    nk_f64_t nearest = NUMKONG_F64_INF;
    nk_size_t nearest_column = 0;
    for (nk_size_t column = 0; column != points; ++column) {
        nk_f64_t const cost = gradient ? -gradient[row * points + column]
                                       : nk_shapes_point_cost_f64_serial_(views, row, column);
        nk_f64_t const reduced = cost - row_potential - column_potentials[column];
        nk_f64_t const reached = base + (reduced > 0 ? reduced : 0) + closed[column];
        if (reached < distances[column]) distances[column] = reached, assignment->reached_from[column] = row;
        nk_f64_t const open_distance = distances[column] + closed[column];
        if (open_distance < nearest) nearest = open_distance, nearest_column = column;
    }
    assignment->nearest = nearest, assignment->nearest_column = nearest_column;
}

/** Assigns equal clouds over the workspace's points, or over @p gradient when it is given, by
 *  successive shortest paths from the assignment in the workspace. Returns the matches it made,
 *  zero when the plan it began with stands. */
NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                            nk_i64_t const *gradient, nk_size_t points,
                                                            nk_i64_t tolerance) {
    nk_shapes_assignment_f16_serial_t assignment;
    nk_shapes_assignment_start_f16_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f16_serial_(&assignment))
        nk_shapes_relax_row_f16_serial_(views, gradient, &assignment);
    return assignment.shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                            nk_f64_t const *gradient, nk_size_t points,
                                                            nk_f64_t tolerance) {
    nk_shapes_assignment_f64_serial_t assignment;
    nk_shapes_assignment_start_f64_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    while (nk_shapes_assignment_next_row_f64_serial_(&assignment))
        nk_shapes_relax_row_f64_serial_(views, gradient, &assignment);
    return assignment.shipped;
}

/** Like @c nk_shapes_shortest_path_f64_serial_ for @c f64 clouds, with the plan priced again until
 *  every match stands. Pricing from u = 0 rounds each reduced cost once, as compensated sums do. */
NUMKONG_INLINE nk_u32_t nk_shapes_shortest_path_compensated_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                        nk_f64_t const *gradient, nk_size_t points,
                                                                        nk_f64_t tolerance) {
    nk_shapes_assignment_f64_serial_t assignment;
    nk_shapes_assignment_start_f64_serial_(&assignment, views->tree, views->tree_stride, views->potential,
                                           views->points_stride, points, tolerance);
    do
        while (nk_shapes_assignment_next_row_f64_serial_(&assignment))
            nk_shapes_relax_row_f64_serial_(views, gradient, &assignment);
    while (nk_shapes_assignment_next_sweep_f64_serial_(&assignment));
    return assignment.shipped;
}

/** The mean cost of an assignment between equal clouds. */
NUMKONG_INLINE nk_f32_t nk_shapes_assignment_cost_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                              nk_size_t points) {
    nk_f32_t cost = 0;
    for (nk_size_t row = 0; row != points; ++row)
        cost += nk_shapes_point_cost_f16_serial_(views, row, views->tree[row]);
    return cost / (nk_f32_t)points;
}

NUMKONG_INLINE nk_f64_t nk_shapes_assignment_cost_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                              nk_size_t points) {
    nk_f64_t cost = 0;
    for (nk_size_t row = 0; row != points; ++row)
        cost += nk_shapes_point_cost_f64_serial_(views, row, views->tree[row]);
    return cost / (nk_f64_t)points;
}

/** The mean cost of an assignment with the sum compensated, for @c f64 clouds. */
NUMKONG_INLINE nk_f64_t nk_shapes_assignment_cost_compensated_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                          nk_size_t points) {
    nk_f64_t cost = 0, compensation = 0;
    for (nk_size_t row = 0; row != points; ++row)
        nk_dot2_f64_serial_(&cost, &compensation, nk_shapes_point_cost_f64_serial_(views, row, views->tree[row]), 1);
    return (cost + compensation) / (nk_f64_t)points;
}

/** One transport solve by the @p solver a search asked for, down to the absolute @p tolerance.
 *  Returns the mass or matches it moved, and the plan's mean cost in @p cost when that is given. */
NUMKONG_INLINE nk_u32_t nk_shapes_transport_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                        nk_i64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                        nk_i64_t tolerance, int solver, nk_f32_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f16_serial_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f16_serial_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f16_serial_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f16_serial_(views, rows);
    return shipped;
}

NUMKONG_INLINE nk_u32_t nk_shapes_transport_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                        nk_f64_t const *gradient, nk_size_t rows, nk_size_t columns,
                                                        nk_f64_t tolerance, int solver, nk_f64_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_f64_serial_(views, gradient, rows, columns, tolerance);
        if (cost) *cost = nk_shapes_tree_cost_f64_serial_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_f64_serial_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_f64_serial_(views, rows);
    return shipped;
}

/** Like @c nk_shapes_transport_f64_serial_ with every sum compensated, for @c f64 clouds. */
NUMKONG_INLINE nk_u32_t nk_shapes_transport_compensated_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                    nk_f64_t const *gradient, nk_size_t rows,
                                                                    nk_size_t columns, nk_f64_t tolerance, int solver,
                                                                    nk_f64_t *cost) {
    if (solver == nk_shapes_solve_simplex_k) {
        nk_u32_t const shipped = nk_shapes_network_simplex_compensated_f64_serial_(views, gradient, rows, columns,
                                                                                   tolerance);
        if (cost) *cost = nk_shapes_tree_cost_compensated_f64_serial_(views, rows, columns);
        return shipped;
    }
    nk_u32_t const shipped = nk_shapes_shortest_path_compensated_f64_serial_(views, gradient, rows, tolerance);
    if (cost) *cost = nk_shapes_assignment_cost_compensated_f64_serial_(views, rows);
    return shipped;
}

/** Wasserstein-Procrustes of one canonically ordered pair, widened into the workspace: from each of
 *  the 8 flips, exact transport alternates with the Kabsch fit of its plan while the cost falls and
 *  the plan moves. The search is resumable, so shared code never names a capability: @c next
 *  returns the solver the rotated points need down to @c tolerance, shortest paths between equal
 *  clouds and the network simplex otherwise, and the caller solves and sets @c cost and @c shipped,
 *  the mass the solve moved. It ends with the least mean squared cost in @c best and its rotation
 *  of the column points in @c rotation, and keeps the best proper and improper plans for
 *  Gromov-Wasserstein to start from. */
typedef struct nk_shapes_procrustes_f16_serial_t {
    nk_shapes_workspace_f16_serial_t const *views;
    nk_size_t rows, columns;
    nk_f32_t *rotation;
    nk_f32_t current[9], start_rotation[9];
    nk_f32_t flip_determinant, cost, start_best, best, best_proper, best_improper;
    nk_i64_t tolerance;
    nk_u32_t shipped, round;
    int flip;
} nk_shapes_procrustes_f16_serial_t;

/** @copydoc nk_shapes_procrustes_f16_serial_t */
typedef struct nk_shapes_procrustes_f64_serial_t {
    nk_shapes_workspace_f64_serial_t const *views;
    nk_size_t rows, columns;
    nk_f64_t *rotation;
    nk_f64_t current[9], start_rotation[9];
    nk_f64_t flip_determinant, cost, start_best, best, best_proper, best_improper;
    nk_f64_t tolerance;
    nk_u32_t shipped, round;
    int flip;
} nk_shapes_procrustes_f64_serial_t;

/** Opens a search, whose infinite @c cost makes the first @c next open the first flip. */
NUMKONG_INLINE void nk_shapes_procrustes_start_f16_serial_(nk_shapes_procrustes_f16_serial_t *search,
                                                           nk_shapes_workspace_f16_serial_t const *views,
                                                           nk_size_t rows, nk_size_t columns, nk_f32_t *rotation,
                                                           nk_i64_t tolerance) {
    search->views = views, search->rows = rows, search->columns = columns, search->rotation = rotation;
    search->tolerance = tolerance, search->shipped = 0, search->round = 0;
    search->flip = -1, search->cost = search->start_best = NUMKONG_F32_INF;
    search->best = search->best_proper = search->best_improper = NUMKONG_F32_INF;
}

NUMKONG_INLINE void nk_shapes_procrustes_start_f64_serial_(nk_shapes_procrustes_f64_serial_t *search,
                                                           nk_shapes_workspace_f64_serial_t const *views,
                                                           nk_size_t rows, nk_size_t columns, nk_f64_t *rotation,
                                                           nk_f64_t tolerance) {
    search->views = views, search->rows = rows, search->columns = columns, search->rotation = rotation;
    search->tolerance = tolerance, search->shipped = 0, search->round = 0;
    search->flip = -1, search->cost = search->start_best = NUMKONG_F64_INF;
    search->best = search->best_proper = search->best_improper = NUMKONG_F64_INF;
}

/** Takes the last solve's @c cost. Returns 1 when it fell on a plan that moved, keeping that plan;
 *  otherwise closes the flip, as a refit of the same plan repeats, and opens the next one, of
 *  which @c flip reaching 8 means there are no more. */
NUMKONG_INLINE int nk_shapes_procrustes_improved_f16_serial_(nk_shapes_procrustes_f16_serial_t *search) {
    nk_shapes_workspace_f16_serial_t const *views = search->views;
    if (search->cost < search->start_best) {
        search->start_best = search->cost;
        for (int cell = 0; cell != 9; ++cell) search->start_rotation[cell] = search->current[cell];
        int const proper = search->flip_determinant > 0;
        nk_f32_t *parity_best = proper ? &search->best_proper : &search->best_improper;
        if (search->cost < *parity_best) {
            *parity_best = search->cost;
            nk_u32_t *parity_plan = proper ? views->proper_plan : views->improper_plan;
            if (search->rows == search->columns)
                nk_shapes_assignment_arcs_serial_(search->rows, views->tree, parity_plan, views->plan_stride);
            else
                nk_shapes_tree_arcs_serial_(search->rows, search->columns, views->tree, views->tree_stride, parity_plan,
                                            views->plan_stride);
        }
        if (!search->round++ || search->shipped) return 1;
    }
    if (search->start_best < search->best) {
        search->best = search->start_best;
        for (int cell = 0; cell != 9; ++cell) search->rotation[cell] = search->start_rotation[cell];
    }
    if (++search->flip == 8) return 0;
    nk_f32_t *current = search->current;
    for (int cell = 0; cell != 9; ++cell) current[cell] = 0;
    current[0] = (search->flip & 1) ? -1 : 1, current[4] = (search->flip & 2) ? -1 : 1;
    current[8] = (search->flip & 4) ? -1 : 1;
    search->flip_determinant = current[0] * current[4] * current[8];
    search->start_best = NUMKONG_F32_INF, search->round = 0;
    return 0;
}

NUMKONG_INLINE int nk_shapes_procrustes_improved_f64_serial_(nk_shapes_procrustes_f64_serial_t *search) {
    nk_shapes_workspace_f64_serial_t const *views = search->views;
    if (search->cost < search->start_best) {
        search->start_best = search->cost;
        for (int cell = 0; cell != 9; ++cell) search->start_rotation[cell] = search->current[cell];
        int const proper = search->flip_determinant > 0;
        nk_f64_t *parity_best = proper ? &search->best_proper : &search->best_improper;
        if (search->cost < *parity_best) {
            *parity_best = search->cost;
            nk_u32_t *parity_plan = proper ? views->proper_plan : views->improper_plan;
            if (search->rows == search->columns)
                nk_shapes_assignment_arcs_serial_(search->rows, views->tree, parity_plan, views->plan_stride);
            else
                nk_shapes_tree_arcs_serial_(search->rows, search->columns, views->tree, views->tree_stride, parity_plan,
                                            views->plan_stride);
        }
        if (!search->round++ || search->shipped) return 1;
    }
    if (search->start_best < search->best) {
        search->best = search->start_best;
        for (int cell = 0; cell != 9; ++cell) search->rotation[cell] = search->start_rotation[cell];
    }
    if (++search->flip == 8) return 0;
    nk_f64_t *current = search->current;
    for (int cell = 0; cell != 9; ++cell) current[cell] = 0;
    current[0] = (search->flip & 1) ? -1 : 1, current[4] = (search->flip & 2) ? -1 : 1;
    current[8] = (search->flip & 4) ? -1 : 1;
    search->flip_determinant = current[0] * current[4] * current[8];
    search->start_best = NUMKONG_F64_INF, search->round = 0;
    return 0;
}

/** Fits the next rotation to a plan's cross-covariance. */
NUMKONG_INLINE void nk_shapes_procrustes_fit_f16_serial_(nk_shapes_procrustes_f16_serial_t *search,
                                                         nk_f32_t const *cross_covariance) {
    nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f32_serial_(cross_covariance, svd_left, svd_diagonal, svd_right);
    nk_rotation_from_svd_f32_serial_(svd_left, svd_right, search->current);
    // Each start stays among the rotations, or among the reflections, it began with
    if (nk_det3x3_f32_serial_(search->current) * search->flip_determinant < 0) {
        svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
        nk_rotation_from_svd_f32_serial_(svd_left, svd_right, search->current);
    }
}

NUMKONG_INLINE void nk_shapes_procrustes_fit_f64_serial_(nk_shapes_procrustes_f64_serial_t *search,
                                                         nk_f64_t const *cross_covariance) {
    nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f64_serial_(cross_covariance, svd_left, svd_diagonal, svd_right);
    nk_rotation_from_svd_f64_serial_(svd_left, svd_right, search->current);
    // Each start stays among the rotations, or among the reflections, it began with
    if (nk_det3x3_f64_serial_(search->current) * search->flip_determinant < 0) {
        svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
        nk_rotation_from_svd_f64_serial_(svd_left, svd_right, search->current);
    }
}

/** Rotates the column points by the current rotation, ready for the next solve. */
NUMKONG_INLINE void nk_shapes_procrustes_rotate_f16_serial_(nk_shapes_procrustes_f16_serial_t const *search) {
    nk_shapes_workspace_f16_serial_t const *views = search->views;
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *current = search->current;
    for (nk_size_t column = 0; column != search->columns; ++column) {
        nk_f32_t const x = views->column_points[column], y = views->column_points[stride + column];
        nk_f32_t const z = views->column_points[2 * stride + column];
        for (int axis = 0; axis != 3; ++axis)
            views->rotated_points[axis * stride + column] = current[axis * 3] * x + current[axis * 3 + 1] * y +
                                                            current[axis * 3 + 2] * z;
    }
}

NUMKONG_INLINE void nk_shapes_procrustes_rotate_f64_serial_(nk_shapes_procrustes_f64_serial_t const *search) {
    nk_shapes_workspace_f64_serial_t const *views = search->views;
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *current = search->current;
    for (nk_size_t column = 0; column != search->columns; ++column) {
        nk_f64_t const x = views->column_points[column], y = views->column_points[stride + column];
        nk_f64_t const z = views->column_points[2 * stride + column];
        for (int axis = 0; axis != 3; ++axis)
            views->rotated_points[axis * stride + column] = current[axis * 3] * x + current[axis * 3 + 1] * y +
                                                            current[axis * 3 + 2] * z;
    }
}

/** Names the solver for the rotated points, and readies a flip's first solve: an empty assignment
 *  between equal clouds, else a staircase tree over both clouds' points in the order of their x,
 *  for which the potentials serve as scratch. */
NUMKONG_INLINE int nk_shapes_procrustes_solver_f16_serial_(nk_shapes_procrustes_f16_serial_t const *search) {
    nk_shapes_workspace_f16_serial_t const *views = search->views;
    nk_size_t const rows = search->rows, columns = search->columns;
    if (rows == columns) {
        if (!search->round)
            nk_shapes_assignment_open_f16_serial_(views->tree, views->tree_stride, views->potential,
                                                  views->points_stride, rows, 0);
        return nk_shapes_solve_assignment_k;
    }
    if (search->round) return nk_shapes_solve_simplex_k;
    nk_u32_t *row_order = (nk_u32_t *)views->potential, *column_order = row_order + rows;
    nk_shapes_ascending_order_f32_serial_(views->row_points, rows, row_order);
    nk_shapes_ascending_order_f32_serial_(views->rotated_points, columns, column_order);
    nk_shapes_staircase_serial_(rows, columns, row_order, column_order, views->tree, views->tree_stride);
    return nk_shapes_solve_simplex_k;
}

NUMKONG_INLINE int nk_shapes_procrustes_solver_f64_serial_(nk_shapes_procrustes_f64_serial_t const *search) {
    nk_shapes_workspace_f64_serial_t const *views = search->views;
    nk_size_t const rows = search->rows, columns = search->columns;
    if (rows == columns) {
        if (!search->round)
            nk_shapes_assignment_open_f64_serial_(views->tree, views->tree_stride, views->potential,
                                                  views->points_stride, rows, 0);
        return nk_shapes_solve_assignment_k;
    }
    if (search->round) return nk_shapes_solve_simplex_k;
    nk_u32_t *row_order = (nk_u32_t *)views->potential, *column_order = row_order + rows;
    nk_shapes_ascending_order_f64_serial_(views->row_points, rows, row_order);
    nk_shapes_ascending_order_f64_serial_(views->rotated_points, columns, column_order);
    nk_shapes_staircase_serial_(rows, columns, row_order, column_order, views->tree, views->tree_stride);
    return nk_shapes_solve_simplex_k;
}

/** Refits a falling plan, then returns the solver the rotated points need, or 0 past the last
 *  flip. */
NUMKONG_INLINE int nk_shapes_procrustes_next_f16_serial_(nk_shapes_procrustes_f16_serial_t *search) {
    if (nk_shapes_procrustes_improved_f16_serial_(search)) {
        nk_shapes_workspace_f16_serial_t const *views = search->views;
        nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
        nk_f32_t const mass = (nk_f32_t)(rows * columns);
        nk_f32_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t arc = 0; arc != nk_shapes_plan_arcs_serial_(rows, columns); ++arc) {
            nk_size_t row, column;
            nk_u32_t const flow = nk_shapes_plan_arc_serial_(views->tree, views->tree_stride, rows, columns, arc, &row,
                                                             &column);
            if (!flow) continue;
            nk_f32_t const weight = (nk_f32_t)flow / mass;
            for (int column_axis = 0; column_axis != 3; ++column_axis) {
                nk_f32_t const weighted = weight * views->column_points[column_axis * stride + column];
                for (int row_axis = 0; row_axis != 3; ++row_axis)
                    cross_covariance[column_axis * 3 + row_axis] += weighted *
                                                                    views->row_points[row_axis * stride + row];
            }
        }
        nk_shapes_procrustes_fit_f16_serial_(search, cross_covariance);
    }
    else if (search->flip == 8) return 0;
    nk_shapes_procrustes_rotate_f16_serial_(search);
    return nk_shapes_procrustes_solver_f16_serial_(search);
}

NUMKONG_INLINE int nk_shapes_procrustes_next_f64_serial_(nk_shapes_procrustes_f64_serial_t *search) {
    if (nk_shapes_procrustes_improved_f64_serial_(search)) {
        nk_shapes_workspace_f64_serial_t const *views = search->views;
        nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
        nk_f64_t const mass = (nk_f64_t)(rows * columns);
        nk_f64_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t arc = 0; arc != nk_shapes_plan_arcs_serial_(rows, columns); ++arc) {
            nk_size_t row, column;
            nk_u32_t const flow = nk_shapes_plan_arc_serial_(views->tree, views->tree_stride, rows, columns, arc, &row,
                                                             &column);
            if (!flow) continue;
            nk_f64_t const weight = (nk_f64_t)flow / mass;
            for (int column_axis = 0; column_axis != 3; ++column_axis) {
                nk_f64_t const weighted = weight * views->column_points[column_axis * stride + column];
                for (int row_axis = 0; row_axis != 3; ++row_axis)
                    cross_covariance[column_axis * 3 + row_axis] += weighted *
                                                                    views->row_points[row_axis * stride + row];
            }
        }
        nk_shapes_procrustes_fit_f64_serial_(search, cross_covariance);
    }
    else if (search->flip == 8) return 0;
    nk_shapes_procrustes_rotate_f64_serial_(search);
    return nk_shapes_procrustes_solver_f64_serial_(search);
}

/** Like @c nk_shapes_procrustes_next_f64_serial_ with the cross-covariance compensated, for @c f64
 *  clouds, whose solves set @c cost from a compensated tree cost. */
NUMKONG_INLINE int nk_shapes_procrustes_next_compensated_f64_serial_(nk_shapes_procrustes_f64_serial_t *search) {
    if (nk_shapes_procrustes_improved_f64_serial_(search)) {
        nk_shapes_workspace_f64_serial_t const *views = search->views;
        nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
        nk_f64_t const mass = (nk_f64_t)(rows * columns);
        nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, compensations[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t arc = 0; arc != nk_shapes_plan_arcs_serial_(rows, columns); ++arc) {
            nk_size_t row, column;
            nk_u32_t const flow = nk_shapes_plan_arc_serial_(views->tree, views->tree_stride, rows, columns, arc, &row,
                                                             &column);
            if (!flow) continue;
            nk_f64_t const weight = (nk_f64_t)flow / mass;
            for (int column_axis = 0; column_axis != 3; ++column_axis) {
                nk_f64_t const weighted = weight * views->column_points[column_axis * stride + column];
                for (int row_axis = 0; row_axis != 3; ++row_axis)
                    nk_dot2_f64_serial_(&sums[column_axis * 3 + row_axis], &compensations[column_axis * 3 + row_axis],
                                        weighted, views->row_points[row_axis * stride + row]);
            }
        }
        nk_f64_t cross_covariance[9];
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell] + compensations[cell];
        nk_shapes_procrustes_fit_f64_serial_(search, cross_covariance);
    }
    else if (search->flip == 8) return 0;
    nk_shapes_procrustes_rotate_f64_serial_(search);
    return nk_shapes_procrustes_solver_f64_serial_(search);
}

NUMKONG_INLINE nk_f32_t nk_shapes_wasserstein_procrustes_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                                     nk_size_t rows, nk_size_t columns,
                                                                     nk_i64_t tolerance, nk_f32_t *rotation) {
    nk_shapes_procrustes_f16_serial_t search;
    nk_shapes_procrustes_start_f16_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f16_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f16_serial_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                         &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_wasserstein_procrustes_f32_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                     nk_size_t rows, nk_size_t columns,
                                                                     nk_f64_t tolerance, nk_f64_t *rotation) {
    nk_shapes_procrustes_f64_serial_t search;
    nk_shapes_procrustes_start_f64_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_f64_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_f64_serial_(views, NUMKONG_NULL, rows, columns, search.tolerance, solver,
                                                         &search.cost);
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_wasserstein_procrustes_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                     nk_size_t rows, nk_size_t columns,
                                                                     nk_f64_t tolerance, nk_f64_t *rotation) {
    nk_shapes_procrustes_f64_serial_t search;
    nk_shapes_procrustes_start_f64_serial_(&search, views, rows, columns, rotation, tolerance);
    for (int solver; (solver = nk_shapes_procrustes_next_compensated_f64_serial_(&search)) != 0;)
        search.shipped = nk_shapes_transport_compensated_f64_serial_(views, NUMKONG_NULL, rows, columns,
                                                                     search.tolerance, solver, &search.cost);
    return search.best;
}

/** One Frank-Wolfe step of an f32 pair's dense plan and gradient toward a vertex V, given by its
 *  weights W = V × Dy: the plan scales by @p keep, and each gradient cell becomes G × @p keep plus
 *  @p step times that cell of Dx × W, summed over Dx's row in ascending order into @p products, one
 *  row of scratch. Every product and sum rounds on its own, in the order every capability takes. */
NUMKONG_INLINE void nk_shapes_plan_step_f64_serial_(nk_f64_t *plan, nk_f64_t *gradient, nk_f64_t const *weights,
                                                    nk_f64_t const *row_distances, nk_f64_t *products, nk_size_t rows,
                                                    nk_size_t columns, nk_f64_t keep, nk_f64_t step) {
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f64_t *plan_row = plan + row * columns, *gradient_row = gradient + row * columns;
        for (nk_size_t column = 0; column != columns; ++column) products[column] = 0;
        for (nk_size_t other = 0; other != rows; ++other) {
            nk_f64_t const distance = row_distances[row * rows + other];
            nk_f64_t const *weights_row = weights + other * columns;
            for (nk_size_t column = 0; column != columns; ++column) {
                // Unfused on purpose, so every capability rounds the product before the sum
                nk_f64_t const product = distance * weights_row[column];
                products[column] = products[column] + product;
            }
        }
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f64_t const kept = keep * gradient_row[column], stepped = step * products[column];
            gradient_row[column] = kept + stepped, plan_row[column] = keep * plan_row[column];
        }
    }
}

/** @p value times two to the power @p exponent in F32, through powers of two that stay normal. */
NUMKONG_INLINE nk_f32_t nk_shapes_ldexp_f32_serial_(nk_f32_t value, int exponent) {
    nk_fui32_t factor;
    while (exponent) {
        int const part = exponent > 127 ? 127 : exponent < -126 ? -126 : exponent;
        factor.u = (nk_u32_t)(part + 127) << 23, value *= factor.f, exponent -= part;
    }
    return value;
}

/** @p value × @p fraction / 2³², cut below, with @p fraction at most 2³². */
NUMKONG_INLINE nk_u64_t nk_shapes_mix_u64_serial_(nk_u64_t value, nk_u64_t fraction) {
    return (value >> 32) * fraction + (((value & 0xFFFFFFFFull) * fraction) >> 32);
}

/** One Frank-Wolfe step of an f16 pair's fixed-point gradient and F32 plan toward a vertex V, given
 *  by its weights W = V × Dy: each gradient cell keeps its @p keep / 2³² share and adds the @p step
 *  / 2³² share of that cell of Dx × W, shifted down by @p shift, and the plan scales by the kept
 *  share. Dx × W sums under 2⁶², as the distances' bits leave room for every cell's flows. */
NUMKONG_INLINE void nk_shapes_plan_step_f16_serial_(nk_f32_t *plan, nk_i64_t *gradient, nk_u32_t const *weights,
                                                    nk_u32_t const *row_distances, nk_size_t rows, nk_size_t columns,
                                                    nk_u64_t keep, nk_u64_t step, int shift) {
    nk_f32_t const plan_keep = (nk_f32_t)keep * 0x1p-32f;
    for (nk_size_t row = 0; row != rows; ++row)
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_size_t const cell = row * columns + column;
            nk_u64_t product = 0;
            for (nk_size_t other = 0; other != rows; ++other)
                product += (nk_u64_t)row_distances[row * rows + other] * weights[other * columns + column];
            gradient[cell] = (nk_i64_t)(nk_shapes_mix_u64_serial_((nk_u64_t)gradient[cell], keep) +
                                        (nk_shapes_mix_u64_serial_(product, step) >> shift));
            plan[cell] *= plan_keep;
        }
}

/** Like @c nk_shapes_plan_step_f64_serial_ with each cell's sum over Dx × W and the score
 *  compensated, for @c f64 clouds. */
NUMKONG_INLINE nk_f64_t nk_shapes_plan_step_compensated_f64_serial_(nk_f64_t *plan, nk_f64_t *gradient,
                                                                    nk_f64_t const *weights,
                                                                    nk_f64_t const *row_distances, nk_size_t rows,
                                                                    nk_size_t columns, nk_f64_t keep, nk_f64_t step) {
    nk_f64_t score = 0, score_compensation = 0;
    for (nk_size_t row = 0; row != rows; ++row)
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_size_t const cell = row * columns + column;
            nk_f64_t sum = 0, compensation = 0;
            for (nk_size_t other = 0; other != rows; ++other)
                nk_dot2_f64_serial_(&sum, &compensation, row_distances[row * rows + other],
                                    weights[other * columns + column]);
            plan[cell] *= keep, gradient[cell] = keep * gradient[cell] + step * (sum + compensation);
            nk_dot2_f64_serial_(&score, &score_compensation, gradient[cell], plan[cell]);
        }
    return score + score_compensation;
}

/** Plain distances between every two points of an f32 or f64 cloud, in @c f64, rounded as every
 *  capability rounds them. */
NUMKONG_INLINE void nk_shapes_distances_f64_serial_(nk_f64_t const *points, nk_size_t count, nk_size_t stride,
                                                    nk_f64_t *distances) {
    for (nk_size_t first = 0; first != count; ++first)
        for (nk_size_t second = 0; second != count; ++second) {
            nk_f64_t const delta_x = points[first] - points[second];
            nk_f64_t const delta_y = points[stride + first] - points[stride + second];
            nk_f64_t const delta_z = points[2 * stride + first] - points[2 * stride + second];
            // Unfused on purpose: separate statements keep a contracting compiler from fusing them
            nk_f64_t const square_x = delta_x * delta_x, square_y = delta_y * delta_y, square_z = delta_z * delta_z;
            nk_f64_t const planar = square_x + square_y;
            distances[first * count + second] = nk_sqrt_f64_serial_(planar + square_z);
        }
}

/** What a Gromov-Wasserstein search waits for between calls of its @c next. */
enum {
    nk_shapes_gromov_opening_k,
    nk_shapes_gromov_start_step_k,
    nk_shapes_gromov_solve_k,
    nk_shapes_gromov_vertex_step_k
};

/** Gromov-Wasserstein of one canonically ordered pair over plain distances within each cloud:
 *  Frank-Wolfe with exact transport steps from the product plan and the best proper and improper
 *  Wasserstein-Procrustes plans, the least square loss ending in @c best and the orthogonal
 *  Procrustes fit of its plan in the caller's rotation. Only the coordinates come in the math type:
 *  for f32 and f64 clouds the distances, plans, gradients, line search, loss and fit all stay in
 *  f64, as a non-convex search follows f32 rounding near plan ties into other optima, and f16
 *  clouds keep them in exact fixed point instead. The search is resumable, so shared code never
 *  names a capability. Its @c next returns a solver once the caller owes a transport solve over
 *  @c gradient down to @c tolerance, and a start ends once its Frank-Wolfe gap, in loss units, is
 *  within @c tolerance. It returns @c nk_shapes_plan_step_k once the caller owes a step by @c keep
 *  and @c step toward the vertex whose @c weights it wrote, since a capability has register tiles
 *  for Dx × W, and the step's product lands in @c plan_score: for f64 clouds from the caller, and
 *  for f32 clouds mixed from the vertex's scores. f32 clouds round every sum on its own in one
 *  order, their arcs sorted by column and then row, so every capability, GPUs among them, walks
 *  the same steps in that order. The costs −G of an assignment between equal clouds stay above the
 *  column potentials' floor of −max Dx × max Dy, as a plan's mass sums to one. */
typedef struct nk_shapes_gromov_f64_serial_t {
    nk_f64_t *plan, *gradient, *weights, *potential;
    nk_f64_t const *row_distances, *column_distances;
    nk_u32_t *tree, *vertex, *improper_plan;
    nk_size_t rows, columns, cells, arcs, tree_stride, plan_stride, points_stride;
    nk_f64_t mass, row_spread, column_spread, ceiling, plan_score, keep, step, tolerance, best;

    /** The last vertex's ⟨G, V⟩ and ⟨Gᵥ, V⟩, from which an f32 step mixes the plan's new score. */
    nk_f64_t vertex_score, vertex_curvature;
    int start, step_index, awaiting;
} nk_shapes_gromov_f64_serial_t;

NUMKONG_INLINE void nk_shapes_gromov_bind_f64_serial_(nk_shapes_gromov_f64_serial_t *search,
                                                      nk_shapes_workspace_f64_serial_t const *views, nk_size_t rows,
                                                      nk_size_t columns, nk_f64_t const *row_distances,
                                                      nk_f64_t const *column_distances, nk_f64_t tolerance) {
    search->plan = views->matrices, search->gradient = views->matrices + views->matrix_stride;
    search->weights = views->matrices + 2 * views->matrix_stride, search->potential = views->potential;
    search->row_distances = row_distances, search->column_distances = column_distances;
    // Once its start spreads into the dense plan, the proper plan holds each step's vertex
    search->tree = views->tree, search->vertex = views->proper_plan, search->improper_plan = views->improper_plan;
    search->rows = rows, search->columns = columns, search->cells = rows * columns;
    search->arcs = nk_shapes_plan_arcs_serial_(rows, columns), search->points_stride = views->points_stride;
    search->tree_stride = views->tree_stride, search->plan_stride = views->plan_stride;
    search->mass = (nk_f64_t)search->cells, search->best = NUMKONG_F64_INF, search->start = 0;
    search->tolerance = tolerance, search->awaiting = nk_shapes_gromov_opening_k;
}

/** Σ D² / count² of an f32 cloud's @p distances, summed along each row and then over the rows in
 *  ascending order, rounding as every capability does, with the largest distance in @p reach. */
NUMKONG_INLINE nk_f64_t nk_shapes_gromov_spread_f64_serial_(nk_f64_t const *distances, nk_size_t count,
                                                            nk_f64_t *reach) {
    nk_f64_t spread = 0, largest = 0;
    for (nk_size_t row = 0; row != count; ++row) {
        nk_f64_t row_spread = 0;
        for (nk_size_t other = 0; other != count; ++other) {
            nk_f64_t const distance = distances[row * count + other];
            // Unfused on purpose, so every capability rounds the square before the sum
            nk_f64_t const square = distance * distance;
            row_spread = row_spread + square, largest = distance > largest ? distance : largest;
        }
        spread = spread + row_spread;
    }
    *reach = largest;
    return spread / (nk_f64_t)(count * count);
}

/** Sums both f32 clouds' spreads and bounds the gradient by their largest distances, after
 *  Wasserstein-Procrustes, leaving the first start to the first @c next. */
NUMKONG_INLINE void nk_shapes_gromov_start_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_f64_t row_reach, column_reach;
    search->row_spread = nk_shapes_gromov_spread_f64_serial_(search->row_distances, search->rows, &row_reach);
    search->column_spread = nk_shapes_gromov_spread_f64_serial_(search->column_distances, search->columns,
                                                                &column_reach);
    search->ceiling = row_reach * column_reach;
}

/** Like @c nk_shapes_gromov_start_f64_serial_ with the spreads compensated, for @c f64 clouds. */
NUMKONG_INLINE void nk_shapes_gromov_start_compensated_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns;
    nk_f64_t row_spread = 0, row_compensation = 0, column_spread = 0, column_compensation = 0;
    nk_f64_t row_reach = 0, column_reach = 0;
    for (nk_size_t cell = 0; cell != rows * rows; ++cell) {
        nk_f64_t const distance = search->row_distances[cell];
        nk_dot2_f64_serial_(&row_spread, &row_compensation, distance, distance);
        row_reach = distance > row_reach ? distance : row_reach;
    }
    for (nk_size_t cell = 0; cell != columns * columns; ++cell) {
        nk_f64_t const distance = search->column_distances[cell];
        nk_dot2_f64_serial_(&column_spread, &column_compensation, distance, distance);
        column_reach = distance > column_reach ? distance : column_reach;
    }
    search->row_spread = (row_spread + row_compensation) / (nk_f64_t)(rows * rows);
    search->column_spread = (column_spread + column_compensation) / (nk_f64_t)(columns * columns);
    search->ceiling = row_reach * column_reach;
}

/** Writes the weights W = V × Dy of a plan V given by its arcs, each adding its mass times a row
 *  of Dy to its row of W. */
NUMKONG_INLINE void nk_shapes_gromov_weights_f64_serial_(nk_shapes_gromov_f64_serial_t const *search,
                                                         nk_u32_t const *arcs) {
    nk_size_t const columns = search->columns, plan_stride = search->plan_stride;
    nk_f64_t *weights = search->weights;
    for (nk_size_t cell = 0; cell != search->cells; ++cell) weights[cell] = 0;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        if (!arcs[2 * plan_stride + arc]) continue;
        nk_f64_t const weight = (nk_f64_t)arcs[2 * plan_stride + arc] / search->mass;
        nk_f64_t const *distances_from = search->column_distances + arcs[plan_stride + arc] * columns;
        nk_f64_t *weights_row = weights + arcs[arc] * columns;
        for (nk_size_t column = 0; column != columns; ++column) {
            // Unfused on purpose, so every capability rounds the product before the sum
            nk_f64_t const product = weight * distances_from[column];
            weights_row[column] = weights_row[column] + product;
        }
    }
}

/** Sorts the @p arcs of a plan by column, then row, in place, by two stable counting passes over
 *  @p scratch of the larger side plus 1 and 3 × @p arcs words, so its sums run in the order GPU
 *  teams walk their column lists in. */
NUMKONG_INLINE void nk_shapes_plan_sort_serial_(nk_u32_t *plan, nk_size_t plan_stride, nk_size_t arcs, nk_size_t rows,
                                                nk_size_t columns, nk_u32_t *scratch) {
    nk_u32_t *counts = scratch, *sorted = scratch + (rows > columns ? rows : columns) + 1;
    for (int pass = 0; pass != 2; ++pass) {
        // The row pass first, so the stable column pass leaves each column's rows ascending
        nk_u32_t const *source = pass ? sorted : plan;
        nk_u32_t *target = pass ? plan : sorted;
        nk_size_t const source_stride = pass ? arcs : plan_stride, target_stride = pass ? plan_stride : arcs;
        nk_u32_t const *keys = pass ? source + source_stride : source;
        nk_size_t const buckets = pass ? columns : rows;
        for (nk_size_t bucket = 0; bucket <= buckets; ++bucket) counts[bucket] = 0;
        for (nk_size_t arc = 0; arc != arcs; ++arc) ++counts[keys[arc] + 1];
        for (nk_size_t bucket = 0; bucket != buckets; ++bucket) counts[bucket + 1] += counts[bucket];
        for (nk_size_t arc = 0; arc != arcs; ++arc) {
            nk_u32_t const slot = counts[keys[arc]]++;
            for (int field = 0; field != 3; ++field)
                target[field * target_stride + slot] = source[field * source_stride + arc];
        }
    }
}

/** ⟨G, V⟩ of a plan V given by its arcs, each arc's mass times its gradient cell, summed in the
 *  arcs' order. */
NUMKONG_INLINE nk_f64_t nk_shapes_gromov_score_f64_serial_(nk_shapes_gromov_f64_serial_t const *search,
                                                           nk_u32_t const *arcs) {
    nk_size_t const plan_stride = search->plan_stride;
    nk_f64_t score = 0;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        if (!arcs[2 * plan_stride + arc]) continue;
        nk_f64_t const weight = (nk_f64_t)arcs[2 * plan_stride + arc] / search->mass;
        nk_f64_t const product = search->gradient[arcs[arc] * search->columns + arcs[plan_stride + arc]] * weight;
        score = score + product;
    }
    return score;
}

/** Spreads the current start into the dense plan. Returns 1 when the caller owes the step that
 *  writes its gradient and score, which the product plan's outer product already holds. */
NUMKONG_INLINE int nk_shapes_gromov_open_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns, plan_stride = search->plan_stride;
    nk_f64_t const mass = search->mass;
    nk_f64_t const *row_distances = search->row_distances, *column_distances = search->column_distances;
    nk_f64_t *plan = search->plan, *gradient = search->gradient, *weights = search->weights;
    if (search->start != 2) {
        nk_u32_t const *start_plan = search->start ? search->improper_plan : search->vertex;
        for (nk_size_t cell = 0; cell != search->cells; ++cell) plan[cell] = gradient[cell] = 0;
        for (nk_size_t arc = 0; arc != search->arcs; ++arc)
            plan[start_plan[arc] * columns + start_plan[plan_stride + arc]] =
                (nk_f64_t)start_plan[2 * plan_stride + arc] / mass;
        nk_shapes_gromov_weights_f64_serial_(search, start_plan);
        search->keep = search->step = 1;
        return 1;
    }
    // The product plan's gradient is the outer product of the two matrices' row sums, its score
    // summed along each row and then over the rows, as every capability sums it
    nk_f64_t score = 0;
    for (nk_size_t column = 0; column != columns; ++column) {
        nk_f64_t column_sum = 0;
        for (nk_size_t other = 0; other != columns; ++other) column_sum += column_distances[other * columns + column];
        weights[column] = column_sum;
    }
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f64_t row_sum = 0, row_score = 0;
        for (nk_size_t other = 0; other != rows; ++other) row_sum += row_distances[row * rows + other];
        for (nk_size_t column = 0; column != columns; ++column) {
            plan[row * columns + column] = 1 / mass;
            gradient[row * columns + column] = row_sum * weights[column] / mass;
            nk_f64_t const product = gradient[row * columns + column] * plan[row * columns + column];
            row_score = row_score + product;
        }
        score = score + row_score;
    }
    search->plan_score = score;
    return 0;
}

/** Like @c nk_shapes_gromov_open_f64_serial_ with the product plan's sums compensated, for @c f64
 *  clouds. */
NUMKONG_INLINE int nk_shapes_gromov_open_compensated_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns;
    nk_f64_t const mass = search->mass;
    nk_f64_t const *row_distances = search->row_distances, *column_distances = search->column_distances;
    if (search->start != 2) return nk_shapes_gromov_open_f64_serial_(search);
    nk_f64_t score = 0, score_compensation = 0;
    for (nk_size_t column = 0; column != columns; ++column) {
        nk_f64_t column_sum = 0, column_compensation = 0;
        for (nk_size_t other = 0; other != columns; ++other)
            nk_dot2_f64_serial_(&column_sum, &column_compensation, column_distances[other * columns + column], 1);
        search->weights[column] = column_sum + column_compensation;
    }
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f64_t row_sum = 0, row_compensation = 0;
        for (nk_size_t other = 0; other != rows; ++other)
            nk_dot2_f64_serial_(&row_sum, &row_compensation, row_distances[row * rows + other], 1);
        row_sum += row_compensation;
        for (nk_size_t column = 0; column != columns; ++column) {
            search->plan[row * columns + column] = 1 / mass;
            search->gradient[row * columns + column] = row_sum * search->weights[column] / mass;
            nk_dot2_f64_serial_(&score, &score_compensation, search->gradient[row * columns + column], 1 / mass);
        }
    }
    search->plan_score = score + score_compensation;
    return 0;
}

/** Readies a start's first solve and returns its solver: an empty assignment between equal
 *  clouds, else a northwest-corner tree. */
NUMKONG_INLINE int nk_shapes_gromov_solver_f64_serial_(nk_shapes_gromov_f64_serial_t const *search) {
    nk_size_t const rows = search->rows, columns = search->columns;
    if (rows != columns) {
        if (!search->step_index) nk_shapes_northwest_corner_serial_(rows, columns, search->tree, search->tree_stride);
        return nk_shapes_solve_simplex_k;
    }
    if (!search->step_index)
        nk_shapes_assignment_open_f64_serial_(search->tree, search->tree_stride, search->potential,
                                              search->points_stride, rows, -search->ceiling);
    return nk_shapes_solve_assignment_k;
}

/** The exact line-search step from the plan toward a vertex of the quadratic loss. */
NUMKONG_INLINE nk_f64_t nk_shapes_gromov_line_search_f64_serial_(nk_f64_t vertex_score, nk_f64_t vertex_curvature,
                                                                 nk_f64_t plan_score) {
    // Unfused on purpose: f32 clouds take this step in one order on every capability
    nk_f64_t const slope = vertex_score - plan_score, twice_score = 2 * vertex_score;
    nk_f64_t const bent = vertex_curvature - twice_score;
    nk_f64_t const curvature = bent + plan_score;
    nk_f64_t const quadratic = -2 * curvature, linear = -4 * slope;
    nk_f64_t step = quadratic + linear < 0 ? 1 : 0;
    if (quadratic > 0) {
        step = -linear / (2 * quadratic);
        step = step < 0 ? 0 : step > 1 ? 1 : step;
    }
    return step;
}

/** Copies the last solve's plan into the vertex and writes its weights. */
NUMKONG_INLINE void nk_shapes_gromov_vertex_f64_serial_(nk_shapes_gromov_f64_serial_t const *search) {
    if (search->rows == search->columns)
        nk_shapes_assignment_arcs_serial_(search->rows, search->tree, search->vertex, search->plan_stride);
    else
        nk_shapes_tree_arcs_serial_(search->rows, search->columns, search->tree, search->tree_stride, search->vertex,
                                    search->plan_stride);
    nk_shapes_gromov_weights_f64_serial_(search, search->vertex);
}

/** Scores the last solve's vertex of an f32 pair against the plan, its arcs sorted by column and
 *  row and each sum in that order, as every capability takes them. Returns 1 when the caller owes a
 *  step toward it, or 0 once the gap or the line search ends the start. */
NUMKONG_INLINE int nk_shapes_gromov_aim_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t *vertex = search->vertex;
    nk_f64_t vertex_curvature = 0;
    if (rows == columns)
        for (nk_size_t column = 0; column != columns; ++column) {
            vertex[column] = search->tree[search->tree_stride + column];
            vertex[plan_stride + column] = (nk_u32_t)column, vertex[2 * plan_stride + column] = (nk_u32_t)rows;
        }
    else {
        nk_shapes_tree_arcs_serial_(rows, columns, search->tree, search->tree_stride, vertex, plan_stride);
        // The next solve rewalks the tree's potentials, so they lend their words to the sort
        nk_shapes_plan_sort_serial_(vertex, plan_stride, search->arcs, rows, columns, (nk_u32_t *)search->potential);
    }
    nk_shapes_gromov_weights_f64_serial_(search, vertex);
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        if (!vertex[2 * plan_stride + arc]) continue;
        nk_size_t const row = vertex[arc], column = vertex[plan_stride + arc];
        nk_f64_t const weight = (nk_f64_t)vertex[2 * plan_stride + arc] / search->mass;
        nk_f64_t vertex_gradient = 0;
        for (nk_size_t other = 0; other != rows; ++other) {
            // Unfused on purpose, so every capability rounds the product before the sum
            nk_f64_t const product = search->row_distances[row * rows + other] *
                                     search->weights[other * columns + column];
            vertex_gradient = vertex_gradient + product;
        }
        nk_f64_t const curved = vertex_gradient * weight;
        vertex_curvature = vertex_curvature + curved;
    }
    nk_f64_t const vertex_score = nk_shapes_gromov_score_f64_serial_(search, vertex);
    search->vertex_score = vertex_score, search->vertex_curvature = vertex_curvature;
    if (4 * (vertex_score - search->plan_score) <= search->tolerance) return 0;
    search->step = nk_shapes_gromov_line_search_f64_serial_(vertex_score, vertex_curvature, search->plan_score);
    search->keep = 1 - search->step;
    return search->step != 0;
}

/** Like @c nk_shapes_gromov_aim_f64_serial_ with every sum compensated, for @c f64 clouds. */
NUMKONG_INLINE int nk_shapes_gromov_aim_compensated_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t const *vertex = search->vertex;
    nk_f64_t vertex_score = 0, vertex_score_compensation = 0;
    nk_f64_t vertex_curvature = 0, vertex_curvature_compensation = 0;
    nk_shapes_gromov_vertex_f64_serial_(search);
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        nk_size_t const row = vertex[arc], column = vertex[plan_stride + arc];
        nk_f64_t const weight = (nk_f64_t)vertex[2 * plan_stride + arc] / search->mass;
        nk_f64_t vertex_gradient = 0, vertex_gradient_compensation = 0;
        for (nk_size_t other = 0; other != rows; ++other)
            nk_dot2_f64_serial_(&vertex_gradient, &vertex_gradient_compensation,
                                search->row_distances[row * rows + other], search->weights[other * columns + column]);
        nk_dot2_f64_serial_(&vertex_score, &vertex_score_compensation, search->gradient[row * columns + column],
                            weight);
        nk_dot2_f64_serial_(&vertex_curvature, &vertex_curvature_compensation,
                            vertex_gradient + vertex_gradient_compensation, weight);
    }
    vertex_score += vertex_score_compensation, vertex_curvature += vertex_curvature_compensation;
    if (4 * (vertex_score - search->plan_score) <= search->tolerance) return 0;
    search->step = nk_shapes_gromov_line_search_f64_serial_(vertex_score, vertex_curvature, search->plan_score);
    search->keep = 1 - search->step;
    return search->step != 0;
}

/** Adds the vertex's arcs to the f32 pair's plan the caller just stepped, and mixes the scores into
 *  its new ⟨G, P⟩ = keep² ⟨G, P⟩ + 2 keep step ⟨G, V⟩ + step² ⟨Gᵥ, V⟩, as ⟨Gᵥ, P⟩ is ⟨G, V⟩ for
 *  symmetric Dx and Dy, so no sum over the cells orders it. */
NUMKONG_INLINE void nk_shapes_gromov_land_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t const *vertex = search->vertex;
    nk_f64_t const keep = search->keep, step = search->step;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        nk_size_t const cell = vertex[arc] * columns + vertex[plan_stride + arc];
        nk_f64_t const weight = step * ((nk_f64_t)vertex[2 * plan_stride + arc] / search->mass);
        search->plan[cell] = search->plan[cell] + weight;
    }
    // Unfused on purpose, so every capability mixes the scores alike
    nk_f64_t const kept_score = keep * search->plan_score, stepped_score = step * search->vertex_score;
    nk_f64_t const kept_vertex = keep * search->vertex_score, stepped_curvature = step * search->vertex_curvature;
    nk_f64_t const towards = kept_score + stepped_score, away = kept_vertex + stepped_curvature;
    nk_f64_t const kept_towards = keep * towards, stepped_away = step * away;
    search->plan_score = kept_towards + stepped_away;
}

/** Like @c nk_shapes_gromov_land_f64_serial_ with the score compensated, for @c f64 clouds. */
NUMKONG_INLINE void nk_shapes_gromov_land_compensated_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_size_t const columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t const *vertex = search->vertex;
    nk_f64_t compensation = 0;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        nk_size_t const cell = vertex[arc] * columns + vertex[plan_stride + arc];
        nk_f64_t const weight = search->step * ((nk_f64_t)vertex[2 * plan_stride + arc] / search->mass);
        search->plan[cell] += weight;
        nk_dot2_f64_serial_(&search->plan_score, &compensation, search->gradient[cell], weight);
    }
    search->plan_score += compensation;
}

/** Moves a start on to what it owes next, a step or a solve, or returns 0 once it ends. */
NUMKONG_INLINE int nk_shapes_gromov_advance_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    nk_u32_t *start_plan = search->start ? search->improper_plan : search->vertex;
    if (search->awaiting == nk_shapes_gromov_opening_k) {
        search->awaiting = nk_shapes_gromov_start_step_k;
        // A start's potentials are free until its first solve opens them
        if (search->start != 2)
            nk_shapes_plan_sort_serial_(start_plan, search->plan_stride, search->arcs, search->rows, search->columns,
                                        (nk_u32_t *)search->potential);
        if (nk_shapes_gromov_open_f64_serial_(search)) return nk_shapes_plan_step_k;
    }
    if (search->awaiting == nk_shapes_gromov_solve_k) {
        if (!nk_shapes_gromov_aim_f64_serial_(search)) return 0;
        search->awaiting = nk_shapes_gromov_vertex_step_k;
        return nk_shapes_plan_step_k;
    }
    if (search->awaiting == nk_shapes_gromov_start_step_k) {
        search->step_index = 0;
        if (search->start != 2) search->plan_score = nk_shapes_gromov_score_f64_serial_(search, start_plan);
    }
    else {
        nk_shapes_gromov_land_f64_serial_(search);
        if (++search->step_index == 32) return 0;
    }
    search->awaiting = nk_shapes_gromov_solve_k;
    return nk_shapes_gromov_solver_f64_serial_(search);
}

/** Like @c nk_shapes_gromov_advance_f64_serial_ with every sum compensated, for @c f64 clouds. */
NUMKONG_INLINE int nk_shapes_gromov_advance_compensated_f64_serial_(nk_shapes_gromov_f64_serial_t *search) {
    if (search->awaiting == nk_shapes_gromov_opening_k) {
        search->awaiting = nk_shapes_gromov_start_step_k;
        if (nk_shapes_gromov_open_compensated_f64_serial_(search)) return nk_shapes_plan_step_k;
    }
    if (search->awaiting == nk_shapes_gromov_solve_k) {
        if (!nk_shapes_gromov_aim_compensated_f64_serial_(search)) return 0;
        search->awaiting = nk_shapes_gromov_vertex_step_k;
        return nk_shapes_plan_step_k;
    }
    if (search->awaiting == nk_shapes_gromov_start_step_k) search->step_index = 0;
    else {
        nk_shapes_gromov_land_compensated_f64_serial_(search);
        if (++search->step_index == 32) return 0;
    }
    search->awaiting = nk_shapes_gromov_solve_k;
    return nk_shapes_gromov_solver_f64_serial_(search);
}

/** The orthogonal Procrustes fit of a plan's cross-covariance. */
NUMKONG_INLINE void nk_shapes_gromov_fit_f64_serial_(nk_f64_t const *cross_covariance, nk_f64_t *fit) {
    nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f64_serial_(cross_covariance, svd_left, svd_diagonal, svd_right);
    // The McAdams factors are proper, so det H's sign moves into V to fit over O(3)
    if (nk_det3x3_f64_serial_(cross_covariance) < 0)
        svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
    nk_rotation_from_svd_f64_serial_(svd_left, svd_right, fit);
}

/** Returns what the caller owes next, a solver or @c nk_shapes_plan_step_k, or 0 past the last
 *  start, fitting the rotation of each start that lowered the loss. */
NUMKONG_INLINE int nk_shapes_gromov_next_f64_serial_(nk_shapes_gromov_f64_serial_t *search,
                                                     nk_shapes_workspace_f64_serial_t const *views,
                                                     nk_f64_t *rotation) {
    for (;; search->awaiting = nk_shapes_gromov_opening_k) {
        int const request = nk_shapes_gromov_advance_f64_serial_(search);
        if (request) return request;
        // Unfused on purpose, so every capability compares the same loss
        nk_f64_t const spreads = search->row_spread + search->column_spread, twice_score = 2 * search->plan_score;
        nk_f64_t const loss = spreads - twice_score;
        int const improved = loss < search->best, last_start = ++search->start == 3;
        if (!improved && last_start) return 0;
        if (!improved) continue;
        nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
        nk_f64_t const *plan = search->plan;
        search->best = loss;
        nk_f64_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t cell = 0; cell != rows * columns; ++cell) {
            nk_size_t const row = cell / columns, column = cell % columns;
            for (int axes = 0; axes != 9; ++axes)
                cross_covariance[axes] += plan[cell] * views->column_points[axes / 3 * stride + column] *
                                          views->row_points[axes % 3 * stride + row];
        }
        nk_shapes_gromov_fit_f64_serial_(cross_covariance, rotation);
        if (last_start) return 0;
    }
}

/** Like @c nk_shapes_gromov_next_f64_serial_ with every sum over cells and arcs compensated, for
 *  @c f64 clouds. */
NUMKONG_INLINE int nk_shapes_gromov_next_compensated_f64_serial_(nk_shapes_gromov_f64_serial_t *search,
                                                                 nk_shapes_workspace_f64_serial_t const *views,
                                                                 nk_f64_t *rotation) {
    for (;; search->awaiting = nk_shapes_gromov_opening_k) {
        int const request = nk_shapes_gromov_advance_compensated_f64_serial_(search);
        if (request) return request;
        nk_f64_t const loss = search->row_spread + search->column_spread - 2 * search->plan_score;
        int const improved = loss < search->best, last_start = ++search->start == 3;
        if (!improved && last_start) return 0;
        if (!improved) continue;
        nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
        search->best = loss;
        nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, compensations[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (nk_size_t cell = 0; cell != rows * columns; ++cell) {
            nk_size_t const row = cell / columns, column = cell % columns;
            for (int axes = 0; axes != 9; ++axes)
                nk_dot2_f64_serial_(&sums[axes], &compensations[axes],
                                    search->plan[cell] * views->column_points[axes / 3 * stride + column],
                                    views->row_points[axes % 3 * stride + row]);
        }
        nk_f64_t cross_covariance[9];
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell] + compensations[cell];
        nk_shapes_gromov_fit_f64_serial_(cross_covariance, rotation);
        if (last_start) return 0;
    }
}

/** Gromov-Wasserstein of one canonically ordered pair of f16 clouds, the search of
 *  @c nk_shapes_gromov_f64_serial_t in fixed point. The distances within each cloud round to
 *  @c distance_bits on the pair's scale, two to the power @c distance_exponent, so Dx × V × Dy over
 *  a plan V of integer flows is an exact 64-bit integer, which the gradient keeps shifted down by
 *  @c gradient_shift to the bits the simplex sums. A step toward a vertex mixes the gradient and
 *  the scores ⟨G, P⟩, ⟨G, V⟩ and ⟨Gᵥ, V⟩ in 32-bit fractions @c keep and @c step, ⟨V, G⟩ being ⟨P,
 *  Gᵥ⟩ as Dx and Dy are symmetric, and the line search reads exact differences of those scores in
 *  F32. The mass enters the tolerances and the mean score rather than a division per cell, and the
 *  dense plan stays in F32 for the fit. The costs −G of an assignment stay above the floor of the
 *  negated @c ceiling, the largest gradient the pair's bits allow. */
typedef struct nk_shapes_gromov_f16_serial_t {
    nk_i64_t *gradient, *potential;
    nk_u32_t *weights, *row_distances, *column_distances;
    nk_f32_t *plan;
    nk_u32_t *tree, *vertex;
    nk_u32_t const *improper_plan;
    nk_size_t rows, columns, cells, arcs, tree_stride, plan_stride, points_stride;
    nk_i64_t spreads, ceiling, plan_score, vertex_score, vertex_curvature, tolerance, gap_tolerance;
    nk_u64_t keep, step;
    nk_f32_t best;
    int distance_bits, distance_exponent, gradient_shift, start, step_index, awaiting;
} nk_shapes_gromov_f16_serial_t;

/** The distances within an f16 cloud on its pair's fixed point: each F32 root times @p scale,
 *  rounded, and those past @p limit, NaN among them, at it. */
NUMKONG_INLINE void nk_shapes_distances_f16_serial_(nk_f32_t const *points, nk_size_t count, nk_size_t stride,
                                                    nk_f32_t scale, nk_u32_t limit, nk_u32_t *distances) {
    for (nk_size_t first = 0; first != count; ++first) {
        distances[first * count + first] = 0;
        for (nk_size_t second = first + 1; second != count; ++second) {
            nk_f32_t const delta_x = points[first] - points[second];
            nk_f32_t const delta_y = points[stride + first] - points[stride + second];
            nk_f32_t const delta_z = points[2 * stride + first] - points[2 * stride + second];
            nk_f32_t const scaled =
                nk_sqrt_f32_serial_(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z) * scale + 0.5f;
            nk_u32_t const distance = scaled < (nk_f32_t)limit ? (nk_u32_t)scaled : limit;
            distances[first * count + second] = distances[second * count + first] = distance;
        }
    }
}

/** Binds a search to the workspace of a pair whose clouds reach @p row_radius and
 *  @p column_radius: the widest distances whose squared sums over the larger cloud's cells stay
 *  under 2⁶², at most 24 bits, on the scale that keeps twice the larger radius under them, and the
 *  pair's pricing tolerance on the gradient's scale. */
NUMKONG_INLINE void nk_shapes_gromov_bind_f16_serial_(nk_shapes_gromov_f16_serial_t *search,
                                                      nk_shapes_workspace_f16_serial_t const *views, nk_size_t rows,
                                                      nk_size_t columns, nk_f32_t row_radius, nk_f32_t column_radius) {
    nk_size_t const larger = rows > columns ? rows : columns, cells = rows * columns;
    int cell_bits = 1, mass_bits = 1;
    while ((larger * larger - 1) >> cell_bits) ++cell_bits;
    while ((cells - 1) >> mass_bits) ++mass_bits;
    int const distance_bits = (62 - cell_bits) / 2 < 24 ? (62 - cell_bits) / 2 : 24;
    int const solver_bits = 62 - cell_bits < 42 ? 62 - cell_bits : 42;
    int const gradient_bits = 2 * distance_bits + mass_bits;
    nk_fui32_t reach;
    reach.f = 2 * (row_radius > column_radius ? row_radius : column_radius);
    int const reach_exponent = (int)((reach.u >> 23) & 0xFF) - 126;
    int const scale_field = 127 + distance_bits - reach_exponent;
    search->distance_bits = distance_bits;
    search->distance_exponent = (scale_field < 1 ? 1 : scale_field > 254 ? 254 : scale_field) - 127;
    search->gradient_shift = gradient_bits > solver_bits ? gradient_bits - solver_bits : 0;
    search->gradient = views->matrices, search->weights = (nk_u32_t *)(views->matrices + views->matrix_stride);
    search->plan = (nk_f32_t *)(views->matrices + 2 * views->matrix_stride), search->potential = views->potential;
    search->row_distances = (nk_u32_t *)(views->matrices + 3 * views->matrix_stride);
    search->column_distances = search->row_distances + rows * rows;
    // Once its start spreads into the dense plan, the proper plan holds each step's vertex
    search->tree = views->tree, search->vertex = views->proper_plan, search->improper_plan = views->improper_plan;
    search->rows = rows, search->columns = columns, search->cells = cells;
    search->arcs = nk_shapes_plan_arcs_serial_(rows, columns), search->points_stride = views->points_stride;
    search->tree_stride = views->tree_stride, search->plan_stride = views->plan_stride;
    search->best = NUMKONG_F32_INF, search->start = 0, search->awaiting = nk_shapes_gromov_opening_k;
    // The transport tolerance per flow unit on the gradient's scale, and a gap of cells / 4 of them
    nk_f32_t const radii = row_radius + column_radius;
    nk_f32_t const tolerance = nk_shapes_ldexp_f32_serial_(radii * radii * (nk_f32_t)(rows + columns) * (nk_f32_t)cells,
                                                           2 * search->distance_exponent - 50 - search->gradient_shift);
    nk_f32_t const gap = tolerance * (nk_f32_t)cells / 4;
    search->tolerance = tolerance < 0x1p61f ? (nk_i64_t)tolerance : nk_shapes_infinity_f16_serial_();
    search->gap_tolerance = gap < 0x1p61f ? (nk_i64_t)gap : nk_shapes_infinity_f16_serial_();
}

/** Measures both clouds' distances, sums their spreads Σ D² / count² and bounds the gradient by the
 *  pair's bits, after Wasserstein-Procrustes, leaving the first start to the first @c next. */
NUMKONG_INLINE void nk_shapes_gromov_start_f16_serial_(nk_shapes_gromov_f16_serial_t *search,
                                                       nk_shapes_workspace_f16_serial_t const *views) {
    nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
    nk_fui32_t scale;
    scale.u = (nk_u32_t)(search->distance_exponent + 127) << 23;
    nk_u32_t const limit = (nk_u32_t)1 << search->distance_bits;
    nk_shapes_distances_f16_serial_(views->row_points, rows, stride, scale.f, limit, search->row_distances);
    nk_shapes_distances_f16_serial_(views->column_points, columns, stride, scale.f, limit, search->column_distances);
    nk_i64_t row_spread = 0, column_spread = 0;
    for (nk_size_t cell = 0; cell != rows * rows; ++cell)
        row_spread += (nk_i64_t)search->row_distances[cell] * search->row_distances[cell];
    for (nk_size_t cell = 0; cell != columns * columns; ++cell)
        column_spread += (nk_i64_t)search->column_distances[cell] * search->column_distances[cell];
    search->spreads = row_spread / (nk_i64_t)(rows * rows) + column_spread / (nk_i64_t)(columns * columns);
    search->ceiling = (nk_i64_t)(((nk_u64_t)search->cells << (2 * search->distance_bits)) >> search->gradient_shift);
}

/** Writes the weights W = V × Dy of a plan V given by its arcs, each adding its flow times a row of
 *  Dy to its row of W, under 2³² as a row's flows sum to its m units. */
NUMKONG_INLINE void nk_shapes_gromov_weights_f16_serial_(nk_shapes_gromov_f16_serial_t const *search,
                                                         nk_u32_t const *arcs) {
    nk_size_t const columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t *weights = search->weights;
    for (nk_size_t cell = 0; cell != search->cells; ++cell) weights[cell] = 0;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        nk_u32_t const flow = arcs[2 * plan_stride + arc];
        if (!flow) continue;
        nk_u32_t const *distances_from = search->column_distances + arcs[plan_stride + arc] * columns;
        nk_u32_t *weights_row = weights + arcs[arc] * columns;
        for (nk_size_t column = 0; column != columns; ++column) weights_row[column] += flow * distances_from[column];
    }
}

/** The inner product of the gradient with a plan given by its arcs, in flows. */
NUMKONG_INLINE nk_i64_t nk_shapes_gromov_score_f16_serial_(nk_shapes_gromov_f16_serial_t const *search,
                                                           nk_u32_t const *arcs) {
    nk_size_t const plan_stride = search->plan_stride;
    nk_i64_t score = 0;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc)
        score += (nk_i64_t)arcs[2 * plan_stride + arc] *
                 search->gradient[arcs[arc] * search->columns + arcs[plan_stride + arc]];
    return score;
}

/** Spreads the current start into the dense plan. Returns 1 when the caller owes the step that
 *  writes its gradient, which the product plan's outer product already holds with its score. */
NUMKONG_INLINE int nk_shapes_gromov_open_f16_serial_(nk_shapes_gromov_f16_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns, plan_stride = search->plan_stride;
    nk_f32_t const mass = (nk_f32_t)search->cells;
    nk_u32_t const *row_distances = search->row_distances, *column_distances = search->column_distances;
    nk_f32_t *plan = search->plan;
    nk_i64_t *gradient = search->gradient;
    if (search->start != 2) {
        nk_u32_t const *start_plan = search->start ? search->improper_plan : search->vertex;
        for (nk_size_t cell = 0; cell != search->cells; ++cell) plan[cell] = 0, gradient[cell] = 0;
        for (nk_size_t arc = 0; arc != search->arcs; ++arc)
            plan[start_plan[arc] * columns + start_plan[plan_stride + arc]] =
                (nk_f32_t)start_plan[2 * plan_stride + arc] / mass;
        nk_shapes_gromov_weights_f16_serial_(search, start_plan);
        search->keep = search->step = (nk_u64_t)1 << 32;
        return 1;
    }
    // The product plan's gradient is the outer product of the two matrices' row sums
    nk_u32_t *column_sums = search->weights;
    nk_i64_t score = 0;
    for (nk_size_t column = 0; column != columns; ++column) {
        nk_u32_t column_sum = 0;
        for (nk_size_t other = 0; other != columns; ++other) column_sum += column_distances[other * columns + column];
        column_sums[column] = column_sum;
    }
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_u64_t row_sum = 0;
        for (nk_size_t other = 0; other != rows; ++other) row_sum += row_distances[row * rows + other];
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_i64_t const cell = (nk_i64_t)((row_sum * column_sums[column]) >> search->gradient_shift);
            plan[row * columns + column] = 1 / mass, gradient[row * columns + column] = cell, score += cell;
        }
    }
    search->plan_score = score;
    return 0;
}

/** Readies a start's first solve and returns its solver: an empty assignment between equal
 *  clouds, else a northwest-corner tree. */
NUMKONG_INLINE int nk_shapes_gromov_solver_f16_serial_(nk_shapes_gromov_f16_serial_t const *search) {
    nk_size_t const rows = search->rows, columns = search->columns;
    if (rows != columns) {
        if (!search->step_index) nk_shapes_northwest_corner_serial_(rows, columns, search->tree, search->tree_stride);
        return nk_shapes_solve_simplex_k;
    }
    if (!search->step_index)
        nk_shapes_assignment_open_f16_serial_(search->tree, search->tree_stride, search->potential,
                                              search->points_stride, rows, -search->ceiling);
    return nk_shapes_solve_assignment_k;
}

/** Scores the last solve's vertex against the plan and takes the exact line-search step toward it
 *  in 32-bit fractions. Returns 1 when the caller owes that step, or 0 once the gap or the line
 *  search ends the start. */
NUMKONG_INLINE int nk_shapes_gromov_aim_f16_serial_(nk_shapes_gromov_f16_serial_t *search) {
    nk_size_t const rows = search->rows, columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t const *vertex = search->vertex;
    if (rows == columns) nk_shapes_assignment_arcs_serial_(rows, search->tree, search->vertex, plan_stride);
    else nk_shapes_tree_arcs_serial_(rows, columns, search->tree, search->tree_stride, search->vertex, plan_stride);
    nk_shapes_gromov_weights_f16_serial_(search, vertex);
    nk_i64_t vertex_curvature = 0;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc) {
        nk_size_t const row = vertex[arc], column = vertex[plan_stride + arc];
        nk_u64_t vertex_gradient = 0;
        for (nk_size_t other = 0; other != rows; ++other)
            vertex_gradient += (nk_u64_t)search->row_distances[row * rows + other] *
                               search->weights[other * columns + column];
        vertex_curvature += (nk_i64_t)vertex[2 * plan_stride + arc] *
                            (nk_i64_t)(vertex_gradient >> search->gradient_shift);
    }
    nk_i64_t const vertex_score = nk_shapes_gromov_score_f16_serial_(search, vertex);
    search->vertex_score = vertex_score, search->vertex_curvature = vertex_curvature;
    if (vertex_score - search->plan_score <= search->gap_tolerance) return 0;
    nk_f32_t const slope = (nk_f32_t)(vertex_score - search->plan_score);
    nk_f32_t const curvature = (nk_f32_t)((vertex_curvature - vertex_score) - (vertex_score - search->plan_score));
    nk_f32_t const quadratic = -2 * curvature, linear = -4 * slope;
    nk_f32_t step = quadratic + linear < 0 ? 1 : 0;
    if (quadratic > 0) {
        step = -linear / (2 * quadratic);
        step = step < 0 ? 0 : step > 1 ? 1 : step;
    }
    search->step = (nk_u64_t)(step * 0x1p32f), search->keep = ((nk_u64_t)1 << 32) - search->step;
    return search->step != 0;
}

/** Adds the vertex's arcs to the plan the caller just stepped, and mixes the scores into its new
 *  ⟨G, P⟩. */
NUMKONG_INLINE void nk_shapes_gromov_land_f16_serial_(nk_shapes_gromov_f16_serial_t *search) {
    nk_size_t const columns = search->columns, plan_stride = search->plan_stride;
    nk_u32_t const *vertex = search->vertex;
    nk_u64_t const keep = search->keep, step = search->step;
    nk_f32_t const weight = (nk_f32_t)step * 0x1p-32f / (nk_f32_t)search->cells;
    for (nk_size_t arc = 0; arc != search->arcs; ++arc)
        search->plan[vertex[arc] * columns + vertex[plan_stride + arc]] += weight *
                                                                           (nk_f32_t)vertex[2 * plan_stride + arc];
    nk_u64_t const plan_score = (nk_u64_t)search->plan_score, vertex_score = (nk_u64_t)search->vertex_score;
    nk_u64_t const towards = nk_shapes_mix_u64_serial_(plan_score, keep) +
                             nk_shapes_mix_u64_serial_(vertex_score, step);
    nk_u64_t const away = nk_shapes_mix_u64_serial_(vertex_score, keep) +
                          nk_shapes_mix_u64_serial_((nk_u64_t)search->vertex_curvature, step);
    search->plan_score = (nk_i64_t)(nk_shapes_mix_u64_serial_(towards, keep) + nk_shapes_mix_u64_serial_(away, step));
}

/** Moves a start on to what it owes next, a step or a solve, or returns 0 once it ends. */
NUMKONG_INLINE int nk_shapes_gromov_advance_f16_serial_(nk_shapes_gromov_f16_serial_t *search) {
    if (search->awaiting == nk_shapes_gromov_opening_k) {
        search->awaiting = nk_shapes_gromov_start_step_k;
        if (nk_shapes_gromov_open_f16_serial_(search)) return nk_shapes_plan_step_k;
    }
    if (search->awaiting == nk_shapes_gromov_solve_k) {
        if (!nk_shapes_gromov_aim_f16_serial_(search)) return 0;
        search->awaiting = nk_shapes_gromov_vertex_step_k;
        return nk_shapes_plan_step_k;
    }
    if (search->awaiting == nk_shapes_gromov_start_step_k) {
        search->step_index = 0;
        if (search->start != 2)
            search->plan_score = nk_shapes_gromov_score_f16_serial_(
                search, search->start ? search->improper_plan : search->vertex);
    }
    else {
        nk_shapes_gromov_land_f16_serial_(search);
        if (++search->step_index == 32) return 0;
    }
    search->awaiting = nk_shapes_gromov_solve_k;
    return nk_shapes_gromov_solver_f16_serial_(search);
}

/** Returns what the caller owes next, a solver or @c nk_shapes_plan_step_k, or 0 past the last
 *  start, fitting the rotation of each start that lowered the loss over O(3) in F32. */
NUMKONG_INLINE int nk_shapes_gromov_next_f16_serial_(nk_shapes_gromov_f16_serial_t *search,
                                                     nk_shapes_workspace_f16_serial_t const *views,
                                                     nk_f32_t *rotation) {
    for (;; search->awaiting = nk_shapes_gromov_opening_k) {
        int const request = nk_shapes_gromov_advance_f16_serial_(search);
        if (request) return request;
        nk_i64_t const cells = (nk_i64_t)search->cells;
        nk_i64_t const mean_score = ((search->plan_score / cells) << search->gradient_shift) / cells;
        nk_f32_t const loss = nk_shapes_ldexp_f32_serial_((nk_f32_t)(search->spreads - 2 * mean_score),
                                                          -2 * search->distance_exponent);
        int const improved = loss < search->best, last_start = ++search->start == 3;
        if (!improved && last_start) return 0;
        if (!improved) continue;
        nk_size_t const rows = search->rows, columns = search->columns, stride = views->points_stride;
        nk_f32_t const *plan = search->plan;
        search->best = loss;
        nk_f32_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, svd_left[9], svd_diagonal[9], svd_right[9];
        for (nk_size_t cell = 0; cell != rows * columns; ++cell) {
            nk_size_t const row = cell / columns, column = cell % columns;
            for (int axes = 0; axes != 9; ++axes)
                cross_covariance[axes] += plan[cell] * views->column_points[axes / 3 * stride + column] *
                                          views->row_points[axes % 3 * stride + row];
        }
        nk_svd3x3_f32_serial_(cross_covariance, svd_left, svd_diagonal, svd_right);
        // The McAdams factors are proper, so det H's sign moves into V to fit over O(3)
        if (nk_det3x3_f32_serial_(cross_covariance) < 0)
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
        nk_rotation_from_svd_f32_serial_(svd_left, svd_right, rotation);
        if (last_start) return 0;
    }
}

NUMKONG_INLINE nk_f32_t nk_shapes_gromov_wasserstein_f16_serial_(nk_shapes_workspace_f16_serial_t const *views,
                                                                 nk_size_t rows, nk_size_t columns, nk_i64_t tolerance,
                                                                 nk_f32_t row_radius, nk_f32_t column_radius,
                                                                 nk_f32_t *rotation) {
    nk_shapes_gromov_f16_serial_t search;
    nk_shapes_wasserstein_procrustes_f16_serial_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f16_serial_(&search, views, rows, columns, row_radius, column_radius);
    nk_shapes_gromov_start_f16_serial_(&search, views);
    for (int request; (request = nk_shapes_gromov_next_f16_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f16_serial_(search.plan, search.gradient, search.weights, search.row_distances, rows,
                                            columns, search.keep, search.step, search.gradient_shift);
        else
            nk_shapes_transport_f16_serial_(views, search.gradient, rows, columns, search.tolerance, request,
                                            NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_gromov_wasserstein_f32_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                 nk_size_t rows, nk_size_t columns, nk_f64_t tolerance,
                                                                 nk_f64_t const *row_distances,
                                                                 nk_f64_t const *column_distances, nk_f64_t *rotation) {
    nk_shapes_gromov_f64_serial_t search;
    nk_shapes_wasserstein_procrustes_f32_serial_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f64_serial_(&search, views, rows, columns, row_distances, column_distances, tolerance);
    nk_shapes_gromov_start_f64_serial_(&search);
    for (int request; (request = nk_shapes_gromov_next_f64_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            nk_shapes_plan_step_f64_serial_(search.plan, search.gradient, search.weights, row_distances,
                                            views->rotated_points, rows, columns, search.keep, search.step);
        else
            nk_shapes_transport_f64_serial_(views, search.gradient, rows, columns, search.tolerance, request,
                                            NUMKONG_NULL);
    }
    return search.best;
}

NUMKONG_INLINE nk_f64_t nk_shapes_gromov_wasserstein_f64_serial_(nk_shapes_workspace_f64_serial_t const *views,
                                                                 nk_size_t rows, nk_size_t columns, nk_f64_t tolerance,
                                                                 nk_f64_t const *row_distances,
                                                                 nk_f64_t const *column_distances, nk_f64_t *rotation) {
    nk_shapes_gromov_f64_serial_t search;
    nk_shapes_wasserstein_procrustes_f64_serial_(views, rows, columns, tolerance, rotation);
    nk_shapes_gromov_bind_f64_serial_(&search, views, rows, columns, row_distances, column_distances, tolerance);
    nk_shapes_gromov_start_compensated_f64_serial_(&search);
    for (int request; (request = nk_shapes_gromov_next_compensated_f64_serial_(&search, views, rotation)) != 0;) {
        if (request == nk_shapes_plan_step_k)
            search.plan_score = nk_shapes_plan_step_compensated_f64_serial_(
                search.plan, search.gradient, search.weights, row_distances, rows, columns, search.keep, search.step);
        else
            nk_shapes_transport_compensated_f64_serial_(views, search.gradient, rows, columns, search.tolerance,
                                                        request, NUMKONG_NULL);
    }
    return search.best;
}

/** The canonical order of a transport pair, by points, spreads, radius and then packed bytes, so
 *  swapping the sides solves the same problem; the widening of a pack into workspace points; and
 *  the opening of a pair in that order, which returns 0 on an empty cloud and widens none. */
#define nk_define_shapes_transport_(input_type, math_type, state_type, load_and_convert)                              \
    NUMKONG_INLINE int nk_shapes_column_first_##input_type##_serial_(void const *row_packed,                          \
                                                                     void const *column_packed) {                     \
        nk_shapes_packed_header_##math_type##_t const *row_header =                                                   \
            (nk_shapes_packed_header_##math_type##_t const *)row_packed;                                              \
        nk_shapes_packed_header_##math_type##_t const *column_header =                                                \
            (nk_shapes_packed_header_##math_type##_t const *)column_packed;                                           \
        if (row_header->points != column_header->points) return column_header->points < row_header->points;           \
        for (int axis = 0; axis != 3; ++axis)                                                                         \
            if (row_header->spreads[axis] != column_header->spreads[axis])                                            \
                return column_header->spreads[axis] < row_header->spreads[axis];                                      \
        if (row_header->max_radius != column_header->max_radius)                                                      \
            return column_header->max_radius < row_header->max_radius;                                                \
        nk_size_t axis_stride;                                                                                        \
        nk_u8_t const *row_bytes = (nk_u8_t const *)nk_shapes_packed_axes_##input_type##_serial_(row_packed,          \
                                                                                                 &axis_stride);       \
        nk_u8_t const *column_bytes = (nk_u8_t const *)nk_shapes_packed_axes_##input_type##_serial_(column_packed,    \
                                                                                                    &axis_stride);    \
        nk_size_t const axis_bytes = axis_stride * sizeof(nk_##input_type##_t);                                       \
        nk_size_t const points_bytes = (nk_size_t)row_header->points * sizeof(nk_##input_type##_t);                   \
        for (nk_size_t axis_offset = 0; axis_offset != 3 * axis_bytes; axis_offset += axis_bytes)                     \
            for (nk_size_t byte_index = axis_offset; byte_index != axis_offset + points_bytes; ++byte_index)          \
                if (row_bytes[byte_index] != column_bytes[byte_index])                                                \
                    return column_bytes[byte_index] < row_bytes[byte_index];                                          \
        return column_header->scale < row_header->scale;                                                              \
    }                                                                                                                 \
    NUMKONG_INLINE void nk_shapes_widen_##input_type##_serial_(void const *packed, nk_##math_type##_t *points,        \
                                                               nk_size_t points_stride, nk_##math_type##_t factor) {  \
        nk_size_t axis_stride;                                                                                        \
        nk_##input_type##_t const *axes = nk_shapes_packed_axes_##input_type##_serial_(packed, &axis_stride);         \
        nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_##math_type##_t const *)packed)->points;         \
        for (int axis = 0; axis != 3; ++axis)                                                                         \
            for (nk_size_t index = 0; index != count; ++index) {                                                      \
                nk_##math_type##_t *point = points + axis * points_stride + index;                                    \
                load_and_convert(axes + axis * axis_stride + index, point);                                           \
                *point *= factor;                                                                                     \
            }                                                                                                         \
    }                                                                                                                 \
    NUMKONG_INLINE int nk_shapes_pair_open_##input_type##_serial_(                                                    \
        nk_shapes_pair_##state_type##_serial_t *pair, void const *a_packed, void const *b_packed,                     \
        nk_shapes_workspace_##state_type##_serial_t *views) {                                                         \
        pair->swapped = nk_shapes_column_first_##input_type##_serial_(a_packed, b_packed);                            \
        pair->row_packed = pair->swapped ? b_packed : a_packed;                                                       \
        pair->column_packed = pair->swapped ? a_packed : b_packed;                                                    \
        nk_shapes_packed_header_##math_type##_t const *row_header =                                                   \
            (nk_shapes_packed_header_##math_type##_t const *)pair->row_packed;                                        \
        nk_shapes_packed_header_##math_type##_t const *column_header =                                                \
            (nk_shapes_packed_header_##math_type##_t const *)pair->column_packed;                                     \
        pair->rows = (nk_size_t)row_header->points, pair->columns = (nk_size_t)column_header->points;                 \
        for (int cell = 0; cell != 9; ++cell) pair->inner[cell] = cell % 4 ? 0 : 1;                                   \
        pair->unit = nk_shapes_pair_unit_##math_type##_serial_(pair->row_packed, pair->column_packed, pair->factors); \
        if (!pair->rows || !pair->columns) return 0;                                                                  \
        nk_shapes_widen_##input_type##_serial_(pair->row_packed, views->row_points, views->points_stride,             \
                                               pair->factors[0]);                                                     \
        nk_shapes_widen_##input_type##_serial_(pair->column_packed, views->column_points, views->points_stride,       \
                                               pair->factors[1]);                                                     \
        nk_##math_type##_t const radii = row_header->max_radius * pair->factors[0] +                                  \
                                         column_header->max_radius * pair->factors[1];                                \
        nk_size_t const points = pair->rows + pair->columns;                                                          \
        pair->tolerance = nk_shapes_pair_tolerance_##state_type##_serial_(                                            \
            views, radii * radii, points, nk_shapes_transport_roundings_(nk_##input_type##_k, points));               \
        return 1;                                                                                                     \
    }

nk_define_shapes_transport_(f16, f32, f16, nk_f16_to_f32_serial_)
nk_define_shapes_transport_(f32, f64, f64, nk_assign_from_to_)
nk_define_shapes_transport_(f64, f64, f64, nk_assign_from_to_)

/** The @c _serial pack, pack-reading, unpack and workspace-size kernels of one input type, which
 *  every capability shares. */
#define nk_define_shapes_(input_type, math_type)                                                                       \
    NUMKONG_INLINE nk_status_t nk_shapes_pack_cloud_##input_type##_serial_(nk_##input_type##_t const *points,          \
                                                                           nk_size_t count, void *packed) {            \
        if (sizeof(nk_##input_type##_t) == 2 && !nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;   \
        nk_##math_type##_t centroid[3], covariance[6];                                                                 \
        nk_shapes_moments_##input_type##_serial_(points, count, centroid, covariance);                                 \
        nk_shapes_pack_##input_type##_serial_(points, count, centroid, covariance, 1, packed);                         \
        nk_##math_type##_t const scale = nk_shapes_safe_scale_##input_type##_serial_(points, count, centroid, packed); \
        if (scale != 1) nk_shapes_pack_##input_type##_serial_(points, count, centroid, covariance, scale, packed);     \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_shapes_pack_normalized_cloud_##input_type##_serial_(                                 \
        nk_##input_type##_t const *points, nk_size_t count, void *packed) {                                            \
        if (sizeof(nk_##input_type##_t) == 2 && !nk_shapes_pack_fits_f16_(count)) return nk_unexpected_dimensions_k;   \
        nk_##math_type##_t centroid[3], covariance[6];                                                                 \
        nk_##math_type##_t const radius = nk_shapes_moments_##input_type##_serial_(points, count, centroid,            \
                                                                                   covariance);                        \
        nk_shapes_pack_##input_type##_serial_(points, count, centroid, covariance,                                     \
                                              nk_shapes_normalized_scale_##math_type##_serial_(radius), packed);       \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_shapes_packed_poses_##input_type##_serial(                                              \
        void const *packed_host, nk_size_t *points, nk_##math_type##_t *centroids, nk_##math_type##_t *frames,         \
        nk_##math_type##_t *scales, nk_##math_type##_t *spreads, nk_##math_type##_t *max_radii,                        \
        nk_size_t clouds_begin, nk_size_t clouds_end) {                                                                \
        nk_size_t const clouds = (nk_size_t)((nk_shapes_packed_host_t const *)packed_host)->clouds;                    \
        if (clouds_end > clouds) clouds_end = clouds;                                                                  \
        if (clouds_begin > clouds_end) clouds_begin = clouds_end;                                                      \
        nk_shapes_packed_header_##math_type##_t const *poses = (nk_shapes_packed_header_##math_type##_t const *)       \
            nk_shapes_head_poses_serial_(nk_shapes_host_head_serial_(packed_host), clouds);                            \
        for (nk_size_t cloud = clouds_begin; cloud != clouds_end; ++cloud) {                                           \
            nk_shapes_packed_header_##math_type##_t const *pose = poses + cloud;                                       \
            nk_size_t const row = cloud - clouds_begin;                                                                \
            nk_##math_type##_t const unit = nk_shapes_unit_##math_type##_serial_(pose);                                \
            if (points) points[row] = (nk_size_t)pose->points;                                                         \
            for (int axis = 0; axis != 3; ++axis) {                                                                    \
                if (centroids) centroids[row * 3 + axis] = pose->centroid[axis];                                       \
                if (spreads) spreads[row * 3 + axis] = pose->spreads[axis] * unit * unit;                              \
            }                                                                                                          \
            for (int component = 0; component != 4; ++component)                                                       \
                if (frames) frames[row * 4 + component] = pose->frame[component];                                      \
            if (scales) scales[row] = pose->scale;                                                                     \
            if (max_radii) max_radii[row] = pose->max_radius * unit;                                                   \
        }                                                                                                              \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_shapes_unpack_##input_type##_serial(void const *packed_host, void const *packed_device, \
                                                                   nk_size_t index, nk_##input_type##_t *points,       \
                                                                   nk_stream_t stream) {                               \
        if (stream) return nk_device_memory_mismatch_k;                                                                \
        if (index >= ((nk_shapes_packed_host_t const *)packed_host)->clouds) return nk_unexpected_dimensions_k;        \
        nk_shapes_unpack_##input_type##_serial_(nk_shapes_pack_serial_(nk_shapes_packs_serial_(packed_device), index), \
                                                points);                                                               \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_chamfers_packed_workspace_##input_type##_serial(                                        \
        nk_size_t row_points, nk_size_t column_points, nk_workspace_t *workspace, nk_stream_t stream) {                \
        nk_workspace_fill_device_(workspace, 0, 0, 0);                                                                 \
        nk_unused_(stream);                                                                                            \
        workspace->device.fastest_bytes = nk_chamfers_workspace_bytes_##input_type##_serial_(row_points,               \
                                                                                             column_points);           \
        workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;      \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_##input_type##_serial(                           \
        nk_size_t row_points, nk_size_t column_points, nk_workspace_t *workspace, nk_stream_t stream) {                \
        nk_workspace_fill_device_(workspace, 0, 0, 0);                                                                 \
        nk_unused_(stream);                                                                                            \
        workspace->device.fastest_bytes = nk_wassersteinprocrustes_workspace_bytes_##input_type##_serial_(             \
            row_points, column_points);                                                                                \
        workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;      \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_##input_type##_serial(                              \
        nk_size_t row_points, nk_size_t column_points, nk_workspace_t *workspace, nk_stream_t stream) {                \
        nk_workspace_fill_device_(workspace, 0, 0, 0);                                                                 \
        nk_unused_(stream);                                                                                            \
        workspace->device.fastest_bytes = nk_gromovwassersteins_workspace_bytes_##input_type##_serial_(row_points,     \
                                                                                                       column_points); \
        workspace->device.smallest_bytes = workspace->device.fastest_bytes, workspace->device.bytes_per_slot = 0;      \
        return nk_success_k;                                                                                           \
    }

/** A lower bound of two packs' Hausdorff distance on their unit: the gap between their largest
 *  norms, less 8 roundings, as each is stored 3 off and the gap and computed distance add 5. */
NUMKONG_INLINE nk_f32_t nk_shapes_radius_gap_f32_serial_(void const *row_packed, void const *column_packed) {
    nk_f32_t factors[2];
    nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_f32_t const row_radius = ((nk_shapes_packed_header_f32_t const *)row_packed)->max_radius * factors[0];
    nk_f32_t const column_radius = ((nk_shapes_packed_header_f32_t const *)column_packed)->max_radius * factors[1];
    nk_f32_t const slack = 8 * 0x1p-24f * (row_radius + column_radius);
    nk_f32_t const gap = nk_f32_abs_(row_radius - column_radius) - slack;
    return gap > 0 ? gap : 0;
}

/** @copydoc nk_shapes_radius_gap_f32_serial_ */
NUMKONG_INLINE nk_f64_t nk_shapes_radius_gap_f64_serial_(void const *row_packed, void const *column_packed) {
    nk_f64_t factors[2];
    nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_f64_t const row_radius = ((nk_shapes_packed_header_f64_t const *)row_packed)->max_radius * factors[0];
    nk_f64_t const column_radius = ((nk_shapes_packed_header_f64_t const *)column_packed)->max_radius * factors[1];
    nk_f64_t const slack = 8 * 0x1p-53 * (row_radius + column_radius);
    nk_f64_t const difference = row_radius - column_radius;
    nk_f64_t const gap = (difference < 0 ? -difference : difference) - slack;
    return gap > 0 ? gap : 0;
}

/** Chamfer flips of @c f16 packs through a nearest pass each way; past @p limit after the
 *  first direction it skips the second, leaving per-flip lower bounds. */
NUMKONG_INLINE void nk_shapes_chamfer_directed_f16_serial_(void const *row_packed, void const *column_packed,
                                                           nk_f32_t const *factors, nk_f32_t limit,
                                                           nk_f32_t *chamfers) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f32_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) chamfers[flip] = rows == columns ? 0 : NUMKONG_F32_INF;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_serial_(row_packed, &row_stride);
    nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_serial_(column_packed, &column_stride);
    nk_f32_t forward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_f32_t forward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_shapes_nearest_f16_serial_(row_axes, row_stride, rows, column_axes, column_stride, columns, factors[0],
                                  factors[1], forward_sums, forward_maxima);
    nk_f32_t const row_count = (nk_f32_t)rows, column_count = (nk_f32_t)columns;
    nk_f32_t least = NUMKONG_F32_INF;
    for (int flip = 0; flip != 8; ++flip) {
        chamfers[flip] = forward_sums[flip] / row_count / 2;
        least = chamfers[flip] < least ? chamfers[flip] : least;
    }
    if (least > limit) return;
    nk_shapes_nearest_f16_serial_(column_axes, column_stride, columns, row_axes, row_stride, rows, factors[1],
                                  factors[0], backward_sums, backward_maxima);
    for (int flip = 0; flip != 8; ++flip)
        chamfers[flip] = (forward_sums[flip] / row_count + backward_sums[flip] / column_count) / 2;
}

/** Hausdorff flips of @c f16 packs through a nearest pass each way, stopping as the Chamfer
 *  one does, and before reading a point when the packs' largest norms alone settle it. */
NUMKONG_INLINE void nk_shapes_hausdorff_directed_f16_serial_(void const *row_packed, void const *column_packed,
                                                             nk_f32_t const *factors, nk_f32_t limit,
                                                             nk_f32_t *hausdorffs) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f32_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = rows == columns ? 0 : NUMKONG_F32_INF;
        return;
    }
    nk_f32_t const gap = nk_shapes_radius_gap_f32_serial_(row_packed, column_packed);
    if (gap > limit) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = gap;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_serial_(row_packed, &row_stride);
    nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_serial_(column_packed, &column_stride);
    nk_f32_t forward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_f32_t backward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = 0;
    nk_shapes_nearest_f16_serial_(row_axes, row_stride, rows, column_axes, column_stride, columns, factors[0],
                                  factors[1], forward_sums, hausdorffs);
    nk_f32_t least = NUMKONG_F32_INF;
    for (int flip = 0; flip != 8; ++flip) least = hausdorffs[flip] < least ? hausdorffs[flip] : least;
    if (least > limit) return;
    nk_shapes_nearest_f16_serial_(column_axes, column_stride, columns, row_axes, row_stride, rows, factors[1],
                                  factors[0], backward_sums, backward_maxima);
    for (int flip = 0; flip != 8; ++flip)
        hausdorffs[flip] = backward_maxima[flip] > hausdorffs[flip] ? backward_maxima[flip] : hausdorffs[flip];
}

/** Chamfer flips of @c f32 packs through a nearest pass each way; past @p limit after the
 *  first direction it skips the second, leaving per-flip lower bounds. */
NUMKONG_INLINE void nk_shapes_chamfer_directed_f32_serial_(void const *row_packed, void const *column_packed,
                                                           nk_f64_t const *factors, nk_f64_t limit,
                                                           nk_f64_t *chamfers) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) chamfers[flip] = rows == columns ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_serial_(row_packed, &row_stride);
    nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_serial_(column_packed, &column_stride);
    nk_f64_t forward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_f64_t forward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_shapes_nearest_f32_serial_(row_axes, row_stride, rows, column_axes, column_stride, columns, factors[0],
                                  factors[1], forward_sums, forward_maxima);
    nk_f64_t const row_count = (nk_f64_t)rows, column_count = (nk_f64_t)columns;
    nk_f64_t least = NUMKONG_F64_INF;
    for (int flip = 0; flip != 8; ++flip) {
        chamfers[flip] = forward_sums[flip] / row_count / 2;
        least = chamfers[flip] < least ? chamfers[flip] : least;
    }
    if (least > limit) return;
    nk_shapes_nearest_f32_serial_(column_axes, column_stride, columns, row_axes, row_stride, rows, factors[1],
                                  factors[0], backward_sums, backward_maxima);
    for (int flip = 0; flip != 8; ++flip)
        chamfers[flip] = (forward_sums[flip] / row_count + backward_sums[flip] / column_count) / 2;
}

/** Hausdorff flips of @c f32 packs through a nearest pass each way, stopping as the Chamfer
 *  one does, and before reading a point when the packs' largest norms alone settle it. */
NUMKONG_INLINE void nk_shapes_hausdorff_directed_f32_serial_(void const *row_packed, void const *column_packed,
                                                             nk_f64_t const *factors, nk_f64_t limit,
                                                             nk_f64_t *hausdorffs) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = rows == columns ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_f64_t const gap = nk_shapes_radius_gap_f64_serial_(row_packed, column_packed);
    if (gap > limit) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = gap;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_serial_(row_packed, &row_stride);
    nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_serial_(column_packed, &column_stride);
    nk_f64_t forward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_f64_t backward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = 0;
    nk_shapes_nearest_f32_serial_(row_axes, row_stride, rows, column_axes, column_stride, columns, factors[0],
                                  factors[1], forward_sums, hausdorffs);
    nk_f64_t least = NUMKONG_F64_INF;
    for (int flip = 0; flip != 8; ++flip) least = hausdorffs[flip] < least ? hausdorffs[flip] : least;
    if (least > limit) return;
    nk_shapes_nearest_f32_serial_(column_axes, column_stride, columns, row_axes, row_stride, rows, factors[1],
                                  factors[0], backward_sums, backward_maxima);
    for (int flip = 0; flip != 8; ++flip)
        hausdorffs[flip] = backward_maxima[flip] > hausdorffs[flip] ? backward_maxima[flip] : hausdorffs[flip];
}

/** Chamfer flips of @c f64 packs through a nearest pass each way; past @p limit after the
 *  first direction it skips the second, leaving per-flip lower bounds. */
NUMKONG_INLINE void nk_shapes_chamfer_directed_f64_serial_(void const *row_packed, void const *column_packed,
                                                           nk_f64_t const *factors, nk_f64_t limit,
                                                           nk_f64_t *chamfers) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) chamfers[flip] = rows == columns ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f64_t const *row_axes = nk_shapes_packed_axes_f64_serial_(row_packed, &row_stride);
    nk_f64_t const *column_axes = nk_shapes_packed_axes_f64_serial_(column_packed, &column_stride);
    nk_f64_t forward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_f64_t forward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_shapes_nearest_f64_serial_(row_axes, row_stride, rows, column_axes, column_stride, columns, factors[0],
                                  factors[1], forward_sums, forward_maxima);
    nk_f64_t const row_count = (nk_f64_t)rows, column_count = (nk_f64_t)columns;
    nk_f64_t least = NUMKONG_F64_INF;
    for (int flip = 0; flip != 8; ++flip) {
        chamfers[flip] = forward_sums[flip] / row_count / 2;
        least = chamfers[flip] < least ? chamfers[flip] : least;
    }
    if (least > limit) return;
    nk_shapes_nearest_f64_serial_(column_axes, column_stride, columns, row_axes, row_stride, rows, factors[1],
                                  factors[0], backward_sums, backward_maxima);
    for (int flip = 0; flip != 8; ++flip)
        chamfers[flip] = (forward_sums[flip] / row_count + backward_sums[flip] / column_count) / 2;
}

/** Hausdorff flips of @c f64 packs through a nearest pass each way, stopping as the Chamfer
 *  one does, and before reading a point when the packs' largest norms alone settle it. */
NUMKONG_INLINE void nk_shapes_hausdorff_directed_f64_serial_(void const *row_packed, void const *column_packed,
                                                             nk_f64_t const *factors, nk_f64_t limit,
                                                             nk_f64_t *hausdorffs) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = rows == columns ? 0 : NUMKONG_F64_INF;
        return;
    }
    nk_f64_t const gap = nk_shapes_radius_gap_f64_serial_(row_packed, column_packed);
    if (gap > limit) {
        for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = gap;
        return;
    }
    nk_size_t row_stride, column_stride;
    nk_f64_t const *row_axes = nk_shapes_packed_axes_f64_serial_(row_packed, &row_stride);
    nk_f64_t const *column_axes = nk_shapes_packed_axes_f64_serial_(column_packed, &column_stride);
    nk_f64_t forward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, backward_sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    nk_f64_t backward_maxima[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] = 0;
    nk_shapes_nearest_f64_serial_(row_axes, row_stride, rows, column_axes, column_stride, columns, factors[0],
                                  factors[1], forward_sums, hausdorffs);
    nk_f64_t least = NUMKONG_F64_INF;
    for (int flip = 0; flip != 8; ++flip) least = hausdorffs[flip] < least ? hausdorffs[flip] : least;
    if (least > limit) return;
    nk_shapes_nearest_f64_serial_(column_axes, column_stride, columns, row_axes, row_stride, rows, factors[1],
                                  factors[0], backward_sums, backward_maxima);
    for (int flip = 0; flip != 8; ++flip)
        hausdorffs[flip] = backward_maxima[flip] > hausdorffs[flip] ? backward_maxima[flip] : hausdorffs[flip];
}

/** Chamfer flips of a pair of @c f16 packs, the directed passes on the pair's unit with @p limit
 *  moved onto it, then each flip moved back, all by exact powers of two. Every capability scores
 *  pairs past the unit of in-range clouds here. */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f16_serial_(void const *row_packed, void const *column_packed,
                                                        nk_f32_t limit, nk_f32_t *chamfers) {
    nk_f32_t factors[2];
    nk_f32_t const unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_shapes_chamfer_directed_f16_serial_(row_packed, column_packed, factors, limit / unit, chamfers);
    for (int flip = 0; flip != 8; ++flip) chamfers[flip] *= unit;
}

/** @copydoc nk_shapes_chamfer_flips_f16_serial_ */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f32_serial_(void const *row_packed, void const *column_packed,
                                                        nk_f64_t limit, nk_f64_t *chamfers) {
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_shapes_chamfer_directed_f32_serial_(row_packed, column_packed, factors, limit / unit, chamfers);
    for (int flip = 0; flip != 8; ++flip) chamfers[flip] *= unit;
}

/** @copydoc nk_shapes_chamfer_flips_f16_serial_ */
NUMKONG_INLINE void nk_shapes_chamfer_flips_f64_serial_(void const *row_packed, void const *column_packed,
                                                        nk_f64_t limit, nk_f64_t *chamfers) {
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_shapes_chamfer_directed_f64_serial_(row_packed, column_packed, factors, limit / unit, chamfers);
    for (int flip = 0; flip != 8; ++flip) chamfers[flip] *= unit;
}

/** @copydoc nk_shapes_chamfer_flips_f16_serial_ */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f16_serial_(void const *row_packed, void const *column_packed,
                                                          nk_f32_t limit, nk_f32_t *hausdorffs) {
    nk_f32_t factors[2];
    nk_f32_t const unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_shapes_hausdorff_directed_f16_serial_(row_packed, column_packed, factors, limit / unit, hausdorffs);
    for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] *= unit;
}

/** @copydoc nk_shapes_chamfer_flips_f16_serial_ */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f32_serial_(void const *row_packed, void const *column_packed,
                                                          nk_f64_t limit, nk_f64_t *hausdorffs) {
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_shapes_hausdorff_directed_f32_serial_(row_packed, column_packed, factors, limit / unit, hausdorffs);
    for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] *= unit;
}

/** @copydoc nk_shapes_chamfer_flips_f16_serial_ */
NUMKONG_INLINE void nk_shapes_hausdorff_flips_f64_serial_(void const *row_packed, void const *column_packed,
                                                          nk_f64_t limit, nk_f64_t *hausdorffs) {
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_shapes_hausdorff_directed_f64_serial_(row_packed, column_packed, factors, limit / unit, hausdorffs);
    for (int flip = 0; flip != 8; ++flip) hausdorffs[flip] *= unit;
}

/** One fused Chamfer pair in canonical order: the cloud sorting first turns inner, so swapped sides
 *  run one traversal, with its 8 axes of @c reverse_minima in the workspace. */
typedef struct nk_shapes_mutual_f16_t {
    nk_f16_t const *outer_axes, *inner_axes;
    nk_size_t outer_stride, inner_stride, outer_count, inner_count, reverse_stride;

    /** The pair's unit and what each cloud's points multiply by onto it, as
     *  @c nk_shapes_pair_unit_f32_serial_ gives them. */
    nk_f32_t unit, outer_factor, inner_factor;
    nk_f32_t *reverse_minima;
} nk_shapes_mutual_f16_t;

/** Opens @p views on a fused pair, leaving @c outer_count at zero when @p chamfers already holds an
 *  empty pair's answer. */
NUMKONG_INLINE nk_status_t nk_shapes_mutual_begin_f16_serial_(void const *row_packed, void const *column_packed,
                                                              void *workspace, nk_size_t workspace_bytes,
                                                              nk_f32_t *chamfers, nk_shapes_mutual_f16_t *views) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f32_t const *)column_packed)->points;
    views->outer_count = 0;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) chamfers[flip] = rows == columns ? 0 : NUMKONG_F32_INF;
        return nk_success_k;
    }
    int const swapped = nk_shapes_column_first_f16_serial_(row_packed, column_packed);
    void const *inner_packed = swapped ? column_packed : row_packed,
               *outer_packed = swapped ? row_packed : column_packed;
    nk_size_t const inner_count = swapped ? columns : rows;
    nk_size_t const reverse_bytes = nk_size_round_up_to_multiple_(inner_count * sizeof(nk_f32_t),
                                                                  nk_shapes_alignment_k);
    if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;
    if (workspace_bytes < 8 * reverse_bytes) return nk_unexpected_dimensions_k;
    views->outer_axes = nk_shapes_packed_axes_f16_serial_(outer_packed, &views->outer_stride);
    views->inner_axes = nk_shapes_packed_axes_f16_serial_(inner_packed, &views->inner_stride);
    nk_f32_t factors[2];
    views->unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    views->inner_factor = factors[swapped], views->outer_factor = factors[!swapped];
    views->outer_count = swapped ? rows : columns, views->inner_count = inner_count;
    views->reverse_minima = (nk_f32_t *)workspace, views->reverse_stride = reverse_bytes / sizeof(nk_f32_t);
    return nk_success_k;
}

/** One fused Chamfer pair in canonical order: the cloud sorting first turns inner, so swapped sides
 *  run one traversal, with its 8 axes of @c reverse_minima in the workspace. */
typedef struct nk_shapes_mutual_f32_t {
    nk_f32_t const *outer_axes, *inner_axes;
    nk_size_t outer_stride, inner_stride, outer_count, inner_count, reverse_stride;

    /** The pair's unit and what each cloud's points multiply by onto it, as
     *  @c nk_shapes_pair_unit_f64_serial_ gives them. */
    nk_f64_t unit, outer_factor, inner_factor;
    nk_f64_t *reverse_minima;
} nk_shapes_mutual_f32_t;

/** Opens @p views on a fused pair, leaving @c outer_count at zero when @p chamfers already holds an
 *  empty pair's answer. */
NUMKONG_INLINE nk_status_t nk_shapes_mutual_begin_f32_serial_(void const *row_packed, void const *column_packed,
                                                              void *workspace, nk_size_t workspace_bytes,
                                                              nk_f64_t *chamfers, nk_shapes_mutual_f32_t *views) {
    nk_size_t const rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    nk_size_t const columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points;
    views->outer_count = 0;
    if (!rows || !columns) {
        for (int flip = 0; flip != 8; ++flip) chamfers[flip] = rows == columns ? 0 : NUMKONG_F64_INF;
        return nk_success_k;
    }
    int const swapped = nk_shapes_column_first_f32_serial_(row_packed, column_packed);
    void const *inner_packed = swapped ? column_packed : row_packed,
               *outer_packed = swapped ? row_packed : column_packed;
    nk_size_t const inner_count = swapped ? columns : rows;
    nk_size_t const reverse_bytes = nk_size_round_up_to_multiple_(inner_count * sizeof(nk_f64_t),
                                                                  nk_shapes_alignment_k);
    if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;
    if (workspace_bytes < 8 * reverse_bytes) return nk_unexpected_dimensions_k;
    views->outer_axes = nk_shapes_packed_axes_f32_serial_(outer_packed, &views->outer_stride);
    views->inner_axes = nk_shapes_packed_axes_f32_serial_(inner_packed, &views->inner_stride);
    nk_f64_t factors[2];
    views->unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    views->inner_factor = factors[swapped], views->outer_factor = factors[!swapped];
    views->outer_count = swapped ? rows : columns, views->inner_count = inner_count;
    views->reverse_minima = (nk_f64_t *)workspace, views->reverse_stride = reverse_bytes / sizeof(nk_f64_t);
    return nk_success_k;
}

/** Whether every flip's finished rows pass @p limit on the pair's @p unit , leaving those lower
 *  bounds times @p unit in @p chamfers . Only the rows bound a pair, as the reverse minima still
 *  fall while the outer points sweep. */
NUMKONG_INLINE int nk_shapes_mutual_past_limit_f32_serial_(nk_f32_t const *sums, nk_f32_t outer_points, nk_f32_t limit,
                                                           nk_f32_t unit, nk_f32_t *chamfers) {
    nk_f32_t partial = chamfers[0] = sums[0] / outer_points / 2;
    for (int flip = 1; flip != 8; ++flip) {
        chamfers[flip] = sums[flip] / outer_points / 2;
        partial = chamfers[flip] < partial ? chamfers[flip] : partial;
    }
    for (int flip = 0; flip != 8; ++flip) chamfers[flip] *= unit;
    return partial > limit;
}

/** Whether every flip's finished rows pass @p limit on the pair's @p unit , leaving those lower
 *  bounds times @p unit in @p chamfers . Only the rows bound a pair, as the reverse minima still
 *  fall while the outer points sweep. */
NUMKONG_INLINE int nk_shapes_mutual_past_limit_f64_serial_(nk_f64_t const *sums, nk_f64_t outer_points, nk_f64_t limit,
                                                           nk_f64_t unit, nk_f64_t *chamfers) {
    nk_f64_t partial = chamfers[0] = sums[0] / outer_points / 2;
    for (int flip = 1; flip != 8; ++flip) {
        chamfers[flip] = sums[flip] / outer_points / 2;
        partial = chamfers[flip] < partial ? chamfers[flip] : partial;
    }
    for (int flip = 0; flip != 8; ++flip) chamfers[flip] *= unit;
    return partial > limit;
}

/**
 *  @brief Σ‖aᵢ − R × bᵢ‖² at the best rotation R, folded into Ga + Gb − 2λ and clamped at zero.
 *
 *  λ is the largest eigenvalue of Theobald's quaternion key matrix built from M = Σ aᵢ × bᵢᵀ, row
 *  major, found by Newton's method on its characteristic polynomial from (Ga + Gb) / 2, an upper
 *  bound it falls from monotonically. M is divided by that bound first, so the quartic terms stay
 *  in range. The fold cancels to √ε of @c f32, which stays below the rounding of @c f16 inputs.
 *
 *  Thin frames nearly repeat the largest root, where Newton stops √ε short, so two Rayleigh
 *  quotients of adjugate columns of K − λI refine λ, each squaring the error of its direction.
 *  Linear frames repeat it exactly, leaving the adjugate rounding noise, and fold over the rotation
 *  of the Kabsch SVD instead, the rule of the one-to-one kernels.
 */
NUMKONG_INLINE nk_f32_t nk_rmsds_folded_f32_serial_(nk_f32_t const *cross_covariance, nk_f32_t norms_squared) {
    nk_f32_t const upper = norms_squared / 2;
    if (!(upper > 0)) return 0;
    nk_f32_t const inverse = 1 / upper;
    nk_f32_t const xx = cross_covariance[0] * inverse, xy = cross_covariance[1] * inverse;
    nk_f32_t const xz = cross_covariance[2] * inverse, yx = cross_covariance[3] * inverse;
    nk_f32_t const yy = cross_covariance[4] * inverse, yz = cross_covariance[5] * inverse;
    nk_f32_t const zx = cross_covariance[6] * inverse, zy = cross_covariance[7] * inverse;
    nk_f32_t const zz = cross_covariance[8] * inverse;
    nk_f32_t const xx2 = xx * xx, yy2 = yy * yy, zz2 = zz * zz, xy2 = xy * xy, yz2 = yz * yz;
    nk_f32_t const xz2 = xz * xz, yx2 = yx * yx, zy2 = zy * zy, zx2 = zx * zx;
    nk_f32_t const xz_plus_zx = xz + zx, yz_plus_zy = yz + zy, xy_plus_yx = xy + yx;
    nk_f32_t const yz_minus_zy = yz - zy, xz_minus_zx = xz - zx, xy_minus_yx = xy - yx;
    nk_f32_t const xx_plus_yy = xx + yy, xx_minus_yy = xx - yy;
    nk_f32_t const off_diagonal = xy2 + xz2 - yx2 - zx2;
    nk_f32_t const quadratic = -2 * (xx2 + yy2 + zz2 + xy2 + yx2 + xz2 + zx2 + yz2 + zy2);
    nk_f32_t const linear = 8 *
                            (xx * yz * zy + yy * zx * xz + zz * xy * yx - xx * yy * zz - yz * zx * xy - zy * yx * xz);
    nk_f32_t const twice_minor = 2 * (yz * zy - yy * zz);
    nk_f32_t const squares = yy2 + zz2 - xx2 + yz2 + zy2;
    nk_f32_t const constant = off_diagonal * off_diagonal + (squares + twice_minor) * (squares - twice_minor) +
                              (-xz_plus_zx * yz_minus_zy + xy_minus_yx * (xx_minus_yy - zz)) *
                                  (-xz_minus_zx * yz_plus_zy + xy_minus_yx * (xx_minus_yy + zz)) +
                              (-xz_plus_zx * yz_plus_zy - xy_plus_yx * (xx_plus_yy - zz)) *
                                  (-xz_minus_zx * yz_minus_zy - xy_plus_yx * (xx_plus_yy + zz)) +
                              (xy_plus_yx * yz_plus_zy + xz_plus_zx * (xx_minus_yy + zz)) *
                                  (-xy_minus_yx * yz_minus_zy + xz_plus_zx * (xx_plus_yy + zz)) +
                              (xy_plus_yx * yz_minus_zy + xz_minus_zx * (xx_minus_yy - zz)) *
                                  (-xy_minus_yx * yz_plus_zy + xz_minus_zx * (xx_plus_yy - zz));
    nk_f32_t const k00 = xx + yy + zz, k01 = yz_minus_zy, k02 = -xz_minus_zx, k03 = xy_minus_yx;
    nk_f32_t const k11 = xx - yy - zz, k12 = xy_plus_yx, k13 = xz_plus_zx;
    nk_f32_t const k22 = -xx + yy - zz, k23 = yz_plus_zy, k33 = -xx - yy + zz;
    // λ never falls below the largest diagonal entry of K, which stops a rounded step running away
    nk_f32_t const floor_01 = k00 > k11 ? k00 : k11, floor_23 = k22 > k33 ? k22 : k33;
    nk_f32_t const floor = floor_01 > floor_23 ? floor_01 : floor_23;
    // ‖M‖ sets the scale of K's eigenvalues, so the adjugate's rounding noise is that cubed
    nk_f32_t const frobenius = nk_sqrt_f32_serial_(-quadratic / 2),
                   noise = 64 * 0x1p-24f * 8 * frobenius * frobenius * frobenius;
    nk_f32_t eigenvalue = 1, slope = 0;
    for (int iteration = 0; iteration != 50; ++iteration) {
        nk_f32_t const squared = eigenvalue * eigenvalue;
        nk_f32_t const cubic = (squared + quadratic) * eigenvalue;
        nk_f32_t const shifted = cubic + linear;
        nk_f32_t const derivative = 2 * squared * eigenvalue + cubic + shifted;
        // A repeated largest root leaves no slope, and the iterate already sits on it
        if (!(derivative > 0)) break;
        slope = derivative;
        nk_f32_t const step = (shifted * eigenvalue + constant) / derivative;
        eigenvalue -= step;
        if (eigenvalue < floor) {
            eigenvalue = floor;
            break;
        }
        if (!(nk_f32_abs_(step) > 1e-7f)) break;
    }
    // Newton lands within ε of a root as steep as an isotropic or planar frame's, so it stays
    int refined = slope > 4 * frobenius * frobenius * frobenius;
    for (int refinement = refined ? 2 : 0; refinement != 2; ++refinement) {
        nk_f32_t const a00 = k00 - eigenvalue, a11 = k11 - eigenvalue, a22 = k22 - eigenvalue;
        nk_f32_t const a33 = k33 - eigenvalue;
        nk_f32_t const s0 = a00 * a11 - k01 * k01, s1 = a00 * k12 - k01 * k02, s2 = a00 * k13 - k01 * k03;
        nk_f32_t const s3 = k01 * k12 - a11 * k02, s4 = k01 * k13 - a11 * k03, s5 = k02 * k13 - k12 * k03;
        nk_f32_t const c0 = k02 * k13 - k03 * k12, c1 = k02 * k23 - k03 * a22, c2 = k02 * a33 - k03 * k23;
        nk_f32_t const c3 = k12 * k23 - k13 * a22, c4 = k12 * a33 - k13 * k23, c5 = a22 * a33 - k23 * k23;
        nk_f32_t const adjugate[4][4] = {{a11 * c5 - k12 * c4 + k13 * c3, -k01 * c5 + k02 * c4 - k03 * c3,
                                          k13 * s5 - k23 * s4 + a33 * s3, -k12 * s5 + a22 * s4 - k23 * s3},
                                         {-k01 * c5 + k12 * c2 - k13 * c1, a00 * c5 - k02 * c2 + k03 * c1,
                                          -k03 * s5 + k23 * s2 - a33 * s1, k02 * s5 - a22 * s2 + k23 * s1},
                                         {k01 * c4 - a11 * c2 + k13 * c0, -a00 * c4 + k01 * c2 - k03 * c0,
                                          k03 * s4 - k13 * s2 + a33 * s0, -k02 * s4 + k12 * s2 - k23 * s0},
                                         {-k01 * c3 + a11 * c1 - k12 * c0, a00 * c3 - k01 * c1 + k02 * c0,
                                          -k03 * s3 + k13 * s1 - k23 * s0, k02 * s3 - k12 * s1 + a22 * s0}};
        // The eigenvalue nearest λ dominates the adjugate, with either sign once λ lands below it
        int column = 0;
        for (int candidate = 1; candidate != 4; ++candidate)
            if (nk_f32_abs_(adjugate[candidate][candidate]) > nk_f32_abs_(adjugate[column][column])) column = candidate;
        if (!(nk_f32_abs_(adjugate[column][column]) > noise)) break;
        nk_f32_t const *eigenvector = adjugate[column];
        nk_f32_t const image[4] = {
            k00 * eigenvector[0] + k01 * eigenvector[1] + k02 * eigenvector[2] + k03 * eigenvector[3],
            k01 * eigenvector[0] + k11 * eigenvector[1] + k12 * eigenvector[2] + k13 * eigenvector[3],
            k02 * eigenvector[0] + k12 * eigenvector[1] + k22 * eigenvector[2] + k23 * eigenvector[3],
            k03 * eigenvector[0] + k13 * eigenvector[1] + k23 * eigenvector[2] + k33 * eigenvector[3]};
        nk_f32_t const length = eigenvector[0] * eigenvector[0] + eigenvector[1] * eigenvector[1] +
                                eigenvector[2] * eigenvector[2] + eigenvector[3] * eigenvector[3];
        nk_f32_t const quotient = (eigenvector[0] * image[0] + eigenvector[1] * image[1] + eigenvector[2] * image[2] +
                                   eigenvector[3] * image[3]) /
                                  length;
        // λ lies between the diagonal bound and the iterate, so a quotient outside is noise
        if (!(quotient >= floor && quotient <= eigenvalue)) break;
        eigenvalue = quotient, refined = 1;
    }
    nk_f32_t residual = 2 * upper * (1 - eigenvalue);
    // Exactly linear frames repeat the root, so they fold over the Kabsch SVD rotation instead
    if (!refined) {
        nk_f32_t const transposed[9] = {cross_covariance[0], cross_covariance[3], cross_covariance[6],
                                        cross_covariance[1], cross_covariance[4], cross_covariance[7],
                                        cross_covariance[2], cross_covariance[5], cross_covariance[8]};
        nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9], rotation[9], trace = 0;
        nk_svd3x3_f32_serial_(transposed, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f32_serial_(svd_left, svd_right, rotation);
        if (nk_det3x3_f32_serial_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f32_serial_(svd_left, svd_right, rotation);
        }
        for (int cell = 0; cell != 9; ++cell) trace += rotation[cell] * cross_covariance[cell];
        residual = norms_squared - 2 * trace;
    }
    return residual < 0 ? 0 : residual;
}

/** The proper rotation R minimizing Σ‖aᵢ − R × bᵢ‖², from the SVD of H = Σ bᵢ × aᵢᵀ, row major. */
NUMKONG_INLINE void nk_rmsds_rotation_f64_serial_(nk_f64_t const *cross_covariance, nk_f64_t *rotation) {
    nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f64_serial_(cross_covariance, svd_left, svd_diagonal, svd_right);
    nk_rotation_from_svd_f64_serial_(svd_left, svd_right, rotation);
    if (nk_det3x3_f64_serial_(rotation) < 0) {
        svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
        nk_rotation_from_svd_f64_serial_(svd_left, svd_right, rotation);
    }
}

/** Frames whose norms the RMSD kernels hold at once, one pass per frame and tile of pairs. */
enum { nk_rmsds_tile_frames_k = 64 };

/** Σ‖xᵢ′‖² of a pack of @c f16 points, summed in @c f32 over the stored points. */
NUMKONG_INLINE nk_f32_t nk_rmsds_norm_f16_serial_(void const *packed) {
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t axis_stride;
    nk_f16_t const *axes = nk_shapes_packed_axes_f16_serial_(packed, &axis_stride);
    nk_f32_t norm = 0, value, square;
    for (int axis = 0; axis != 3; ++axis)
        for (nk_size_t index = 0; index != count; ++index)
            nk_f16_to_f32_serial_(axes + axis * axis_stride + index, &value), square = value * value, norm += square;
    return norm;
}

/** Superposed RMSD of one pair of @c f16 packs with Ga and Gb in @p row_norm and @p column_norm ,
 *  M in @c f32. Frames whose scales hold units past 1 fold on the larger unit. */
NUMKONG_INLINE nk_f32_t nk_rmsds_pair_f16_serial_(void const *row_packed, void const *column_packed, nk_f32_t row_norm,
                                                  nk_f32_t column_norm) {
    nk_f32_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f32_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    if (!count) return 0;
    nk_f32_t factors[2];
    nk_f32_t const unit = nk_shapes_pair_unit_f32_serial_(row_packed, column_packed, factors);
    nk_f32_t const norms_squared = row_norm * factors[0] * factors[0] + column_norm * factors[1] * factors[1];
    nk_size_t axis_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_serial_(row_packed, &axis_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_serial_(column_packed, &axis_stride);
    nk_f32_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, a[3], b[3], product;
    for (nk_size_t index = 0; index != count; ++index) {
        for (int axis = 0; axis != 3; ++axis)
            nk_f16_to_f32_serial_(a_axes + axis * axis_stride + index, &a[axis]),
                nk_f16_to_f32_serial_(b_axes + axis * axis_stride + index, &b[axis]), a[axis] *= factors[0],
                b[axis] *= factors[1];
        for (int row = 0; row != 3; ++row)
            for (int column = 0; column != 3; ++column)
                product = a[row] * b[column], cross_covariance[row * 3 + column] += product;
    }
    nk_f32_t const residual = nk_rmsds_folded_f32_serial_(cross_covariance, norms_squared);
    return unit * nk_sqrt_f32_serial_(residual / (nk_f32_t)count);
}

/** Superposed RMSD of one pair of @c f32 packs: H in @c f64, its Kabsch rotation, then a second
 *  pass summing the residuals directly in plain @c f64, as the fold would cancel to √ε of @c f64
 *  once the frames align. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f32_serial_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t axis_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_serial_(row_packed, &axis_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_serial_(column_packed, &axis_stride);
    nk_f64_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, product;
    for (nk_size_t index = 0; index != count; ++index)
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                product = (nk_f64_t)b_axes[column * axis_stride + index] * factors[1] *
                          ((nk_f64_t)a_axes[row * axis_stride + index] * factors[0]),
                cross_covariance[column * 3 + row] += product;
    nk_f64_t rotation[9];
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    nk_f64_t sum = 0;
    for (nk_size_t index = 0; index != count; ++index)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t residual = a_axes[axis * axis_stride + index] * factors[0];
            for (int column = 0; column != 3; ++column)
                product = rotation[axis * 3 + column] * ((nk_f64_t)b_axes[column * axis_stride + index] * factors[1]),
                residual -= product;
            product = residual * residual, sum += product;
        }
    return unit * nk_sqrt_f64_serial_(sum / (nk_f64_t)count);
}

/** Superposed RMSD of one pair of @c f64 packs, like the @c f32 pair with H and the residuals
 *  compensated. */
NUMKONG_INLINE nk_f64_t nk_rmsds_pair_f64_serial_(void const *row_packed, void const *column_packed) {
    nk_f64_t propagated;
    // A non-finite coordinate propagates as NaN
    if (!nk_shapes_packs_finite_f64_serial_(row_packed, column_packed, &propagated, NUMKONG_NULL)) return propagated;
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (!count) return 0;
    nk_f64_t factors[2];
    nk_f64_t const unit = nk_shapes_pair_unit_f64_serial_(row_packed, column_packed, factors);
    nk_size_t axis_stride;
    nk_f64_t const *a_axes = nk_shapes_packed_axes_f64_serial_(row_packed, &axis_stride);
    nk_f64_t const *b_axes = nk_shapes_packed_axes_f64_serial_(column_packed, &axis_stride);
    nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, compensations[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (nk_size_t index = 0; index != count; ++index)
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                nk_dot2_f64_serial_(&sums[column * 3 + row], &compensations[column * 3 + row],
                                    b_axes[column * axis_stride + index] * factors[1],
                                    a_axes[row * axis_stride + index] * factors[0]);
    nk_f64_t cross_covariance[9], rotation[9], product;
    for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell] + compensations[cell];
    nk_rmsds_rotation_f64_serial_(cross_covariance, rotation);
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t index = 0; index != count; ++index)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t residual = a_axes[axis * axis_stride + index] * factors[0];
            for (int column = 0; column != 3; ++column)
                product = rotation[axis * 3 + column] * (b_axes[column * axis_stride + index] * factors[1]),
                residual -= product;
            nk_dot2_f64_serial_(&sum, &compensation, residual, residual);
        }
    return unit * nk_sqrt_f64_serial_(nk_f64_compensated_sum_(sum, compensation) / (nk_f64_t)count);
}

/** The bytes a pack and each transport's workspace take for one input type, the sizing rule every
 *  capability's size export shares, and the refusal of a Chamfer workspace off its boundary or
 *  short of those bytes between both sides' largest clouds, or of a pack above its side's. */
#define nk_define_shapes_sizes_(input_type, math_type, state_type, count_type)                                         \
    NUMKONG_INLINE nk_size_t nk_shapes_packed_bytes_##input_type##_serial_(nk_size_t points) {                         \
        return nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_##math_type##_t), nk_shapes_alignment_k) + \
               3 * nk_size_round_up_to_multiple_(points * sizeof(nk_##input_type##_t), nk_shapes_alignment_k);         \
    }                                                                                                                  \
    NUMKONG_INLINE nk_size_t nk_chamfers_workspace_bytes_##input_type##_serial_(nk_size_t row_points,                  \
                                                                                nk_size_t column_points) {             \
        nk_size_t const shorter = row_points < column_points ? row_points : column_points;                             \
        return 11 * nk_size_round_up_to_multiple_(shorter * sizeof(nk_##math_type##_t), nk_shapes_alignment_k);        \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_chamfers_workspace_validate_##input_type##_(                                         \
        nk_shapes_packs_t a_packed, nk_size_t rows, nk_shapes_packs_t b_packed, nk_size_t columns,                     \
        nk_size_t row_points, nk_size_t column_points, void const *workspace, nk_size_t workspace_bytes) {             \
        if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;          \
        return workspace_bytes < nk_chamfers_workspace_bytes_##input_type##_serial_(row_points, column_points)         \
                   ? nk_unexpected_dimensions_k                                                                        \
                   : nk_success_k;                                                                                     \
    }                                                                                                                  \
    NUMKONG_INLINE nk_size_t nk_wassersteinprocrustes_workspace_bytes_##input_type##_serial_(                          \
        nk_size_t row_points, nk_size_t column_points) {                                                               \
        nk_shapes_workspace_##state_type##_serial_t views;                                                             \
        return nk_shapes_workspace_##state_type##_serial_(row_points, column_points, NUMKONG_NULL, &views);            \
    }                                                                                                                  \
    NUMKONG_INLINE nk_size_t nk_gromovwassersteins_workspace_bytes_##input_type##_serial_(nk_size_t row_points,        \
                                                                                          nk_size_t column_points) {   \
        nk_shapes_workspace_##state_type##_serial_t views;                                                             \
        return nk_shapes_workspace_##state_type##_serial_(row_points, column_points, NUMKONG_NULL, &views) +           \
               views.gromov_bytes;                                                                                     \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_shapes_cloud_bytes_##input_type##_serial_(nk_size_t points, nk_size_t *bytes) {      \
        if (sizeof(nk_##input_type##_t) == 2 && !nk_shapes_pack_fits_f16_(points)) return nk_unexpected_dimensions_k;  \
        *bytes = nk_shapes_packed_bytes_##input_type##_serial_(points);                                                \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_shapes_pack_sizes_##input_type##_serial_(                                            \
        nk_u32_t const *offsets, nk_size_t clouds, nk_size_t *host_bytes, nk_size_t *device_bytes) {                   \
        *host_bytes = 0, *device_bytes = 0;                                                                            \
        if (offsets[0] || clouds > (NUMKONG_SIZE_MAX >> 8)) return nk_unexpected_dimensions_k;                         \
        nk_size_t const head_bytes = nk_shapes_head_bytes_serial_(clouds) +                                            \
                                     nk_shapes_poses_bytes_serial_(clouds,                                             \
                                                                   sizeof(nk_shapes_packed_header_##math_type##_t));   \
        nk_size_t device = head_bytes, bytes = 0;                                                                      \
        for (nk_size_t cloud = 0; cloud != clouds; ++cloud) {                                                          \
            if (offsets[cloud + 1] < offsets[cloud] ||                                                                 \
                nk_shapes_cloud_bytes_##input_type##_serial_(offsets[cloud + 1] - offsets[cloud], &bytes) !=           \
                    nk_success_k)                                                                                      \
                return nk_unexpected_dimensions_k;                                                                     \
            bytes = nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k);                                      \
            if (bytes > NUMKONG_SIZE_MAX - device) return nk_unexpected_dimensions_k;                                  \
            device += bytes;                                                                                           \
        }                                                                                                              \
        *host_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_host_t), nk_shapes_alignment_k) +          \
                      head_bytes;                                                                                      \
        *device_bytes = device;                                                                                        \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_shapes_pack_head_##input_type##_serial_(nk_u32_t const *offsets, nk_size_t clouds,   \
                                                                          void *packed_host, nk_size_t *clouds_begin,  \
                                                                          nk_size_t *clouds_end) {                     \
        nk_size_t host_bytes, device_bytes;                                                                            \
        nk_status_t const status = nk_shapes_pack_sizes_##input_type##_serial_(offsets, clouds, &host_bytes,           \
                                                                               &device_bytes);                         \
        if (status != nk_success_k) return status;                                                                     \
        if (*clouds_end > clouds) *clouds_end = clouds;                                                                \
        if (*clouds_begin > *clouds_end) *clouds_begin = *clouds_end;                                                  \
        nk_byte_t *head = nk_shapes_host_head_serial_(packed_host);                                                    \
        nk_u64_t *table = (nk_u64_t *)head;                                                                            \
        nk_u32_t *firsts = nk_shapes_head_offsets_serial_(head, clouds);                                               \
        nk_size_t offset = nk_shapes_head_bytes_serial_(clouds) +                                                      \
                           nk_shapes_poses_bytes_serial_(clouds, sizeof(nk_shapes_packed_header_##math_type##_t)),     \
                  largest = 0;                                                                                         \
        for (nk_size_t cloud = 0; cloud != *clouds_end; ++cloud) {                                                     \
            nk_size_t const points = offsets[cloud + 1] - offsets[cloud];                                              \
            if (cloud >= *clouds_begin) table[cloud] = offset, firsts[cloud + 1] = offsets[cloud + 1];                 \
            offset += nk_size_round_up_to_multiple_(nk_shapes_packed_bytes_##input_type##_serial_(points),             \
                                                    nk_default_alignment_k);                                           \
        }                                                                                                              \
        if (*clouds_begin || (clouds && !*clouds_end)) return nk_success_k;                                            \
        for (nk_size_t cloud = 0; cloud != clouds; ++cloud)                                                            \
            if (offsets[cloud + 1] - offsets[cloud] > largest) largest = offsets[cloud + 1] - offsets[cloud];          \
        nk_shapes_packed_host_t *host = (nk_shapes_packed_host_t *)packed_host;                                        \
        host->clouds = clouds, host->largest_points = largest, firsts[0] = 0;                                          \
        for (nk_byte_t *byte = (nk_byte_t *)(host + 1); byte != head; ++byte) *byte = 0;                               \
        for (nk_byte_t *byte = (nk_byte_t *)(firsts + clouds + 1);                                                     \
             byte != head + nk_shapes_head_bytes_serial_(clouds); ++byte)                                              \
            *byte = 0;                                                                                                 \
        nk_byte_t *poses = nk_shapes_head_poses_serial_(head, clouds);                                                 \
        for (nk_size_t byte = clouds * sizeof(nk_shapes_packed_header_##math_type##_t);                                \
             byte != nk_shapes_poses_bytes_serial_(clouds, sizeof(nk_shapes_packed_header_##math_type##_t)); ++byte)   \
            poses[byte] = 0;                                                                                           \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_INLINE nk_status_t nk_shapes_pack_open_##input_type##_serial_(                                             \
        nk_u32_t const *offsets, nk_size_t clouds, void *packed_host, void *packed_device, nk_size_t *clouds_begin,    \
        nk_size_t *clouds_end, nk_stream_t stream) {                                                                   \
        if (stream) return nk_device_memory_mismatch_k;                                                                \
        nk_status_t const status = nk_shapes_pack_head_##input_type##_serial_(offsets, clouds, packed_host,            \
                                                                              clouds_begin, clouds_end);               \
        if (status != nk_success_k) return status;                                                                     \
        nk_shapes_copy_head_serial_(packed_host, packed_device, clouds, *clouds_begin, *clouds_end);                   \
        for (nk_size_t cloud = *clouds_begin; cloud != *clouds_end; ++cloud) {                                         \
            nk_byte_t *pack = (nk_byte_t *)nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud);             \
            nk_size_t const bytes = nk_shapes_packed_bytes_##input_type##_serial_(offsets[cloud + 1] -                 \
                                                                                  offsets[cloud]);                     \
            for (nk_size_t byte = bytes; byte != nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k); ++byte) \
                pack[byte] = 0;                                                                                        \
        }                                                                                                              \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    /* Copies the headers of a range of clouds into the poses of both blocks, zeroing their tail */                    \
    NUMKONG_INLINE void nk_shapes_keep_poses_##input_type##_serial_(                                                   \
        void *packed_host, void *packed_device, nk_size_t clouds, nk_size_t clouds_begin, nk_size_t clouds_end) {      \
        nk_shapes_packed_header_##math_type##_t *host_poses = (nk_shapes_packed_header_##math_type##_t *)              \
            nk_shapes_head_poses_serial_(nk_shapes_host_head_serial_(packed_host), clouds);                            \
        nk_shapes_packed_header_##math_type##_t *device_poses =                                                        \
            (nk_shapes_packed_header_##math_type##_t *)nk_shapes_head_poses_serial_(packed_device, clouds);            \
        for (nk_size_t cloud = clouds_begin; cloud != clouds_end; ++cloud)                                             \
            host_poses[cloud] = device_poses[cloud] = *(                                                               \
                nk_shapes_packed_header_##math_type##_t const *)nk_shapes_pack_slot_serial_(packed_host,               \
                                                                                            packed_device, cloud);     \
        if (clouds_end != clouds || clouds_begin == clouds_end) return;                                                \
        for (nk_byte_t *byte = (nk_byte_t *)(device_poses + clouds);                                                   \
             byte != (nk_byte_t *)device_poses +                                                                       \
                         nk_shapes_poses_bytes_serial_(clouds, sizeof(nk_shapes_packed_header_##math_type##_t));       \
             ++byte)                                                                                                   \
            *byte = 0;                                                                                                 \
    }

/** Whether a pack of @p points @c f16 points counts them in its 32 bits and sizes its bytes in a
 *  @c nk_size_t , the header and three aligned axes included. */
NUMKONG_INLINE int nk_shapes_pack_fits_f16_(nk_size_t points) {
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f32_t),
                                                                 nk_shapes_alignment_k);
    nk_size_t const axis_bytes = (NUMKONG_SIZE_MAX - header_bytes) / 3 / nk_shapes_alignment_k * nk_shapes_alignment_k;
    return (nk_u64_t)points <= NUMKONG_U32_MAX && points <= axis_bytes / sizeof(nk_f16_t);
}

/** Copies the head entries of clouds @p clouds_begin up to @p clouds_end from the host block into
 *  the device block, and the head's first word and padding with the first cloud, on the CPU. */
NUMKONG_INLINE void nk_shapes_copy_head_serial_(void const *packed_host, void *packed_device, nk_size_t clouds,
                                                nk_size_t clouds_begin, nk_size_t clouds_end) {
    nk_byte_t const *head = nk_shapes_host_head_serial_(packed_host);
    nk_u64_t const *table = (nk_u64_t const *)head;
    nk_u32_t const *firsts = nk_shapes_head_offsets_serial_(head, clouds);
    nk_u64_t *device_table = (nk_u64_t *)packed_device;
    nk_u32_t *device_firsts = nk_shapes_head_offsets_serial_(packed_device, clouds);
    for (nk_size_t cloud = clouds_begin; cloud != clouds_end; ++cloud)
        device_table[cloud] = table[cloud], device_firsts[cloud + 1] = firsts[cloud + 1];
    if (clouds_begin || (clouds && !clouds_end)) return;
    device_firsts[0] = firsts[0];
    nk_byte_t *device_head = (nk_byte_t *)packed_device;
    for (nk_size_t byte = clouds * sizeof(nk_u64_t) + (clouds + 1) * sizeof(nk_u32_t);
         byte != nk_shapes_head_bytes_serial_(clouds); ++byte)
        device_head[byte] = head[byte];
}

/** The slot of cloud @p cloud in @p packed_device , where the head of @p packed_host says. */
NUMKONG_INLINE void *nk_shapes_pack_slot_serial_(void const *packed_host, void *packed_device, nk_size_t cloud) {
    nk_u64_t const *table = (nk_u64_t const *)nk_shapes_host_head_serial_(packed_host);
    return (nk_byte_t *)packed_device + table[cloud];
}

nk_define_shapes_sizes_(f64, f64, f64, u64)
nk_define_shapes_sizes_(f32, f64, f64, u64)
nk_define_shapes_sizes_(f16, f32, f16, u32)

#if NUMKONG_TARGET_SERIAL
NUMKONG_API nk_status_t nk_chamfers_packed_f64_serial(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f64_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f64_t const pair_limit = *limit;
    nk_f64_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_chamfer_flips_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), pair_limit, chamfers);
            nk_shapes_best_flip_f64_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f64_serial(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_f64_t const pair_limit = *limit;
    nk_f64_t hausdorffs[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                  nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f64_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_serial(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f32_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f64_t const pair_limit = *limit;
    nk_f64_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_chamfer_flips_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), pair_limit, chamfers);
            nk_shapes_best_flip_f64_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_serial(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_f64_t const pair_limit = *limit;
    nk_f64_t hausdorffs[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                  nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f64_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_serial(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_status_t const accepted = nk_chamfers_workspace_validate_f16_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes);
    if (accepted != nk_success_k) return accepted;
    nk_f32_t const pair_limit = *limit;
    nk_f32_t chamfers[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_chamfer_flips_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), pair_limit, chamfers);
            nk_shapes_best_flip_f32_serial_(chamfers, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_serial(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f32_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_f32_t const pair_limit = *limit;
    nk_f32_t hausdorffs[8];
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_hausdorff_flips_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                  nk_shapes_pack_serial_(b_packed, column), pair_limit, hausdorffs);
            nk_shapes_best_flip_f32_serial_(hausdorffs, nk_shapes_pack_serial_(a_packed, row),
                                            nk_shapes_pack_serial_(b_packed, column), results_row + column, rotation);
        }
    }
    return nk_success_k;
}

/*  Keep the serial instantiations below actually scalar, regardless of build type: they are the
 *  dispatch floor that runs on every CPU of the architecture. See dots/serial.h. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

#if NUMKONG_DTYPE_F64
nk_define_shapes_(f64, f64)
#endif
#if NUMKONG_DTYPE_F32
nk_define_shapes_(f32, f64)
#endif
#if NUMKONG_DTYPE_F16
nk_define_shapes_(f16, f32)
#endif

#if NUMKONG_DTYPE_F64
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_serial(nk_u32_t const *offsets, nk_size_t clouds,
                                                       nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f64_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f64_serial(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                  void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                  nk_size_t clouds_end, nk_stream_t stream) {
    nk_status_t status = nk_shapes_pack_open_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f64_serial_(points + (nk_size_t)offsets[cloud] * 3,
                                                  offsets[cloud + 1] - offsets[cloud],
                                                  nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_serial(nk_f64_t const *points, nk_u32_t const *offsets,
                                                             nk_size_t clouds, void *packed_host, void *packed_device,
                                                             nk_size_t clouds_begin, nk_size_t clouds_end,
                                                             nk_stream_t stream) {
    nk_status_t status = nk_shapes_pack_open_f64_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f64_serial_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f64_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

#endif
#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_serial(nk_u32_t const *offsets, nk_size_t clouds,
                                                       nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f32_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f32_serial(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                  void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                  nk_size_t clouds_end, nk_stream_t stream) {
    nk_status_t status = nk_shapes_pack_open_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f32_serial_(points + (nk_size_t)offsets[cloud] * 3,
                                                  offsets[cloud + 1] - offsets[cloud],
                                                  nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_serial(nk_f32_t const *points, nk_u32_t const *offsets,
                                                             nk_size_t clouds, void *packed_host, void *packed_device,
                                                             nk_size_t clouds_begin, nk_size_t clouds_end,
                                                             nk_stream_t stream) {
    nk_status_t status = nk_shapes_pack_open_f32_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f32_serial_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f32_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

#endif
#if NUMKONG_DTYPE_F16
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_serial(nk_u32_t const *offsets, nk_size_t clouds,
                                                       nk_workspace_t *workspace) {
    nk_size_t host_bytes = 0, device_bytes = 0;
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    nk_status_t const status = nk_shapes_pack_sizes_f16_serial_(offsets, clouds, &host_bytes, &device_bytes);
    if (status != nk_success_k) return status;
    workspace->host.fastest_bytes = workspace->host.smallest_bytes = host_bytes;
    workspace->device.fastest_bytes = workspace->device.smallest_bytes = device_bytes;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f16_serial(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                  void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                  nk_size_t clouds_end, nk_stream_t stream) {
    nk_status_t status = nk_shapes_pack_open_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_cloud_f16_serial_(points + (nk_size_t)offsets[cloud] * 3,
                                                  offsets[cloud + 1] - offsets[cloud],
                                                  nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_serial(nk_f16_t const *points, nk_u32_t const *offsets,
                                                             nk_size_t clouds, void *packed_host, void *packed_device,
                                                             nk_size_t clouds_begin, nk_size_t clouds_end,
                                                             nk_stream_t stream) {
    nk_status_t status = nk_shapes_pack_open_f16_serial_(offsets, clouds, packed_host, packed_device, &clouds_begin,
                                                         &clouds_end, stream);
    for (nk_size_t cloud = clouds_begin; status == nk_success_k && cloud != clouds_end; ++cloud)
        status = nk_shapes_pack_normalized_cloud_f16_serial_(
            points + (nk_size_t)offsets[cloud] * 3, offsets[cloud + 1] - offsets[cloud],
            nk_shapes_pack_slot_serial_(packed_host, packed_device, cloud));
    if (status == nk_success_k)
        nk_shapes_keep_poses_f16_serial_(packed_host, packed_device, clouds, clouds_begin, clouds_end);
    return status;
}

#endif

NUMKONG_API nk_status_t nk_shapes_unpack_f16_to_f32_serial(void const *packed_host, void const *packed_device,
                                                           nk_size_t index, nk_f32_t *points, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_F32 && NUMKONG_DTYPE_F16)) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (index >= ((nk_shapes_packed_host_t const *)packed_host)->clouds) return nk_unexpected_dimensions_k;
    nk_shapes_unpack_f16_to_f32_serial_(nk_shapes_pack_serial_(nk_shapes_packs_serial_(packed_device), index), points);
    return nk_success_k;
}

NUMKONG_API void nk_shapes_packed_shape(void const *packed_host, nk_size_t *clouds, nk_size_t *largest_points,
                                        nk_size_t *points) {
    nk_shapes_packed_host_t const *host = (nk_shapes_packed_host_t const *)packed_host;
    if (clouds) *clouds = (nk_size_t)host->clouds;
    if (largest_points) *largest_points = (nk_size_t)host->largest_points;
    if (points) {
        nk_u32_t const *offsets = nk_shapes_head_offsets_serial_(nk_shapes_host_head_serial_(packed_host),
                                                                 (nk_size_t)host->clouds);
        *points = offsets[host->clouds];
    }
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f64_serial(void const *a_host, void const *a_device,
                                                                   void const *b_host, void const *b_device,
                                                                   nk_f64_t *results, nk_size_t results_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_f32_t *rotations, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f64_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f64_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 0, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            if (nk_shapes_pair_open_f64_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f64_serial_(nk_shapes_wasserstein_procrustes_f64_serial_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f64_serial(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f64_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f64_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 1, &views);
    if (status != nk_success_k) return status;
    nk_f64_t *cached_distances = views.matrices + 3 * views.matrix_stride;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        nk_size_t const cached_points =
            (nk_size_t)((nk_shapes_packed_header_f64_t const *)nk_shapes_pack_serial_(a_packed, row))->points;
        nk_f64_t *pair_distances = cached_distances + cached_points * cached_points;
        nk_f64_t cached_factor = 1;
        nk_shapes_widen_f64_serial_(nk_shapes_pack_serial_(a_packed, row), views.row_points, views.points_stride,
                                    cached_factor);
        nk_shapes_distances_f64_serial_(views.row_points, cached_points, views.points_stride, cached_distances);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            int const opened = nk_shapes_pair_open_f64_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                               nk_shapes_pack_serial_(b_packed, column), &views);
            // The cached matrix is this row's cloud at its factor, on whichever side it is solved
            if (opened && pair.factors[pair.swapped] != cached_factor)
                nk_shapes_distances_f64_serial_(pair.swapped ? views.column_points : views.row_points, cached_points,
                                                views.points_stride, cached_distances),
                    cached_factor = pair.factors[pair.swapped];
            if (opened) {
                nk_shapes_distances_f64_serial_(pair.swapped ? views.row_points : views.column_points,
                                                pair.swapped ? pair.rows : pair.columns, views.points_stride,
                                                pair_distances);
                nk_f64_t const loss = nk_shapes_gromov_wasserstein_f64_serial_(
                    &views, pair.rows, pair.columns, pair.tolerance, pair.swapped ? pair_distances : cached_distances,
                    pair.swapped ? cached_distances : pair_distances, pair.inner);
                results_row[column] = pair.unit * (nk_f64_t)(nk_sqrt_f64_serial_(loss) / 2);
            }
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_serial(void const *a_host, void const *a_device,
                                                                   void const *b_host, void const *b_device,
                                                                   nk_f64_t *results, nk_size_t results_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_f32_t *rotations, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f64_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f64_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 0, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            if (nk_shapes_pair_open_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f64_serial_(nk_shapes_wasserstein_procrustes_f32_serial_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_serial(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f64_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f64_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 1, &views);
    if (status != nk_success_k) return status;
    nk_f64_t *cached_distances = views.matrices + 3 * views.matrix_stride;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        nk_size_t const cached_points =
            (nk_size_t)((nk_shapes_packed_header_f64_t const *)nk_shapes_pack_serial_(a_packed, row))->points;
        nk_f64_t *pair_distances = cached_distances + cached_points * cached_points;
        nk_f64_t cached_factor = 1;
        nk_shapes_widen_f32_serial_(nk_shapes_pack_serial_(a_packed, row), views.row_points, views.points_stride,
                                    cached_factor);
        nk_shapes_distances_f64_serial_(views.row_points, cached_points, views.points_stride, cached_distances);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f64_serial_t pair;
            int const opened = nk_shapes_pair_open_f32_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                               nk_shapes_pack_serial_(b_packed, column), &views);
            // The cached matrix is this row's cloud at its factor, on whichever side it is solved
            if (opened && pair.factors[pair.swapped] != cached_factor)
                nk_shapes_distances_f64_serial_(pair.swapped ? views.column_points : views.row_points, cached_points,
                                                views.points_stride, cached_distances),
                    cached_factor = pair.factors[pair.swapped];
            if (opened) {
                nk_shapes_distances_f64_serial_(pair.swapped ? views.row_points : views.column_points,
                                                pair.swapped ? pair.rows : pair.columns, views.points_stride,
                                                pair_distances);
                nk_f64_t const loss = nk_shapes_gromov_wasserstein_f32_serial_(
                    &views, pair.rows, pair.columns, pair.tolerance, pair.swapped ? pair_distances : cached_distances,
                    pair.swapped ? cached_distances : pair_distances, pair.inner);
                results_row[column] = pair.unit * (nk_f64_t)(nk_sqrt_f64_serial_(loss) / 2);
            }
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F64_INF;
            if (rotation) nk_shapes_pair_rotation_f64_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_serial(void const *a_host, void const *a_device,
                                                                   void const *b_host, void const *b_device,
                                                                   nk_f32_t *results, nk_size_t results_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_f32_t *rotations, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f16_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f16_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 0, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f16_serial_t pair;
            if (nk_shapes_pair_open_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views))
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(nk_shapes_wasserstein_procrustes_f16_serial_(
                                                      &views, pair.rows, pair.columns, pair.tolerance, pair.inner));
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_serial(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f32_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_shapes_workspace_f16_serial_t views;
    nk_status_t const status = nk_shapes_transport_views_f16_serial_(
        a_packed, rows, b_packed, columns, row_points, column_points, workspace, workspace_bytes, 1, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            if (!nk_shapes_packs_finite_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                    nk_shapes_pack_serial_(b_packed, column), results_row + column,
                                                    rotation))
                continue;
            nk_shapes_pair_f16_serial_t pair;
            if (nk_shapes_pair_open_f16_serial_(&pair, nk_shapes_pack_serial_(a_packed, row),
                                                nk_shapes_pack_serial_(b_packed, column), &views)) {
                nk_f32_t const loss = nk_shapes_gromov_wasserstein_f16_serial_(
                    &views, pair.rows, pair.columns, pair.tolerance,
                    ((nk_shapes_packed_header_f32_t const *)pair.row_packed)->max_radius * pair.factors[0],
                    ((nk_shapes_packed_header_f32_t const *)pair.column_packed)->max_radius * pair.factors[1],
                    pair.inner);
                results_row[column] = pair.unit * nk_sqrt_f32_serial_(loss < 0 ? 0 : loss) / 2;
            }
            else results_row[column] = pair.rows == pair.columns ? 0 : NUMKONG_F32_INF;
            if (rotation) nk_shapes_pair_rotation_f16_serial_(&pair, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f64_serial(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!nk_rmsds_points_fit_u64_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_serial(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!nk_rmsds_points_fit_u64_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column)
            results_row[column] = nk_rmsds_pair_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column));
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_serial(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    if (!nk_rmsds_points_fit_u32_(a_packed, rows, b_packed, columns, row_points, column_points))
        return nk_unexpected_dimensions_k;
    nk_f32_t row_norms[nk_rmsds_tile_frames_k], column_norms[nk_rmsds_tile_frames_k];
    for (nk_size_t row_begin = rows_begin; row_begin < rows_end; row_begin += nk_rmsds_tile_frames_k) {
        nk_size_t const row_end = row_begin + nk_rmsds_tile_frames_k < rows_end ? row_begin + nk_rmsds_tile_frames_k
                                                                                : rows_end;
        for (nk_size_t row = row_begin; row != row_end; ++row)
            row_norms[row - row_begin] = nk_rmsds_norm_f16_serial_(nk_shapes_pack_serial_(a_packed, row));
        for (nk_size_t column_begin = 0; column_begin < columns; column_begin += nk_rmsds_tile_frames_k) {
            nk_size_t const column_end = column_begin + nk_rmsds_tile_frames_k < columns
                                             ? column_begin + nk_rmsds_tile_frames_k
                                             : columns;
            for (nk_size_t column = column_begin; column != column_end; ++column)
                column_norms[column - column_begin] = nk_rmsds_norm_f16_serial_(
                    nk_shapes_pack_serial_(b_packed, column));
            nk_size_t const tile_columns = column_end - column_begin;
            for (nk_size_t cell = 0; cell != (row_end - row_begin) * tile_columns; ++cell) {
                nk_size_t const row = row_begin + cell / tile_columns, column = column_begin + cell % tile_columns;
                nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
                results_row[column] = nk_rmsds_pair_f16_serial_(
                    nk_shapes_pack_serial_(a_packed, row), nk_shapes_pack_serial_(b_packed, column),
                    row_norms[row - row_begin], column_norms[column - column_begin]);
            }
        }
    }
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_SERIAL

#undef nk_define_shapes_pack_
#undef nk_define_shapes_headers_
#undef nk_define_shapes_nearest_
#undef nk_define_shapes_workspace_
#undef nk_define_shapes_transport_
#undef nk_define_shapes_

/** The rounds Warping-Procrustes searches a pair over: 3 from each of the 4 proper axis flips. */
enum { nk_warpingprocrustes_rounds_k = 12 };

/** The axis signs of each proper flip a search starts from, one bit per axis. */
static int const nk_warpingprocrustes_flips_k[4] = {0, 3, 5, 6};

/** The @c f64 scratch of Warping-Procrustes between clouds of up to @c points points on either
 *  side: both chains and the moved column chain, axis after axis, the path, and the grid. */
typedef struct nk_warpingprocrustes_views_f64_serial_t {
    nk_f64_t *row_points, *column_points, *moved_points;
    nk_u32_t *path_rows, *path_columns;
    void *grid;
    nk_size_t points_stride;
} nk_warpingprocrustes_views_f64_serial_t;

/** Carves the views out of @p workspace when given one, and returns their bytes either way. */
NUMKONG_INLINE nk_size_t nk_warpingprocrustes_views_f64_serial_(nk_size_t points, void *workspace,
                                                                nk_warpingprocrustes_views_f64_serial_t *views) {
    nk_size_t const points_bytes = nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f64_t), 64);
    nk_size_t const path_bytes = nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64);
    views->points_stride = points;
    if (workspace) {
        nk_byte_t *cursor = (nk_byte_t *)workspace;
        views->row_points = (nk_f64_t *)cursor, views->column_points = (nk_f64_t *)(cursor + points_bytes);
        views->moved_points = (nk_f64_t *)(cursor + 2 * points_bytes);
        views->path_rows = (nk_u32_t *)(cursor + 3 * points_bytes);
        views->path_columns = (nk_u32_t *)(cursor + 3 * points_bytes + path_bytes);
        views->grid = cursor + 3 * points_bytes + 2 * path_bytes;
    }
    return 3 * points_bytes + 2 * path_bytes + nk_alignments_grid_bytes_f64_serial_(points, points);
}

/** The @c f32 scratch of Warping-Procrustes between @c f16 clouds, laid out as
 *  @c nk_warpingprocrustes_views_f64_serial_t with an @c f32 warping grid. */
typedef struct nk_warpingprocrustes_views_f32_serial_t {
    nk_f32_t *row_points, *column_points, *moved_points;
    nk_u32_t *path_rows, *path_columns;
    nk_warping_grid_f32_serial_t grid;
    nk_size_t points_stride;
} nk_warpingprocrustes_views_f32_serial_t;

/** @copydoc nk_warpingprocrustes_views_f64_serial_ */
NUMKONG_INLINE nk_size_t nk_warpingprocrustes_views_f32_serial_(nk_size_t points, void *workspace,
                                                                nk_warpingprocrustes_views_f32_serial_t *views) {
    nk_size_t const points_bytes = nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f32_t), 64);
    nk_size_t const path_bytes = nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64);
    views->points_stride = points;
    if (workspace) {
        nk_byte_t *cursor = (nk_byte_t *)workspace;
        views->row_points = (nk_f32_t *)cursor, views->column_points = (nk_f32_t *)(cursor + points_bytes);
        views->moved_points = (nk_f32_t *)(cursor + 2 * points_bytes);
        views->path_rows = (nk_u32_t *)(cursor + 3 * points_bytes);
        views->path_columns = (nk_u32_t *)(cursor + 3 * points_bytes + path_bytes);
        nk_warping_grid_carve_f32_serial_(&views->grid, points, cursor + 3 * points_bytes + 2 * path_bytes);
    }
    return 3 * points_bytes + 2 * path_bytes + nk_warping_grid_bytes_f32_serial_(points);
}

/** The largest side of a pair of clouds of up to @p row_points and @p column_points points, or 0
 *  when its sizes or its grid's cells pass the size type. */
NUMKONG_INLINE nk_size_t nk_warpingprocrustes_points_serial_(nk_size_t row_points, nk_size_t column_points) {
    nk_size_t const points = row_points > column_points ? row_points : column_points;
    nk_size_t cells;
    if (((nk_u64_t)points >> 32) || !nk_size_mul_checked_(points, points, &cells)) return 0;
    return points;
}

NUMKONG_INLINE nk_status_t nk_warpingprocrustes_workspace_f64_serial_(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace) {
    nk_size_t const points = nk_warpingprocrustes_points_serial_(row_points, column_points);
    if (!points && (row_points || column_points)) return nk_unexpected_dimensions_k;
    nk_warpingprocrustes_views_f64_serial_t views;
    nk_size_t const bytes = nk_warpingprocrustes_views_f64_serial_(points, NUMKONG_NULL, &views);
    nk_workspace_fill_device_(workspace, bytes, bytes, 0);
    return nk_success_k;
}

NUMKONG_INLINE nk_status_t nk_warpingprocrustes_workspace_f32_serial_(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace) {
    nk_size_t const points = nk_warpingprocrustes_points_serial_(row_points, column_points);
    if (!points && (row_points || column_points)) return nk_unexpected_dimensions_k;
    nk_warpingprocrustes_views_f32_serial_t views;
    nk_size_t const bytes = nk_warpingprocrustes_views_f32_serial_(points, NUMKONG_NULL, &views);
    nk_workspace_fill_device_(workspace, bytes, bytes, 0);
    return nk_success_k;
}

/** Checks a call over @c f32 or @c f64 packs, whose headers match, against its contract, and carves
 *  its views out of @p workspace . */
NUMKONG_INLINE nk_status_t nk_warpingprocrustes_open_f64_serial_(nk_shapes_packs_t a_packed, nk_size_t rows,
                                                                 nk_shapes_packs_t b_packed, nk_size_t columns,
                                                                 nk_size_t row_points, nk_size_t column_points,
                                                                 void *workspace, nk_size_t workspace_bytes,
                                                                 nk_warpingprocrustes_views_f64_serial_t *views) {
    nk_size_t const points = nk_warpingprocrustes_points_serial_(row_points, column_points);
    if (!points && (row_points || column_points)) return nk_unexpected_dimensions_k;
    if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;
    if (workspace_bytes < nk_warpingprocrustes_views_f64_serial_(points, NUMKONG_NULL, views))
        return nk_unexpected_dimensions_k;
    nk_warpingprocrustes_views_f64_serial_(points, workspace, views);
    return nk_success_k;
}

/** Checks a call over @c f16 packs against its contract, and carves its views out of
 *  @p workspace . */
NUMKONG_INLINE nk_status_t nk_warpingprocrustes_open_f32_serial_(nk_shapes_packs_t a_packed, nk_size_t rows,
                                                                 nk_shapes_packs_t b_packed, nk_size_t columns,
                                                                 nk_size_t row_points, nk_size_t column_points,
                                                                 void *workspace, nk_size_t workspace_bytes,
                                                                 nk_warpingprocrustes_views_f32_serial_t *views) {
    nk_size_t const points = nk_warpingprocrustes_points_serial_(row_points, column_points);
    if (!points && (row_points || column_points)) return nk_unexpected_dimensions_k;
    if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;
    if (workspace_bytes < nk_warpingprocrustes_views_f32_serial_(points, NUMKONG_NULL, views))
        return nk_unexpected_dimensions_k;
    nk_warpingprocrustes_views_f32_serial_(points, workspace, views);
    return nk_success_k;
}

/** One pair of @c f32 or @c f64 packs in canonical order, and its search: the fit and shift of the
 *  current round, and the least score with its fit, the inner rotation. */
typedef struct nk_warpingprocrustes_pair_f64_serial_t {
    void const *row_packed, *column_packed;
    nk_size_t rows, columns;
    nk_f64_t unit, factors[2], fit[9], shift[3], best, inner[9];
    int swapped, compensated;
} nk_warpingprocrustes_pair_f64_serial_t;

/** One pair of @c f16 packs, searched in @c f32 as @c nk_warpingprocrustes_pair_f64_serial_ is. */
typedef struct nk_warpingprocrustes_pair_f32_serial_t {
    void const *row_packed, *column_packed;
    nk_size_t rows, columns;
    nk_f32_t unit, factors[2], fit[9], shift[3], best, inner[9];
    int swapped;
} nk_warpingprocrustes_pair_f32_serial_t;

/** Orders a pair of finite @c f32 or @c f64 packs, the column pack first when @p swapped , and
 *  starts its search. An empty side scores 0 against an empty side and +∞ otherwise, with the
 *  identity, both final. Returns whether the search runs. */
NUMKONG_INLINE int nk_warpingprocrustes_pair_order_f64_serial_(void const *a_pack, void const *b_pack, int swapped,
                                                               nk_f64_t *result, nk_f32_t *rotation,
                                                               nk_warpingprocrustes_pair_f64_serial_t *pair) {
    pair->swapped = swapped;
    pair->row_packed = swapped ? b_pack : a_pack, pair->column_packed = swapped ? a_pack : b_pack;
    pair->unit = nk_shapes_pair_unit_f64_serial_(pair->row_packed, pair->column_packed, pair->factors);
    pair->rows = (nk_size_t)((nk_shapes_packed_header_f64_t const *)pair->row_packed)->points;
    pair->columns = (nk_size_t)((nk_shapes_packed_header_f64_t const *)pair->column_packed)->points;
    pair->best = NUMKONG_F64_INF;
    for (int cell = 0; cell != 9; ++cell) pair->inner[cell] = cell % 4 ? 0 : 1;
    if (pair->rows && pair->columns) return 1;
    *result = pair->rows == pair->columns ? 0 : NUMKONG_F64_INF;
    for (int cell = 0; rotation && cell != 9; ++cell) rotation[cell] = cell % 4 ? 0 : 1;
    return 0;
}

/** @copydoc nk_warpingprocrustes_pair_order_f64_serial_ */
NUMKONG_INLINE int nk_warpingprocrustes_pair_order_f32_serial_(void const *a_pack, void const *b_pack, int swapped,
                                                               nk_f32_t *result, nk_f32_t *rotation,
                                                               nk_warpingprocrustes_pair_f32_serial_t *pair) {
    pair->swapped = swapped;
    pair->row_packed = swapped ? b_pack : a_pack, pair->column_packed = swapped ? a_pack : b_pack;
    pair->unit = nk_shapes_pair_unit_f32_serial_(pair->row_packed, pair->column_packed, pair->factors);
    pair->rows = ((nk_shapes_packed_header_f32_t const *)pair->row_packed)->points;
    pair->columns = ((nk_shapes_packed_header_f32_t const *)pair->column_packed)->points;
    pair->best = NUMKONG_F32_INF;
    for (int cell = 0; cell != 9; ++cell) pair->inner[cell] = cell % 4 ? 0 : 1;
    if (pair->rows && pair->columns) return 1;
    *result = pair->rows == pair->columns ? 0 : NUMKONG_F32_INF;
    for (int cell = 0; rotation && cell != 9; ++cell) rotation[cell] = cell % 4 ? 0 : 1;
    return 0;
}

/** Opens the pair of @c f64 packs @p a_pack and @p b_pack : NaN with a NaN rotation when either
 *  holds a non-finite point, or an empty side as @c nk_warpingprocrustes_pair_order_f64_serial_
 *  scores it, are final; otherwise both chains widen into @p views , axis after axis, onto their
 *  shared unit. Returns whether the search runs. */
NUMKONG_INLINE int nk_warpingprocrustes_pair_open_f64_serial_(void const *a_pack, void const *b_pack,
                                                              nk_warpingprocrustes_views_f64_serial_t const *views,
                                                              nk_f64_t *result, nk_f32_t *rotation,
                                                              nk_warpingprocrustes_pair_f64_serial_t *pair) {
    if (!nk_shapes_packs_finite_f64_serial_(a_pack, b_pack, result, rotation)) return 0;
    int const swapped = nk_shapes_column_first_f64_serial_(a_pack, b_pack);
    if (!nk_warpingprocrustes_pair_order_f64_serial_(a_pack, b_pack, swapped, result, rotation, pair)) return 0;
    pair->compensated = 1;
    nk_size_t axis_stride;
    nk_size_t const stride = views->points_stride;
    for (int side = 0; side != 2; ++side) {
        nk_f64_t const *axes = nk_shapes_packed_axes_f64_serial_(side ? pair->column_packed : pair->row_packed,
                                                                 &axis_stride);
        nk_f64_t *points = side ? views->column_points : views->row_points;
        nk_size_t const count = side ? pair->columns : pair->rows;
        for (nk_size_t axis = 0; axis != 3; ++axis)
            for (nk_size_t index = 0; index != count; ++index)
                points[axis * stride + index] = axes[axis * axis_stride + index] * pair->factors[side];
    }
    return 1;
}

/** Opens the pair of @c f32 packs @p a_pack and @p b_pack , widened to @c f64 and summed plainly,
 *  as @c nk_warpingprocrustes_pair_open_f64_serial_ does. */
NUMKONG_INLINE int nk_warpingprocrustes_pair_open_f32_serial_(void const *a_pack, void const *b_pack,
                                                              nk_warpingprocrustes_views_f64_serial_t const *views,
                                                              nk_f64_t *result, nk_f32_t *rotation,
                                                              nk_warpingprocrustes_pair_f64_serial_t *pair) {
    if (!nk_shapes_packs_finite_f64_serial_(a_pack, b_pack, result, rotation)) return 0;
    int const swapped = nk_shapes_column_first_f32_serial_(a_pack, b_pack);
    if (!nk_warpingprocrustes_pair_order_f64_serial_(a_pack, b_pack, swapped, result, rotation, pair)) return 0;
    pair->compensated = 0;
    nk_size_t axis_stride;
    nk_size_t const stride = views->points_stride;
    for (int side = 0; side != 2; ++side) {
        nk_f32_t const *axes = nk_shapes_packed_axes_f32_serial_(side ? pair->column_packed : pair->row_packed,
                                                                 &axis_stride);
        nk_f64_t *points = side ? views->column_points : views->row_points;
        nk_size_t const count = side ? pair->columns : pair->rows;
        for (nk_size_t axis = 0; axis != 3; ++axis)
            for (nk_size_t index = 0; index != count; ++index)
                points[axis * stride + index] = (nk_f64_t)axes[axis * axis_stride + index] * pair->factors[side];
    }
    return 1;
}

/** Opens the pair of @c f16 packs @p a_pack and @p b_pack , widened to @c f32 , as
 *  @c nk_warpingprocrustes_pair_open_f64_serial_ does. */
NUMKONG_INLINE int nk_warpingprocrustes_pair_open_f16_serial_(void const *a_pack, void const *b_pack,
                                                              nk_warpingprocrustes_views_f32_serial_t const *views,
                                                              nk_f32_t *result, nk_f32_t *rotation,
                                                              nk_warpingprocrustes_pair_f32_serial_t *pair) {
    if (!nk_shapes_packs_finite_f32_serial_(a_pack, b_pack, result, rotation)) return 0;
    int const swapped = nk_shapes_column_first_f16_serial_(a_pack, b_pack);
    if (!nk_warpingprocrustes_pair_order_f32_serial_(a_pack, b_pack, swapped, result, rotation, pair)) return 0;
    nk_size_t axis_stride;
    nk_size_t const stride = views->points_stride;
    for (int side = 0; side != 2; ++side) {
        nk_f16_t const *axes = nk_shapes_packed_axes_f16_serial_(side ? pair->column_packed : pair->row_packed,
                                                                 &axis_stride);
        nk_f32_t *points = side ? views->column_points : views->row_points;
        nk_size_t const count = side ? pair->columns : pair->rows;
        for (nk_size_t axis = 0; axis != 3; ++axis)
            for (nk_size_t index = 0; index != count; ++index) {
                nk_f32_t value;
                nk_f16_to_f32_serial_(axes + axis * axis_stride + index, &value);
                points[axis * stride + index] = value * pair->factors[side];
            }
    }
    return 1;
}

/** Opens round @p round of a pair's search: every third round restarts from the next proper flip,
 *  then the column chain moves by the current fit and the grid opens on its anchor. */
NUMKONG_INLINE void nk_warpingprocrustes_round_open_f64_serial_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                                nk_warpingprocrustes_pair_f64_serial_t *pair, int round,
                                                                nk_alignments_grid_f64_serial_t *grid) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *points = views->column_points;
    nk_f64_t const *fit = pair->fit, *shift = pair->shift;
    if (round % 3 == 0) {
        int const flip = nk_warpingprocrustes_flips_k[round / 3];
        for (int cell = 0; cell != 9; ++cell) pair->fit[cell] = 0;
        pair->fit[0] = (flip & 1) ? -1 : 1, pair->fit[4] = (flip & 2) ? -1 : 1, pair->fit[8] = (flip & 4) ? -1 : 1;
        pair->shift[0] = pair->shift[1] = pair->shift[2] = 0;
    }
    for (nk_size_t column = 0; column != pair->columns; ++column)
        for (int axis = 0; axis != 3; ++axis)
            views->moved_points[axis * stride + column] = fit[axis * 3] * points[column] +
                                                          fit[axis * 3 + 1] * points[stride + column] +
                                                          fit[axis * 3 + 2] * points[2 * stride + column] + shift[axis];
    nk_warping_open_f64_serial_(grid, pair->columns, views->grid, pair->compensated);
}

/** Fills the grid's scores with the squared distances of row point @p row to every moved point. */
NUMKONG_INLINE void nk_warpingprocrustes_costs_f64_serial_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                           nk_warpingprocrustes_pair_f64_serial_t const *pair,
                                                           nk_alignments_grid_f64_serial_t *grid, nk_size_t row) {
    nk_size_t const stride = views->points_stride;
    nk_f64_t const *moved = views->moved_points;
    nk_f64_t const x = views->row_points[row], y = views->row_points[stride + row];
    nk_f64_t const z = views->row_points[2 * stride + row];
    for (nk_size_t column = 0; column != pair->columns; ++column) {
        nk_f64_t const delta_x = x - moved[column], delta_y = y - moved[stride + column];
        nk_f64_t const delta_z = z - moved[2 * stride + column];
        grid->scores[column] = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
    }
}

/** Closes a round once its warping rows ran: fits the column chain onto the row chain over the
 *  path, scores the fit by the path's squared residuals, and keeps it when it scores least. */
NUMKONG_INLINE void nk_warpingprocrustes_round_close_f64_serial_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                                 nk_warpingprocrustes_pair_f64_serial_t *pair,
                                                                 nk_alignments_grid_f64_serial_t const *grid) {
    nk_size_t const stride = views->points_stride;
    nk_alignments_chain_serial_t const row_chain = {views->row_points, 1, stride, 1};
    nk_alignments_chain_serial_t const column_chain = {views->column_points, 1, stride, 1};
    nk_f64_t const *points = views->column_points, *fit = pair->fit, *shift = pair->shift;
    nk_size_t count;
    nk_f64_t rmsd, squares = 0, squares_error = 0;
    nk_warping_finish_f64_serial_(grid, pair->rows, pair->columns, views->path_rows, views->path_columns, &count);
    nk_superposition_chains_serial_(&column_chain, &row_chain, views->path_columns, views->path_rows, count,
                                    pair->compensated, pair->fit, pair->shift, &rmsd);
    for (nk_size_t index = 0; index != count; ++index) {
        nk_size_t const row = views->path_rows[index], column = views->path_columns[index];
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const delta = views->row_points[axis * stride + row] -
                                   (fit[axis * 3] * points[column] + fit[axis * 3 + 1] * points[stride + column] +
                                    fit[axis * 3 + 2] * points[2 * stride + column] + shift[axis]);
            squares = nk_alignments_add_f64_serial_(squares, &squares_error, delta * delta, pair->compensated);
        }
    }
    nk_f64_t const score = nk_f64_compensated_sum_(squares, squares_error);
    if (!(score < pair->best)) return;
    pair->best = score;
    for (int cell = 0; cell != 9; ++cell) pair->inner[cell] = fit[cell];
}

/** Writes a pair's distance from its least score, and unless null its rotation taking the column
 *  cloud onto the row cloud, transposed back when the pair was swapped. */
NUMKONG_INLINE void nk_warpingprocrustes_pair_close_f64_serial_(nk_warpingprocrustes_pair_f64_serial_t const *pair,
                                                                nk_f64_t *result, nk_f32_t *rotation) {
    *result = pair->unit * nk_sqrt_f64_serial_(pair->best);
    if (!rotation) return;
    nk_f64_t pair_rotation[9];
    nk_shapes_rotation_f64_serial_(((nk_shapes_packed_header_f64_t const *)pair->row_packed)->frame, pair->inner,
                                   ((nk_shapes_packed_header_f64_t const *)pair->column_packed)->frame, pair_rotation);
    for (int cell = 0; cell != 9; ++cell)
        rotation[cell] = (nk_f32_t)pair_rotation[pair->swapped ? cell % 3 * 3 + cell / 3 : cell];
}

/** The searched rounds of a pair of @c f32 or @c f64 packs, each warping row staged and swept in
 *  serial's order. */
NUMKONG_INLINE void nk_warpingprocrustes_search_f64_serial_(nk_warpingprocrustes_views_f64_serial_t const *views,
                                                            nk_warpingprocrustes_pair_f64_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_alignments_grid_f64_serial_t grid;
        nk_warpingprocrustes_round_open_f64_serial_(views, pair, round, &grid);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_costs_f64_serial_(views, pair, &grid, row);
            nk_warping_row_open_f64_serial_(&grid, row, 0, pair->columns);
            nk_warping_stage_f64_serial_(&grid, row, 0, pair->columns);
            nk_warping_sweep_f64_serial_(&grid, row, 0, pair->columns);
        }
        nk_warpingprocrustes_round_close_f64_serial_(views, pair, &grid);
    }
}

/** One warping row of an @c f16 pair in @c f32 : the previous row, the moved column chain axis
 *  after axis, the row point, and where its stage leaves the lesser neighbours, costs and steps. */
typedef struct nk_warpingprocrustes_row_f32_t {
    nk_f32_t const *previous, *moved_x, *moved_y, *moved_z;
    nk_f32_t *staged, *costs;
    nk_u8_t *steps;
    nk_f32_t x, y, z;
    nk_size_t columns;
} nk_warpingprocrustes_row_f32_t;

/** Opens round @p round of an @c f16 pair's search in @c f32 , as
 *  @c nk_warpingprocrustes_round_open_f64_serial_ does. */
NUMKONG_INLINE void nk_warpingprocrustes_round_open_f32_serial_(nk_warpingprocrustes_views_f32_serial_t *views,
                                                                nk_warpingprocrustes_pair_f32_serial_t *pair,
                                                                int round) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *points = views->column_points;
    nk_f32_t const *fit = pair->fit, *shift = pair->shift;
    if (round % 3 == 0) {
        int const flip = nk_warpingprocrustes_flips_k[round / 3];
        for (int cell = 0; cell != 9; ++cell) pair->fit[cell] = 0;
        pair->fit[0] = (flip & 1) ? -1 : 1, pair->fit[4] = (flip & 2) ? -1 : 1, pair->fit[8] = (flip & 4) ? -1 : 1;
        pair->shift[0] = pair->shift[1] = pair->shift[2] = 0;
    }
    for (nk_size_t column = 0; column != pair->columns; ++column)
        for (int axis = 0; axis != 3; ++axis)
            views->moved_points[axis * stride + column] = fit[axis * 3] * points[column] +
                                                          fit[axis * 3 + 1] * points[stride + column] +
                                                          fit[axis * 3 + 2] * points[2 * stride + column] + shift[axis];
    nk_warping_open_f32_serial_(&views->grid, pair->columns);
}

/** The data of warping row @p row of an @c f16 pair for its stage. */
NUMKONG_INLINE nk_warpingprocrustes_row_f32_t
nk_warpingprocrustes_row_f32_serial_(nk_warpingprocrustes_views_f32_serial_t const *views, nk_size_t row) {
    nk_size_t const stride = views->points_stride, columns = views->grid.columns;
    nk_warpingprocrustes_row_f32_t staging;
    staging.previous = views->grid.values[(row & 1) ^ 1];
    staging.moved_x = views->moved_points, staging.moved_y = views->moved_points + stride;
    staging.moved_z = views->moved_points + 2 * stride;
    staging.staged = views->grid.staged, staging.costs = views->grid.costs;
    staging.steps = views->grid.steps + row * columns;
    staging.x = views->row_points[row], staging.y = views->row_points[stride + row];
    staging.z = views->row_points[2 * stride + row];
    staging.columns = columns;
    return staging;
}

/** Stages one row: each column's squared distance to the row point and the lesser of its diagonal
 *  and upper neighbours, the diagonal on ties, with its step. */
NUMKONG_INLINE void nk_warpingprocrustes_stage_f32_serial_(nk_warpingprocrustes_row_f32_t const *row) {
    for (nk_size_t column = 0; column != row->columns; ++column) {
        nk_f32_t const diagonal = row->previous[column], up = row->previous[column + 1];
        int const takes_diagonal = diagonal <= up;
        nk_f32_t const delta_x = row->x - row->moved_x[column], delta_y = row->y - row->moved_y[column];
        nk_f32_t const delta_z = row->z - row->moved_z[column];
        row->staged[column] = takes_diagonal ? diagonal : up;
        row->steps[column] = takes_diagonal ? nk_alignments_diagonal_k : nk_alignments_up_k;
        row->costs[column] = delta_x * delta_x + delta_y * delta_y + delta_z * delta_z;
    }
}

/** The proper rotation in @c f32 of the column chain onto the row chain over the first @p count
 *  cells of the path, at least 3, around their centroids: chains keep their handedness, so a
 *  reflection flips the last singular vector. */
NUMKONG_INLINE void nk_warpingprocrustes_rotation_f32_serial_(nk_warpingprocrustes_views_f32_serial_t const *views,
                                                              nk_size_t count, nk_f32_t const *row_centroid,
                                                              nk_f32_t const *column_centroid, nk_f32_t *rotation) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t products[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, svd_left[9], svd_diagonal[9], svd_right[9];
    for (nk_size_t index = 0; index != count; ++index) {
        nk_f32_t row_point[3], column_point[3];
        for (int axis = 0; axis != 3; ++axis)
            row_point[axis] = views->row_points[axis * stride + views->path_rows[index]] - row_centroid[axis],
            column_point[axis] = views->column_points[axis * stride + views->path_columns[index]] -
                                 column_centroid[axis];
        for (int cell = 0; cell != 9; ++cell) products[cell] += column_point[cell / 3] * row_point[cell % 3];
    }
    nk_svd3x3_f32_serial_(products, svd_left, svd_diagonal, svd_right);
    nk_rotation_from_svd_f32_serial_(svd_left, svd_right, rotation);
    if (nk_det3x3_f32_serial_(rotation) >= 0) return;
    svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
    nk_rotation_from_svd_f32_serial_(svd_left, svd_right, rotation);
}

/** The proper fit in @c f32 of the column chain onto the row chain over the first @p count cells of
 *  the path, left in the pair's fit and shift: the identity below 3 cells. */
NUMKONG_INLINE void nk_warpingprocrustes_fit_f32_serial_(nk_warpingprocrustes_views_f32_serial_t const *views,
                                                         nk_warpingprocrustes_pair_f32_serial_t *pair,
                                                         nk_size_t count) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t row_centroid[3] = {0, 0, 0}, column_centroid[3] = {0, 0, 0};
    for (nk_size_t index = 0; index != count; ++index)
        for (int axis = 0; axis != 3; ++axis)
            row_centroid[axis] += views->row_points[axis * stride + views->path_rows[index]],
                column_centroid[axis] += views->column_points[axis * stride + views->path_columns[index]];
    for (int axis = 0; axis != 3; ++axis)
        row_centroid[axis] /= (nk_f32_t)count, column_centroid[axis] /= (nk_f32_t)count;
    for (int cell = 0; cell != 9; ++cell) pair->fit[cell] = cell % 4 ? 0 : 1;
    if (count >= 3) nk_warpingprocrustes_rotation_f32_serial_(views, count, row_centroid, column_centroid, pair->fit);
    for (int axis = 0; axis != 3; ++axis)
        pair->shift[axis] = row_centroid[axis] -
                            (pair->fit[axis * 3] * column_centroid[0] + pair->fit[axis * 3 + 1] * column_centroid[1] +
                             pair->fit[axis * 3 + 2] * column_centroid[2]);
}

/** Closes a round of an @c f16 pair's search in @c f32 , as
 *  @c nk_warpingprocrustes_round_close_f64_serial_ does. */
NUMKONG_INLINE void nk_warpingprocrustes_round_close_f32_serial_(nk_warpingprocrustes_views_f32_serial_t const *views,
                                                                 nk_warpingprocrustes_pair_f32_serial_t *pair) {
    nk_size_t const stride = views->points_stride;
    nk_f32_t const *points = views->column_points, *fit = pair->fit, *shift = pair->shift;
    nk_size_t const count = nk_warping_trace_serial_(views->grid.steps, pair->columns, pair->rows - 1,
                                                     pair->columns - 1, views->path_rows, views->path_columns);
    nk_warpingprocrustes_fit_f32_serial_(views, pair, count);
    nk_f32_t squares = 0;
    for (nk_size_t index = 0; index != count; ++index) {
        nk_size_t const row = views->path_rows[index], column = views->path_columns[index];
        for (int axis = 0; axis != 3; ++axis) {
            nk_f32_t const delta = views->row_points[axis * stride + row] -
                                   (fit[axis * 3] * points[column] + fit[axis * 3 + 1] * points[stride + column] +
                                    fit[axis * 3 + 2] * points[2 * stride + column] + shift[axis]);
            squares += delta * delta;
        }
    }
    if (!(squares < pair->best)) return;
    pair->best = squares;
    for (int cell = 0; cell != 9; ++cell) pair->inner[cell] = fit[cell];
}

/** Writes an @c f16 pair's distance and rotation, as @c nk_warpingprocrustes_pair_close_f64_serial_
 *  does in @c f32 . */
NUMKONG_INLINE void nk_warpingprocrustes_pair_close_f32_serial_(nk_warpingprocrustes_pair_f32_serial_t const *pair,
                                                                nk_f32_t *result, nk_f32_t *rotation) {
    *result = pair->unit * nk_sqrt_f32_serial_(pair->best);
    if (!rotation) return;
    nk_f32_t pair_rotation[9];
    nk_shapes_rotation_f32_serial_(((nk_shapes_packed_header_f32_t const *)pair->row_packed)->frame, pair->inner,
                                   ((nk_shapes_packed_header_f32_t const *)pair->column_packed)->frame, pair_rotation);
    for (int cell = 0; cell != 9; ++cell)
        rotation[cell] = pair_rotation[pair->swapped ? cell % 3 * 3 + cell / 3 : cell];
}

/** The searched rounds of a pair of @c f16 packs in @c f32 , each warping row staged and swept in
 *  serial's order. */
NUMKONG_INLINE void nk_warpingprocrustes_search_f32_serial_(nk_warpingprocrustes_views_f32_serial_t *views,
                                                            nk_warpingprocrustes_pair_f32_serial_t *pair) {
    for (int round = 0; round != nk_warpingprocrustes_rounds_k; ++round) {
        nk_warpingprocrustes_round_open_f32_serial_(views, pair, round);
        for (nk_size_t row = 0; row != pair->rows; ++row) {
            nk_warpingprocrustes_row_f32_t const staging = nk_warpingprocrustes_row_f32_serial_(views, row);
            nk_warpingprocrustes_stage_f32_serial_(&staging);
            nk_warping_sweep_f32_serial_(&views->grid, row);
        }
        nk_warpingprocrustes_round_close_f32_serial_(views, pair);
    }
}

#if NUMKONG_TARGET_SERIAL

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_serial(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_serial(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f64_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_serial(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_warpingprocrustes_workspace_f32_serial_(row_points, column_points, workspace);
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_serial(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f64_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_warpingprocrustes_views_f64_serial_t views;
    nk_status_t const status = nk_warpingprocrustes_open_f64_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f64_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_serial_(&views, &pair);
            nk_warpingprocrustes_pair_close_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_serial(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f64_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_warpingprocrustes_views_f64_serial_t views;
    nk_status_t const status = nk_warpingprocrustes_open_f64_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f64_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f32_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f64_serial_(&views, &pair);
            nk_warpingprocrustes_pair_close_f64_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_serial(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f32_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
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
    nk_warpingprocrustes_views_f32_serial_t views;
    nk_status_t const status = nk_warpingprocrustes_open_f32_serial_(a_packed, rows, b_packed, columns, row_points,
                                                                     column_points, workspace, workspace_bytes, &views);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row != rows_end; ++row) {
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(results, row * results_stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            nk_f32_t *rotation = rotations ? rotations + (row * columns + column) * 9 : NUMKONG_NULL;
            nk_warpingprocrustes_pair_f32_serial_t pair;
            if (!nk_warpingprocrustes_pair_open_f16_serial_(nk_shapes_pack_serial_(a_packed, row),
                                                            nk_shapes_pack_serial_(b_packed, column), &views,
                                                            results_row + column, rotation, &pair))
                continue;
            nk_warpingprocrustes_search_f32_serial_(&views, &pair);
            nk_warpingprocrustes_pair_close_f32_serial_(&pair, results_row + column, rotation);
        }
    }
    return nk_success_k;
}

#endif // NUMKONG_TARGET_SERIAL

#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("", on)
#elif defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

#if defined(__clang__) && !defined(__NVCC__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__) && !defined(__NVCC__)
#pragma GCC pop_options
#endif

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_SHAPES_SERIAL_H
