/**
 *  @file cpp/numkong/shapes.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ bindings for many-to-many shape distances.
 *
 *  Every wrapper dispatches to the best C kernel of the capabilities it is given.
 *
 *  @code{.cpp}
 *  std::uint32_t const offsets[] = {0, 4, 9}; // two clouds over the 9 rows of `points`
 *  auto [packs, status] = nk::shapes_packed_matrix<nk::f32_t>::make(points, {offsets, 3u});
 *  if (nk::failed(status)) return status;
 *  nk::f64_t distances[4];
 *  return nk::hausdorffs_packed(packs, packs, {distances, 2, 2}, {}, nk::f64_t::positive_infinity());
 *  @endcode
 */
#ifndef NUMKONG_SHAPES_HPP
#define NUMKONG_SHAPES_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint32_t`

#include <limits>      // `std::numeric_limits`
#include <memory>      // `std::allocator_traits`
#include <span>        // `std::span`
#include <type_traits> // `std::conditional_t`
#include <utility>     // `std::move`

#include "numkong/shapes.h"    // `nk_shapes_pack_size_f64_best`
#include "numkong/vector.hpp"  // `vector`
#include "numkong/tensor.hpp"  // `matrix_span`, `tensor_span`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/** A cloud's point count, centroid, principal-axis quaternion, normalization scale,
 *  three second-moment eigenvalues and largest radius, copied from its pack. */
template <typename distance_type_>
struct shapes_packed_pose {
    std::size_t points;
    distance_type_ centroid[3], frame[4], scale, spreads[3], max_radius;
};

/** Sizes both blocks of a @c shapes_packed_matrix for the clouds of @p offsets and has @p kernel
 *  fill them. */
template <a_shapes_dtype value_type_, typename byte_allocator_type_, typename kernel_type_, nk_capability_t vendor_>
status_t shapes_repack_(vector<byte_t, byte_allocator_type_> &host, vector<byte_t, byte_allocator_type_> &device,
                        matrix_view<value_type_> points, vector_view<std::uint32_t> offsets, kernel_type_ kernel,
                        stream<vendor_> const &stream) noexcept {
    // C reads the offsets as one run, so a strided view would be misread
    if (points.rank() != 2 || points.extent(1) != 3 || !points.is_contiguous() || offsets.empty() ||
        !offsets.is_contiguous() || offsets[offsets.size() - 1] != points.extent(0))
        return status_t::unexpected_dimensions_k;
    std::size_t const clouds = offsets.size() - 1;
    nk_workspace_t workspace {};
    auto const size = [&](auto size_kernel) {
        return static_cast<status_t>(size_kernel(offsets.data(), clouds, &workspace, stream.capabilities()));
    };
    status_t status;
    if constexpr (std::is_same_v<value_type_, f64_t>) status = size(nk_shapes_pack_size_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) status = size(nk_shapes_pack_size_f32_best);
    else status = size(nk_shapes_pack_size_f16_best);
    if (failed(status)) return status;
    std::size_t const host_bytes = workspace.host.fastest_bytes, device_bytes = workspace.device.fastest_bytes;
    if (status = device.reserve(device_bytes); failed(status)) return status;
    if (status = host.reserve(host_bytes); failed(status)) return status;
    if (status = device.resize(device_bytes); failed(status)) return status;
    if (status = host.resize(host_bytes); failed(status)) return status;
    status = static_cast<status_t>(kernel(points.raw_values_data(), offsets.data(), clouds, host.data(), device.data(),
                                          0, clouds, stream.capabilities(), stream.get()));
    if (failed(status)) host.clear(), device.clear();
    return status;
}

/** Selects the kernel of @c shapes_packed_matrix::assign for the dtype. */
template <a_shapes_dtype value_type_, typename byte_allocator_type_, nk_capability_t vendor_>
status_t shapes_pack_(vector<byte_t, byte_allocator_type_> &host, vector<byte_t, byte_allocator_type_> &device,
                      matrix_view<value_type_> points, vector_view<std::uint32_t> offsets,
                      stream<vendor_> const &stream) noexcept {
    if constexpr (std::is_same_v<value_type_, f64_t>)
        return shapes_repack_(host, device, points, offsets, nk_shapes_pack_f64_best, stream);
    else if constexpr (std::is_same_v<value_type_, f32_t>)
        return shapes_repack_(host, device, points, offsets, nk_shapes_pack_f32_best, stream);
    else return shapes_repack_(host, device, points, offsets, nk_shapes_pack_f16_best, stream);
}

/** Selects the kernel of @c shapes_packed_matrix::assign_normalized for the dtype. */
template <a_shapes_dtype value_type_, typename byte_allocator_type_, nk_capability_t vendor_>
status_t shapes_pack_normalized_(vector<byte_t, byte_allocator_type_> &host,
                                 vector<byte_t, byte_allocator_type_> &device, matrix_view<value_type_> points,
                                 vector_view<std::uint32_t> offsets, stream<vendor_> const &stream) noexcept {
    if constexpr (std::is_same_v<value_type_, f64_t>)
        return shapes_repack_(host, device, points, offsets, nk_shapes_pack_normalized_f64_best, stream);
    else if constexpr (std::is_same_v<value_type_, f32_t>)
        return shapes_repack_(host, device, points, offsets, nk_shapes_pack_normalized_f32_best, stream);
    else return shapes_repack_(host, device, points, offsets, nk_shapes_pack_normalized_f16_best, stream);
}

/**
 *  @brief Move-only set of packed point clouds for many-to-many shape distances.
 *  @tparam value_type_ The point type, @c f64_t, @c f32_t or @c f16_t.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for both blocks, which the host reaches.
 *
 *  The host block holds the sizes and poses, which a GPU pack fills once its stream is done, and
 *  the device block is what kernels read. Both come from @p allocator_type_ , which the device of a
 *  GPU pack must reach too, as unified memory does, and which must outlive every queued consumer.
 */
template <a_shapes_dtype value_type_, a_host_accessible_allocator allocator_type_ = heap_allocator<byte_t>>
class shapes_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> host_;
    vector<byte_t, byte_allocator_t> device_;

  public:
    using value_type = value_type_;

    /** Allocator of the device block, for uses-allocator construction. */
    using allocator_type = allocator_type_;
    using distance_t = typename value_type_::shapes_distance_t;

    shapes_packed_matrix() noexcept = default;
    explicit shapes_packed_matrix(allocator_type_ alloc) noexcept
        : host_(byte_allocator_t(alloc)), device_(byte_allocator_t(alloc)) {}
    shapes_packed_matrix(shapes_packed_matrix &&) noexcept = default;
    shapes_packed_matrix &operator=(shapes_packed_matrix &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a pack kernel failure and after moving the blocks out. */
    bool empty() const noexcept { return host_.empty(); }

    /** Borrows the host block for a raw kernel call. */
    void const *host() const noexcept nk_lifetime_bound_ { return host_.data(); }

    /** Borrows the device block in the allocator's address space for a raw kernel call. */
    void const *device() const noexcept nk_lifetime_bound_ { return device_.data(); }

    /** Number of clouds. */
    std::size_t size() const noexcept {
        nk_size_t clouds = 0;
        if (!empty()) nk_shapes_packed_shape(host(), &clouds, nullptr, nullptr);
        return static_cast<std::size_t>(clouds);
    }

    /** The allocator for packing a replacement in the same memory. */
    allocator_type get_allocator() const noexcept { return allocator_type(device_.get_allocator()); }

    /** Packs every cloud of @p points, as @c assign does, into a new owner over @p allocator. */
    template <nk_capability_t vendor_ = nk_cap_cpus_k>
    static expected<shapes_packed_matrix> make(matrix_view<value_type_> points, vector_view<std::uint32_t> offsets,
                                               allocator_type_ allocator = {},
                                               stream<vendor_> const &stream = {}) noexcept {
        shapes_packed_matrix made(allocator);
        status_t const status = made.assign(points, offsets, stream);
        return {std::move(made), status};
    }

    /** Packs every cloud of @p points, as @c assign_normalized does, into a new owner over
     *  @p allocator. */
    template <nk_capability_t vendor_ = nk_cap_cpus_k>
    static expected<shapes_packed_matrix> make_normalized(matrix_view<value_type_> points,
                                                          vector_view<std::uint32_t> offsets,
                                                          allocator_type_ allocator = {},
                                                          stream<vendor_> const &stream = {}) noexcept {
        shapes_packed_matrix made(allocator);
        status_t const status = made.assign_normalized(points, offsets, stream);
        return {std::move(made), status};
    }

    /**
     *  @brief Packs every cloud of @p points, as @p offsets bounds them, growing the
     *      blocks as needed.
     *  @param[in] points A contiguous @b [points,3] matrix of every cloud's points back to back.
     *  @param[in] offsets Nondecreasing first rows of each cloud from 0, one more than the cloud
     *      count, ending at the number of rows of @p points.
     *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
     *
     *  Each cloud is centered, rotated onto its principal axes, and keeps its constants. The
     *  packs follow input order, and the source clouds may be released once @p stream is done. A
     *  sizing or allocation failure preserves the previous pack. A pack kernel failure leaves
     *  the owner empty.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k Strided or non-triple @p points, or malformed @p offsets.
     *  - The first failure of the size query, an allocation or the pack kernel.
     */
    template <nk_capability_t vendor_ = nk_cap_cpus_k>
    status_t assign(matrix_view<value_type_> points, vector_view<std::uint32_t> offsets,
                    stream<vendor_> const &stream = {}) noexcept {
        return shapes_pack_(host_, device_, points, offsets, stream);
    }

    /**
     *  @brief Packs clouds like @c assign, each divided by its RMS distance from the centroid.
     *
     *  The pack keeps that RMS distance as its scale, or 1 when the cloud has no spread.
     */
    template <nk_capability_t vendor_ = nk_cap_cpus_k>
    status_t assign_normalized(matrix_view<value_type_> points, vector_view<std::uint32_t> offsets,
                               stream<vendor_> const &stream = {}) noexcept {
        return shapes_pack_normalized_(host_, device_, points, offsets, stream);
    }
};

/** How many clouds a pack holds, the most points in any of them and their points together. */
struct shapes_packed_shape_t {
    std::size_t clouds;
    std::size_t largest_points;
    std::size_t points;
};

/** Reads how many clouds @p packed holds and how large they are, from its host block alone. */
template <a_shapes_dtype value_type_, typename allocator_type_>
shapes_packed_shape_t shapes_packed_shape(shapes_packed_matrix<value_type_, allocator_type_> const &packed) noexcept {
    nk_size_t clouds = 0, largest_points = 0, points = 0;
    if (!packed.empty()) nk_shapes_packed_shape(packed.host(), &clouds, &largest_points, &points);
    return {static_cast<std::size_t>(clouds), static_cast<std::size_t>(largest_points),
            static_cast<std::size_t>(points)};
}

/**
 *  @brief Reads one cloud's points and constants from the host block alone.
 *  @param[in] packed The owner of the packs, whose stream is done after a GPU pack.
 *  @param[in] index The cloud, less than @c packed.size(), or @c unexpected_dimensions_k.
 *
 *  The frame is the unit quaternion (x, y, z, w) of 𝑄, and the scale is what the rotated
 *  inputs were divided by: their RMS distance from the centroid, or 1.
 */
template <a_shapes_dtype value_type_, typename allocator_type_>
expected<shapes_packed_pose<typename value_type_::shapes_distance_t>> shapes_packed_poses(
    shapes_packed_matrix<value_type_, allocator_type_> const &packed, std::size_t index) noexcept {
    using distance_t = typename value_type_::shapes_distance_t;
    if (index >= packed.size()) return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&](auto kernel) {
        auto const raw = [](distance_t *values) noexcept {
            return reinterpret_cast<typename distance_t::raw_t *>(values);
        };
        shapes_packed_pose<distance_t> result {};
        nk_size_t points = 0;
        status_t const status = static_cast<status_t>(kernel(packed.host(), &points, raw(result.centroid),
                                                             raw(result.frame), raw(&result.scale), raw(result.spreads),
                                                             raw(&result.max_radius), index, index + 1));
        result.points = static_cast<std::size_t>(points);
        return expected<shapes_packed_pose<distance_t>> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_packed_poses_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_packed_poses_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_packed_poses_f16_best);
    else static_assert(false, "nk_shapes_packed_poses has no kernel for this dtype");
}

/**
 *  @brief Restores one packed cloud as x = scale × 𝑄ᵀ × x′ + centroid, rounded once.
 *  @param[in] packed The owner of the packs, plain or normalized.
 *  @param[in] index The cloud to restore, less than @c packed.size().
 *  @param[out] points A contiguous @b [points,3] matrix with as many rows as the pack holds points.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *
 *  An absolute pack returns its inputs within one storage rounding, and a normalized pack its
 *  cloud at the original scale. The host block supplies the exact number of required rows before
 *  the kernel writes any values.
 */
template <a_shapes_dtype value_type_, typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t shapes_unpack(shapes_packed_matrix<value_type_, allocator_type_> const &packed, std::size_t index,
                       matrix_span<value_type_> points, stream<vendor_> const &stream = {}) noexcept {
    auto const pose = shapes_packed_poses(packed, index);
    if (failed(pose.status)) return pose.status;
    if (points.rank() != 2 || points.extent(0) != pose.value.points || points.extent(1) != 3 || !points.is_contiguous())
        return status_t::unexpected_dimensions_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(packed.host(), packed.device(), index, points.raw_values_data(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_unpack_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_unpack_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_unpack_f16_best);
    else static_assert(false, "nk_shapes_unpack has no kernel for this dtype");
}

/** One distance and optionally one contiguous 3 × 3 rotation per cloud pair. */
template <typename distance_type_>
constexpr bool shape_outputs_supported_(std::size_t rows, std::size_t columns, matrix_span<distance_type_> results,
                                        tensor_span<f32_t, 4> rotations = {}) noexcept {
    if (!is_row_major(results) || results.extent(0) != rows || results.extent(1) != columns) return false;
    return !rotations.data() ||
           (rotations.rank() == 4 && rotations.extent(0) == rows && rotations.extent(1) == columns &&
            rotations.extent(2) == 3 && rotations.extent(3) == 3 && rotations.is_contiguous());
}

/**
 *  @brief Superposed RMSDs between every row pack and every column pack of equally many points.
 *  @param[in] a The row packs, one per row cloud.
 *  @param[in] b The column packs, one per column cloud.
 *  @param[out] results One distance per pair in a row-major @b [rows,columns] matrix.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *
 *  @par Statuses:
 *  - @c misaligned_k
 *  - @c unexpected_dimensions_k The packs differ in points.
 *  - @c missing_kernel_k
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
status_t rmsds_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                      shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                      matrix_span<typename value_type_::shapes_distance_t> results,
                      stream<vendor_> const &stream = {}) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results)) return status_t::unexpected_dimensions_k;
    if (a.empty() || b.empty()) return status_t::success_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.host(), a.device(), b.host(), b.device(), results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), 0, a.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_rmsds_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_rmsds_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_rmsds_packed_f16_best);
    else static_assert(false, "nk_rmsds_packed has no kernel for this dtype");
}

/**
 *  @brief Hausdorff distances between every row and every column pack, the best of 8 axis flips.
 *  @param[in] a The row packs, one per row cloud.
 *  @param[in] b The column packs, one per column cloud.
 *  @param[out] results One distance per pair in a row-major @b [rows,columns] matrix.
 *  @param[out] rotations An empty span or contiguous @b [rows,columns,3,3] rotations taking
 *      each column cloud onto each row cloud through the centroids.
 *  @param[in] limit Distances up to it are exact; past it, a pair may stop early and report a lower
 *      bound that also lies past it, with that bound's flip in @p rotations. Infinity scores all.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
status_t hausdorffs_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                           shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                           matrix_span<typename value_type_::shapes_distance_t> results,
                           tensor_span<f32_t, 4> rotations, typename value_type_::shapes_distance_t limit,
                           stream<vendor_> const &stream = {}) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    if (a.empty() || b.empty()) return status_t::success_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.host(), a.device(), b.host(), b.device(), results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), 0, a.size(),
                                            rotations.raw_values_data(), &limit.raw_, stream.capabilities(),
                                            stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_hausdorffs_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_hausdorffs_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_hausdorffs_packed_f16_best);
    else static_assert(false, "nk_hausdorffs_packed has no kernel for this dtype");
}

/**
 *  @brief Chamfer distances between every row pack and every column pack, the best of 8 axis flips.
 *  @param[in] a The row packs, one per row cloud.
 *  @param[in] b The column packs, one per column cloud.
 *  @param[out] results One distance per pair in a row-major @b [rows,columns] matrix.
 *  @param[out] rotations An empty span or contiguous @b [rows,columns,3,3] rotations taking
 *      each column cloud onto each row cloud through the centroids.
 *  @param[in] limit Distances up to it are exact; past it, a pair may stop early and report a lower
 *      bound that also lies past it, with that bound's flip in @p rotations. Infinity scores all.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c chamfers_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
status_t chamfers_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                         shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                         matrix_span<typename value_type_::shapes_distance_t> results, tensor_span<f32_t, 4> rotations,
                         typename value_type_::shapes_distance_t limit, std::span<byte_t> workspace,
                         stream<vendor_> const &stream = {}) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    if (a.empty() || b.empty()) return status_t::success_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.host(), a.device(), b.host(), b.device(), results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), 0, a.size(),
                                            rotations.raw_values_data(), &limit.raw_, workspace.data(),
                                            workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_chamfers_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_chamfers_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_chamfers_packed_f16_best);
    else static_assert(false, "nk_chamfers_packed has no kernel for this dtype");
}

/**
 *  @brief Reports the scratch @c chamfers_packed accepts between clouds of up to @p row_points and
 *      @p column_points points, all zero when it never takes any.
 *  @param[in] row_points Most points in any row cloud.
 *  @param[in] column_points Most points in any column cloud.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_shapes_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> chamfers_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                   stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_chamfers_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_chamfers_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_chamfers_packed_workspace_f16_best);
    else static_assert(false, "nk_chamfers_packed_workspace has no kernel for this dtype");
}

/**
 *  @brief Reports the scratch @c wassersteinprocrustes_packed accepts between clouds of up to
 *      @p row_points and @p column_points points.
 *  @param[in] row_points Most points in any row cloud.
 *  @param[in] column_points Most points in any column cloud.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_shapes_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> wassersteinprocrustes_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                                stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_wassersteinprocrustes_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>)
        return call(nk_wassersteinprocrustes_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>)
        return call(nk_wassersteinprocrustes_packed_workspace_f16_best);
    else static_assert(false, "nk_wassersteinprocrustes_packed_workspace has no kernel for this dtype");
}

/**
 *  @brief Wasserstein-Procrustes distances between every row pack and every column pack.
 *  @param[in] a The row packs, one per row cloud.
 *  @param[in] b The column packs, one per column cloud.
 *  @param[out] results One distance per pair in a row-major @b [rows,columns] matrix.
 *  @param[out] rotations An empty span or contiguous @b [rows,columns,3,3] rotations taking
 *      each column cloud onto each row cloud through the centroids.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c wassersteinprocrustes_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *
 *  The other parameters match @c chamfers_packed.
 *
 *  @par Statuses:
 *  - @c misaligned_k
 *  - @c unexpected_dimensions_k A short workspace.
 *  - @c missing_kernel_k
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
status_t wassersteinprocrustes_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                                      shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                                      matrix_span<typename value_type_::shapes_distance_t> results,
                                      tensor_span<f32_t, 4> rotations, std::span<byte_t> workspace,
                                      stream<vendor_> const &stream = {}) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    if (a.empty() || b.empty()) return status_t::success_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.host(), a.device(), b.host(), b.device(), results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), 0, a.size(),
                                            rotations.raw_values_data(), workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_wassersteinprocrustes_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_wassersteinprocrustes_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_wassersteinprocrustes_packed_f16_best);
    else static_assert(false, "nk_wassersteinprocrustes_packed has no kernel for this dtype");
}

/** The scratch @c gromovwassersteins_packed accepts, queried like the Procrustes workspace. */
template <a_shapes_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> gromovwassersteins_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                             stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_gromovwassersteins_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_gromovwassersteins_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_gromovwassersteins_packed_workspace_f16_best);
    else static_assert(false, "nk_gromovwassersteins_packed_workspace has no kernel for this dtype");
}

/** Gromov-Wasserstein distances between every row and column pack, with the parameters of
 *  @c wassersteinprocrustes_packed and the workspace of @c gromovwassersteins_packed_workspace. */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
status_t gromovwassersteins_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                                   shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                                   matrix_span<typename value_type_::shapes_distance_t> results,
                                   tensor_span<f32_t, 4> rotations, std::span<byte_t> workspace,
                                   stream<vendor_> const &stream = {}) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    if (a.empty() || b.empty()) return status_t::success_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.host(), a.device(), b.host(), b.device(), results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), 0, a.size(),
                                            rotations.raw_values_data(), workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_gromovwassersteins_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_gromovwassersteins_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_gromovwassersteins_packed_f16_best);
    else static_assert(false, "nk_gromovwassersteins_packed has no kernel for this dtype");
}

/**
 *  @brief The workspace record of @c warpingprocrustes_packed between batches of up to
 *      @p row_points and @p column_points points.
 *  @param[in] row_points Most points in any row chain.
 *  @param[in] column_points Most points in any column chain.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_shapes_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> warpingprocrustes_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                            stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_warpingprocrustes_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_warpingprocrustes_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_warpingprocrustes_packed_workspace_f16_best);
    else static_assert(false, "nk_warpingprocrustes_packed_workspace has no kernel for this dtype");
}

/**
 *  @brief Warping-Procrustes distances between every chain of @p a and every chain of @p b, the
 *      best of the 4 proper axis flips, each refit 3 times over its warping path.
 *  @param[in] a The row packs, one per row chain.
 *  @param[in] b The column packs, one per column chain.
 *  @param[out] results One distance per pair in a row-major @b [rows,columns] matrix.
 *  @param[out] rotations An empty span or contiguous @b [rows,columns,3,3] rotations taking
 *      each column chain onto each row chain.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c warpingprocrustes_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
status_t warpingprocrustes_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                                  shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                                  matrix_span<typename value_type_::shapes_distance_t> results,
                                  tensor_span<f32_t, 4> rotations, std::span<byte_t> workspace,
                                  stream<vendor_> const &stream = {}) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    if (a.empty() || b.empty()) return status_t::success_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.host(), a.device(), b.host(), b.device(), results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), 0, a.size(),
                                            rotations.raw_values_data(), workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_warpingprocrustes_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_warpingprocrustes_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_warpingprocrustes_packed_f16_best);
    else static_assert(false, "nk_warpingprocrustes_packed has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SHAPES_HPP
