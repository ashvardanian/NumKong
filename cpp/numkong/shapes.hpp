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
 *  nk::shapes_packed_matrix<nk::f32_t> packs;
 *  if (auto status = nk::shapes_pack(points, {offsets, 3u}, packs); nk::failed(status)) return status;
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

#include "numkong/shapes.h"    // `nk_shapes_pack_size_f64_best`
#include "numkong/vector.hpp"  // `vector`
#include "numkong/tensor.hpp"  // `matrix_span`, `tensor_span`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

/**
 *  @brief Returns the bytes a pack of @p points takes.
 *  @param[in] points Number of points in the cloud.
 *  @param[in] capabilities Capabilities to pick from.
 *  @tparam value_type_ The point type, @c f64_t, @c f32_t or @c f16_t.
 */
template <a_shapes_dtype value_type_>
expected<std::size_t> shapes_pack_size(std::size_t points,
                                       nk_capability_t capabilities = default_capabilities()) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(points, capabilities, &workspace));
        return expected<std::size_t> {static_cast<std::size_t>(workspace.device.fastest_bytes), status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_pack_size_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_pack_size_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_pack_size_f16_best);
    else static_assert(false, "nk_shapes_pack_size has no kernel for this dtype");
}

/** A cloud's point count, centroid, principal-axis quaternion, normalization scale,
 *  three second-moment eigenvalues and largest radius, copied from its pack. */
template <typename distance_type_>
struct shapes_packed_header {
    std::size_t points;
    distance_type_ centroid[3], frame[4], scale, spreads[3], max_radius;
};

/**
 *  @brief Move-only set of packed point clouds for many-to-many shape distances.
 *  @tparam value_type_ The point type, @c f64_t, @c f32_t or @c f16_t.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  The pointer table comes first, followed by one pack per cloud, each starting on an
 *  @c nk_default_alignment_k boundary. The table length is the number of clouds. Each
 *  pack stores its own point count and frame, so clouds need not have equal lengths.
 *  Pass @c data() directly to the C kernels. Both the table and its entries borrow the
 *  same allocation, which must outlive every queued consumer.
 *
 *  Growing the storage invalidates all pointers, so @c shapes_pack rebuilds the table on
 *  every call. Wait for all consumers before repacking the owner.
 *
 *  Packing builds the table on the host and requires an allocator aligned to
 *  @c nk_default_alignment_k. For device kernels choose storage accessible to both host
 *  and device so the host can still inspect the immutable headers.
 */
template <a_shapes_dtype value_type_, typename allocator_type_ = aligned_allocator<byte_t>>
class shapes_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> storage_;

    template <a_shapes_dtype pack_value_type_, typename pack_allocator_type_>
    friend status_t shapes_pack(matrix_view<pack_value_type_>, vector_view<std::uint32_t>,
                                shapes_packed_matrix<pack_value_type_, pack_allocator_type_> &, nk_capability_t,
                                nk_stream_t) noexcept;

    template <a_shapes_dtype pack_value_type_, typename pack_allocator_type_>
    friend status_t shapes_pack_normalized(matrix_view<pack_value_type_>, vector_view<std::uint32_t>,
                                           shapes_packed_matrix<pack_value_type_, pack_allocator_type_> &,
                                           nk_capability_t, nk_stream_t) noexcept;

  public:
    using value_type = value_type_;

    /** Allocator of the pointer table and cloud packs, for uses-allocator construction. */
    using allocator_type = allocator_type_;
    using distance_t = typename value_type_::shapes_distance_t;

    shapes_packed_matrix() noexcept = default;
    explicit shapes_packed_matrix(allocator_type_ alloc) noexcept : storage_(byte_allocator_t(alloc)) {}
    shapes_packed_matrix(shapes_packed_matrix &&) noexcept = default;
    shapes_packed_matrix &operator=(shapes_packed_matrix &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return storage_.empty(); }

    /** Borrows the pack pointer table in the allocator's address space for a raw kernel call. */
    void const *const *data() const noexcept { return reinterpret_cast<void const *const *>(storage_.data()); }

    /** Number of clouds in the table. */
    std::size_t size() const noexcept { return storage_.size() / sizeof(void const *); }

    /** Borrows the pack at @p index, which must be less than @c size(). */
    void const *operator[](std::size_t index) const noexcept { return *(data() + index); }

    /** The allocator for packing a replacement in the same memory. */
    allocator_type get_allocator() const noexcept { return allocator_type(storage_.get_allocator()); }

    /** Largest point count for sizing the transport workspaces, or zero for an empty batch.
     *  Scans the immutable host-readable headers and propagates the first read failure. */
    expected<std::size_t> largest_cloud_points(nk_capability_t capabilities = default_capabilities()) const noexcept {
        nk_capability_t const host = (capabilities & nk_cap_gpus_k) ? default_capabilities() : capabilities;
        std::size_t largest = 0;
        for (std::size_t index = 0; index != size(); ++index) {
            auto const [cloud, status] = shapes_packed_shape(*this, index, host);
            if (failed(status)) return {0, status};
            largest = max_of(largest, cloud.points);
        }
        return {largest, status_t::success_k};
    }
};

/**
 *  @brief Reads one cloud's points and constants, waiting on its stream on a GPU.
 *  @param[in] packed The owner of the packs.
 *  @param[in] index The cloud, less than @c packed.size(), or @c unexpected_dimensions_k.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *
 *  The frame is the unit quaternion (x, y, z, w) of 𝑄, and the scale is what the rotated
 *  inputs were divided by: their RMS distance from the centroid, or 1.
 */
template <a_shapes_dtype value_type_, typename allocator_type_>
expected<shapes_packed_header<typename value_type_::shapes_distance_t>> shapes_packed_shape(
    shapes_packed_matrix<value_type_, allocator_type_> const &packed, std::size_t index,
    nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    using distance_t = typename value_type_::shapes_distance_t;
    if (index >= packed.size()) return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&](auto kernel) {
        auto const raw = [](distance_t *values) noexcept {
            return reinterpret_cast<typename distance_t::raw_t *>(values);
        };
        shapes_packed_header<distance_t> result {};
        nk_size_t points = 0;
        status_t const status = static_cast<status_t>(kernel(packed[index], &points, raw(result.centroid),
                                                             raw(result.frame), raw(&result.scale), raw(result.spreads),
                                                             raw(&result.max_radius), capabilities, stream));
        result.points = static_cast<std::size_t>(points);
        return expected<shapes_packed_header<distance_t>> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_packed_shape_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_packed_shape_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_packed_shape_f16_best);
    else static_assert(false, "nk_shapes_packed_shape has no kernel for this dtype");
}

/**
 *  @brief Restores one packed cloud as x = scale × 𝑄ᵀ × x′ + centroid, rounded once.
 *  @param[in] packed The owner of the packs, plain or normalized.
 *  @param[in] index The cloud to restore, less than @c packed.size().
 *  @param[out] points A contiguous @b [points,3] matrix with as many rows as the pack holds points.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *
 *  An absolute pack returns its inputs within one storage rounding, and a normalized pack its
 *  cloud at the original scale. The header supplies the exact number of required rows before
 *  the kernel writes any values.
 */
template <a_shapes_dtype value_type_, typename allocator_type_>
status_t shapes_unpack(shapes_packed_matrix<value_type_, allocator_type_> const &packed, std::size_t index,
                       matrix_span<value_type_> points, nk_capability_t capabilities = default_capabilities(),
                       nk_stream_t stream = nullptr) noexcept {
    auto const [shape, status] = shapes_packed_shape(packed, index, capabilities, stream);
    if (failed(status)) return status;
    if (points.rank() != 2 || points.extent(0) != shape.points || points.extent(1) != 3 || !points.is_contiguous())
        return status_t::unexpected_dimensions_k;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(packed[index], points.raw_values_data(), capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_unpack_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_unpack_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_unpack_f16_best);
    else static_assert(false, "nk_shapes_unpack has no kernel for this dtype");
}

/** Total bytes for one aligned pointer table and the aligned packs of the clouds @p offsets
 *  bound, cloud @c i spanning points <tt>offsets[i]</tt> up to <tt>offsets[i + 1]</tt>. */
template <a_shapes_dtype value_type_>
expected<std::size_t> shapes_pack_size(vector_view<std::uint32_t> offsets,
                                       nk_capability_t capabilities = default_capabilities()) noexcept {
    constexpr std::size_t padding = nk_default_alignment_k - 1;
    constexpr std::size_t largest = (std::numeric_limits<std::size_t>::max)() - padding;
    if (offsets.empty()) return {0, status_t::unexpected_dimensions_k};
    std::size_t const clouds = offsets.size() - 1;
    if (clouds > largest / sizeof(void const *)) return {0, status_t::unexpected_dimensions_k};
    std::size_t const table_bytes = nk_size_round_up_to_multiple_(clouds * sizeof(void const *),
                                                                  nk_default_alignment_k);
    std::size_t total = table_bytes;
    for (std::size_t index = 0; index != clouds; ++index) {
        if (offsets[index + 1] < offsets[index]) return {0, status_t::unexpected_dimensions_k};
        auto const [bytes, size_status] = shapes_pack_size<value_type_>(offsets[index + 1] - offsets[index],
                                                                        capabilities);
        if (failed(size_status)) return {0, size_status};
        if (total > largest || bytes > largest - total) return {0, status_t::unexpected_dimensions_k};
        total += nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k);
    }
    return {total, status_t::success_k};
}

/**
 *  @brief Packs every cloud of @p points, as @p offsets bounds them, into one owner.
 *  @param[in] points A contiguous @b [points,3] matrix of every cloud's points back to back.
 *  @param[in] offsets Nondecreasing first rows of each cloud from 0, one more than the cloud
 *      count, ending at the number of rows of @p points.
 *  @param[out] packed An aligned host-readable owner, grown to @c shapes_pack_size bytes as needed.
 *  @param[in] capabilities Capabilities to pack for, which every consumer of the pack uses too.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *
 *  Each cloud is centered, rotated onto its principal axes, and keeps its constants. The packs
 *  follow input order, and the source clouds may be released after packing. A failed allocation
 *  preserves the previous table. A kernel failure leaves the owner empty but retaining its storage.
 *
 *  @par Statuses:
 *  - @c unexpected_dimensions_k Strided or non-triple @p points, malformed @p offsets or an
 *    overflowing block size.
 *  - The first failure of @c shapes_pack_size or the pack kernel.
 */
template <a_shapes_dtype value_type_, typename allocator_type_>
status_t shapes_pack(matrix_view<value_type_> points, vector_view<std::uint32_t> offsets,
                     shapes_packed_matrix<value_type_, allocator_type_> &packed,
                     nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    if (points.rank() != 2 || points.extent(1) != 3 || !points.is_contiguous() || offsets.empty() || offsets[0] != 0 ||
        offsets[offsets.size() - 1] != points.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const [total, size_status] = shapes_pack_size<value_type_>(offsets, capabilities);
    if (failed(size_status)) return size_status;
    std::size_t const clouds = offsets.size() - 1;
    if (status_t const status = packed.storage_.reserve(total); failed(status)) return status;
    if (status_t const status = packed.storage_.resize(clouds * sizeof(void const *)); failed(status)) return status;
    auto const call = [&](auto kernel) {
        void const **table = reinterpret_cast<void const **>(packed.storage_.data());
        std::size_t offset = nk_size_round_up_to_multiple_(clouds * sizeof(void const *), nk_default_alignment_k);
        for (std::size_t index = 0; index != clouds; ++index) {
            std::size_t const count = offsets[index + 1] - offsets[index];
            auto const [bytes, point_status] = shapes_pack_size<value_type_>(count, capabilities);
            if (failed(point_status)) {
                packed.storage_.clear();
                return point_status;
            }
            byte_t *cloud_pack = packed.storage_.data() + offset;
            status_t const status = static_cast<status_t>(
                kernel(points.raw_values_data() + static_cast<std::size_t>(offsets[index]) * 3, count, cloud_pack,
                       capabilities, stream));
            if (failed(status)) {
                packed.storage_.clear();
                return status;
            }
            table[index] = cloud_pack;
            offset += nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k);
        }
        return status_t::success_k;
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_pack_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_pack_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_pack_f16_best);
    else static_assert(false, "nk_shapes_pack has no kernel for this dtype");
}

/**
 *  @brief Packs clouds like @c shapes_pack, each divided by its RMS distance from the centroid.
 *
 *  The pack keeps that RMS distance as its scale, or 1 when the cloud has no spread.
 */
template <a_shapes_dtype value_type_, typename allocator_type_>
status_t shapes_pack_normalized(matrix_view<value_type_> points, vector_view<std::uint32_t> offsets,
                                shapes_packed_matrix<value_type_, allocator_type_> &packed,
                                nk_capability_t capabilities = default_capabilities(),
                                nk_stream_t stream = nullptr) noexcept {
    if (points.rank() != 2 || points.extent(1) != 3 || !points.is_contiguous() || offsets.empty() || offsets[0] != 0 ||
        offsets[offsets.size() - 1] != points.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const [total, size_status] = shapes_pack_size<value_type_>(offsets, capabilities);
    if (failed(size_status)) return size_status;
    std::size_t const clouds = offsets.size() - 1;
    if (status_t const status = packed.storage_.reserve(total); failed(status)) return status;
    if (status_t const status = packed.storage_.resize(clouds * sizeof(void const *)); failed(status)) return status;
    auto const call = [&](auto kernel) {
        void const **table = reinterpret_cast<void const **>(packed.storage_.data());
        std::size_t offset = nk_size_round_up_to_multiple_(clouds * sizeof(void const *), nk_default_alignment_k);
        for (std::size_t index = 0; index != clouds; ++index) {
            std::size_t const count = offsets[index + 1] - offsets[index];
            auto const [bytes, point_status] = shapes_pack_size<value_type_>(count, capabilities);
            if (failed(point_status)) {
                packed.storage_.clear();
                return point_status;
            }
            byte_t *cloud_pack = packed.storage_.data() + offset;
            status_t const status = static_cast<status_t>(
                kernel(points.raw_values_data() + static_cast<std::size_t>(offsets[index]) * 3, count, cloud_pack,
                       capabilities, stream));
            if (failed(status)) {
                packed.storage_.clear();
                return status;
            }
            table[index] = cloud_pack;
            offset += nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k);
        }
        return status_t::success_k;
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_shapes_pack_normalized_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_shapes_pack_normalized_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_shapes_pack_normalized_f16_best);
    else static_assert(false, "nk_shapes_pack_normalized has no kernel for this dtype");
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *
 *  @par Statuses:
 *  - @c misaligned_k
 *  - @c unexpected_dimensions_k The packs differ in points.
 *  - @c missing_kernel_k
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_>
status_t rmsds_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                      shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                      matrix_span<typename value_type_::shapes_distance_t> results,
                      nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results)) return status_t::unexpected_dimensions_k;
    auto const [row_points, row_status] = a.largest_cloud_points(capabilities);
    if (failed(row_status)) return row_status;
    auto const [column_points, column_status] = b.largest_cloud_points(capabilities);
    if (failed(column_status)) return column_status;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.data(), a.size(), b.data(), b.size(), row_points, column_points,
                                            results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)), capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_>
status_t hausdorffs_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                           shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                           matrix_span<typename value_type_::shapes_distance_t> results,
                           tensor_span<f32_t, 4> rotations, typename value_type_::shapes_distance_t limit,
                           nk_capability_t capabilities = default_capabilities(),
                           nk_stream_t stream = nullptr) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    auto const [row_points, row_status] = a.largest_cloud_points(capabilities);
    if (failed(row_status)) return row_status;
    auto const [column_points, column_status] = b.largest_cloud_points(capabilities);
    if (failed(column_status)) return column_status;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(kernel(a.data(), a.size(), b.data(), b.size(), row_points, column_points,
                                            results.raw_values_data(),
                                            static_cast<std::size_t>(results.stride_bytes(0)),
                                            rotations.raw_values_data(), &limit.raw_, capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_>
status_t chamfers_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                         shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                         matrix_span<typename value_type_::shapes_distance_t> results, tensor_span<f32_t, 4> rotations,
                         typename value_type_::shapes_distance_t limit, std::span<byte_t> workspace,
                         nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    auto const [row_points, row_status] = a.largest_cloud_points(capabilities);
    if (failed(row_status)) return row_status;
    auto const [column_points, column_status] = b.largest_cloud_points(capabilities);
    if (failed(column_status)) return column_status;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(
            kernel(a.data(), a.size(), b.data(), b.size(), row_points, column_points, results.raw_values_data(),
                   static_cast<std::size_t>(results.stride_bytes(0)), rotations.raw_values_data(), &limit.raw_,
                   workspace.data(), workspace.size(), capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <a_shapes_dtype value_type_>
expected<nk_workspace_t> chamfers_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                   nk_capability_t capabilities = default_capabilities(),
                                                   nk_stream_t stream = nullptr) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <a_shapes_dtype value_type_>
expected<nk_workspace_t> wassersteinprocrustes_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                                nk_capability_t capabilities = default_capabilities(),
                                                                nk_stream_t stream = nullptr) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *
 *  The other parameters match @c chamfers_packed.
 *
 *  @par Statuses:
 *  - @c misaligned_k
 *  - @c unexpected_dimensions_k A short workspace.
 *  - @c missing_kernel_k
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_>
status_t wassersteinprocrustes_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                                      shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                                      matrix_span<typename value_type_::shapes_distance_t> results,
                                      tensor_span<f32_t, 4> rotations, std::span<byte_t> workspace,
                                      nk_capability_t capabilities = default_capabilities(),
                                      nk_stream_t stream = nullptr) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    auto const [row_points, row_status] = a.largest_cloud_points(capabilities);
    if (failed(row_status)) return row_status;
    auto const [column_points, column_status] = b.largest_cloud_points(capabilities);
    if (failed(column_status)) return column_status;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(
            kernel(a.data(), a.size(), b.data(), b.size(), row_points, column_points, results.raw_values_data(),
                   static_cast<std::size_t>(results.stride_bytes(0)), rotations.raw_values_data(), workspace.data(),
                   workspace.size(), capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_wassersteinprocrustes_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_wassersteinprocrustes_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_wassersteinprocrustes_packed_f16_best);
    else static_assert(false, "nk_wassersteinprocrustes_packed has no kernel for this dtype");
}

/** The scratch @c gromovwassersteins_packed accepts, queried like the Procrustes workspace. */
template <a_shapes_dtype value_type_>
expected<nk_workspace_t> gromovwassersteins_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                             nk_capability_t capabilities = default_capabilities(),
                                                             nk_stream_t stream = nullptr) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, capabilities, stream));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_gromovwassersteins_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_gromovwassersteins_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_gromovwassersteins_packed_workspace_f16_best);
    else static_assert(false, "nk_gromovwassersteins_packed_workspace has no kernel for this dtype");
}

/** Gromov-Wasserstein distances between every row and column pack, with the parameters of
 *  @c wassersteinprocrustes_packed and the workspace of @c gromovwassersteins_packed_workspace. */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_>
status_t gromovwassersteins_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                                   shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                                   matrix_span<typename value_type_::shapes_distance_t> results,
                                   tensor_span<f32_t, 4> rotations, std::span<byte_t> workspace,
                                   nk_capability_t capabilities = default_capabilities(),
                                   nk_stream_t stream = nullptr) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    auto const [row_points, row_status] = a.largest_cloud_points(capabilities);
    if (failed(row_status)) return row_status;
    auto const [column_points, column_status] = b.largest_cloud_points(capabilities);
    if (failed(column_status)) return column_status;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(
            kernel(a.data(), a.size(), b.data(), b.size(), row_points, column_points, results.raw_values_data(),
                   static_cast<std::size_t>(results.stride_bytes(0)), rotations.raw_values_data(), workspace.data(),
                   workspace.size(), capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <a_shapes_dtype value_type_>
expected<nk_workspace_t> warpingprocrustes_packed_workspace(std::size_t row_points, std::size_t column_points,
                                                            nk_capability_t capabilities = default_capabilities(),
                                                            nk_stream_t stream = nullptr) noexcept {
    auto const call = [&](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(row_points, column_points, &workspace, capabilities, stream));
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
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <a_shapes_dtype value_type_, typename a_allocator_type_, typename b_allocator_type_>
status_t warpingprocrustes_packed(shapes_packed_matrix<value_type_, a_allocator_type_> const &a,
                                  shapes_packed_matrix<value_type_, b_allocator_type_> const &b,
                                  matrix_span<typename value_type_::shapes_distance_t> results,
                                  tensor_span<f32_t, 4> rotations, std::span<byte_t> workspace,
                                  nk_capability_t capabilities = default_capabilities(),
                                  nk_stream_t stream = nullptr) noexcept {
    if (!shape_outputs_supported_(a.size(), b.size(), results, rotations)) return status_t::unexpected_dimensions_k;
    auto const [row_points, row_status] = a.largest_cloud_points(capabilities);
    if (failed(row_status)) return row_status;
    auto const [column_points, column_status] = b.largest_cloud_points(capabilities);
    if (failed(column_status)) return column_status;
    auto const call = [&](auto kernel) {
        return static_cast<status_t>(
            kernel(a.data(), a.size(), b.data(), b.size(), row_points, column_points, results.raw_values_data(),
                   static_cast<std::size_t>(results.stride_bytes(0)), rotations.raw_values_data(), workspace.data(),
                   workspace.size(), capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_warpingprocrustes_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_warpingprocrustes_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_warpingprocrustes_packed_f16_best);
    else static_assert(false, "nk_warpingprocrustes_packed has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SHAPES_HPP
