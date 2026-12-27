/**
 *  @file cpp/numkong/geospatial.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ wrappers for the geospatial kernels.
 *
 *  Every wrapper dispatches to the best kernel of the capabilities it is given.
 */
#ifndef NUMKONG_GEOSPATIAL_HPP
#define NUMKONG_GEOSPATIAL_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <memory>      // `std::allocator_traits`
#include <type_traits> // `std::conditional_t`, `std::is_same_v`

#include "numkong/geospatial.h" // `nk_sqeuclideans3d_i32_best`

#include "numkong/types.hpp"   // `f64_t`
#include "numkong/tensor.hpp"  // `matrix_span`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/**
 *  @brief Squared Euclidean distances between every row point and every column point in 3D.
 *  @param[in] a The row points, three interleaved coordinates each.
 *  @param[in] b The column points, three interleaved coordinates each.
 *  @param[out] results The [rows,columns] squares, exact @c u64_t ones for @c i32_t points
 *      and @c f64_t ones for @c f64_t points.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_numeric_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t sqeuclideans3d(matrix_view<value_type_> a, matrix_view<value_type_> b,
                        matrix_span<std::conditional_t<std::is_same_v<value_type_, i32_t>, u64_t, f64_t>> results,
                        stream<vendor_> const &stream = {}) noexcept {
    if (a.rank() != 2 || b.rank() != 2 || a.extent(1) != 3 || b.extent(1) != 3 || !a.is_contiguous() ||
        !b.is_contiguous() || !is_row_major(results) || results.extent(0) != a.extent(0) ||
        results.extent(1) != b.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&a, &b, &results, &stream](auto kernel) {
        return static_cast<status_t>(kernel(a.raw_values_data(), a.extent(0), b.raw_values_data(), b.extent(0),
                                            results.raw_values_data(), results.stride_bytes(0), stream.capabilities(),
                                            stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_sqeuclideans3d_i32_best);
    else if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_sqeuclideans3d_f64_best);
    else static_assert(false, "nk_sqeuclideans3d has no kernel for this dtype");
}

/** Point count of a Haversine or Vincenty pack. */
struct geospatial_packed_shape_t {
    nk_size_t points;
};

/** Grid rows and columns of a terrain pack. */
struct terrain_packed_shape_t {
    nk_size_t rows, columns;
};

/**
 *  @brief Returns the bytes a Haversine pack of @p points takes.
 *  @param[in] points Number of points in the pack.
 *  @param[in] stream The stream to pack on, the CPU's by default.
 */
template <nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> haversines_pack_size(std::size_t points, stream<vendor_> const &stream = {}) noexcept {
    nk_workspace_t workspace {};
    nk_status_t const status = nk_haversines_pack_size_f64_best(points, stream.capabilities(), &workspace);
    return {static_cast<std::size_t>(workspace.device.fastest_bytes), static_cast<status_t>(status)};
}

/**
 *  @brief Move-only point set packed as unit vectors on the mean sphere, for @c haversines_packed.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  @code{.cpp}
 *  nk::haversines_packed_matrix<> rows, columns;
 *  if (auto status = nk::haversines_pack(row_latitudes, row_longitudes, rows); nk::failed(status)) return status;
 *  if (auto status = nk::haversines_pack(column_latitudes, column_longitudes, columns); nk::failed(status)) return
 * status; nk::status_t status = nk::haversines_packed(rows, columns, metres.span());
 *  @endcode
 */
template <typename allocator_type_ = aligned_allocator<byte_t>>
class haversines_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> storage_;

    template <typename pack_allocator_type_, nk_capability_t vendor_>
        requires a_reachable_allocator_<pack_allocator_type_, vendor_>
    friend status_t haversines_pack(vector_view<f64_t>, vector_view<f64_t>,
                                    haversines_packed_matrix<pack_allocator_type_> &, stream<vendor_> const &) noexcept;

  public:
    using allocator_type = allocator_type_;
    haversines_packed_matrix() noexcept = default;
    explicit haversines_packed_matrix(allocator_type_ alloc) noexcept : storage_(byte_allocator_t(alloc)) {}
    haversines_packed_matrix(haversines_packed_matrix &&) noexcept = default;
    haversines_packed_matrix &operator=(haversines_packed_matrix &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return storage_.empty(); }

    /** Borrows the buffer in the allocator's address space for a raw kernel call. */
    void const *data() const noexcept { return storage_.data(); }

    /** Bytes occupied by the packed data, including headers and alignment padding. */
    std::size_t size_bytes() const noexcept { return storage_.size_bytes(); }

    /** Storage available to @c haversines_pack without moving the buffer. */
    std::size_t capacity_bytes() const noexcept { return storage_.capacity(); }

    /** Grows the buffer to at least @p bytes while preserving the current pack, which the host
     *  copies once all prior reads and writes finish. A failed allocation leaves it untouched. */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return storage_.reserve(bytes);
    }
};

/** Reads the point count from the header. An empty owner returns @c unexpected_dimensions_k.
 *  On a GPU this waits for @p stream. */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
expected<geospatial_packed_shape_t> haversines_packed_shape(haversines_packed_matrix<allocator_type_> const &packed,
                                                            stream<vendor_> const &stream = {}) noexcept {
    if (packed.empty()) return {{}, status_t::unexpected_dimensions_k};
    geospatial_packed_shape_t shape {};
    status_t const status = static_cast<status_t>(
        nk_haversines_packed_shape_f64_best(packed.data(), &shape.points, stream.capabilities(), stream.get()));
    return {shape, status};
}

/**
 *  @brief Packs points as unit vectors on the mean sphere, growing @p packed as needed.
 *  @param[in] latitudes The latitudes, in radians.
 *  @param[in] longitudes The corresponding longitudes, in radians.
 *  @param[out] packed The owner to fill; its storage grows to @c haversines_pack_size bytes.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k for strided or unequal runs; a failed kernel empties it.
 */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
status_t haversines_pack(vector_view<f64_t> latitudes, vector_view<f64_t> longitudes,
                         haversines_packed_matrix<allocator_type_> &packed,
                         stream<vendor_> const &stream = {}) noexcept {
    if (!latitudes.is_contiguous() || !longitudes.is_contiguous() || latitudes.size() != longitudes.size())
        return status_t::unexpected_dimensions_k;
    auto const [bytes, size_status] = haversines_pack_size(latitudes.size(), stream);
    if (failed(size_status)) return size_status;
    if (status_t const status = packed.storage_.resize_uninitialized(bytes, stream.get()); failed(status))
        return status;
    status_t const status = static_cast<status_t>(
        nk_haversines_pack_f64_best(latitudes.raw_values_data(), longitudes.raw_values_data(), latitudes.size(),
                                    packed.storage_.data(), stream.capabilities(), stream.get()));
    if (failed(status)) packed.storage_.clear();
    return status;
}

/**
 *  @brief Great-circle metres between every row and every column point of two Haversine packs.
 *  @param[in] a The row points' pack.
 *  @param[in] b The column points' pack.
 *  @param[out] results The row-major @b [rows,columns] distances, sized to the packed point counts.
 *      The CPU kernel checks both counts against the headers and a GPU launch trusts them.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <typename a_allocator_type_, typename b_allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<a_allocator_type_, vendor_> && a_reachable_allocator_<b_allocator_type_, vendor_>
status_t haversines_packed(haversines_packed_matrix<a_allocator_type_> const &a,
                           haversines_packed_matrix<b_allocator_type_> const &b, matrix_span<f64_t> results,
                           stream<vendor_> const &stream = {}) noexcept {
    if (a.empty() || b.empty() || !is_row_major(results)) return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(nk_haversines_packed_f64_best(a.data(), results.extent(0), b.data(), results.extent(1),
                                                               results.raw_values_data(), results.stride_bytes(0),
                                                               stream.capabilities(), stream.get()));
}

/** Returns the bytes a Vincenty pack of @p points takes, as @c haversines_pack_size does. */
template <nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> vincentys_pack_size(std::size_t points, stream<vendor_> const &stream = {}) noexcept {
    nk_workspace_t workspace {};
    nk_status_t const status = nk_vincentys_pack_size_f64_best(points, stream.capabilities(), &workspace);
    return {static_cast<std::size_t>(workspace.device.fastest_bytes), static_cast<status_t>(status)};
}

/**
 *  @brief Move-only point set packed as longitudes and the sines and cosines of reduced latitudes,
 *      for @c vincentys_packed.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  @code{.cpp}
 *  nk::vincentys_packed_matrix<> rows, columns;
 *  if (auto status = nk::vincentys_pack(row_latitudes, row_longitudes, rows); nk::failed(status)) return status;
 *  if (auto status = nk::vincentys_pack(column_latitudes, column_longitudes, columns); nk::failed(status)) return
 * status; nk::status_t status = nk::vincentys_packed(rows, columns, metres.span());
 *  @endcode
 */
template <typename allocator_type_ = aligned_allocator<byte_t>>
class vincentys_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> storage_;

    template <typename pack_allocator_type_, nk_capability_t vendor_>
        requires a_reachable_allocator_<pack_allocator_type_, vendor_>
    friend status_t vincentys_pack(vector_view<f64_t>, vector_view<f64_t>,
                                   vincentys_packed_matrix<pack_allocator_type_> &, stream<vendor_> const &) noexcept;

  public:
    using allocator_type = allocator_type_;
    vincentys_packed_matrix() noexcept = default;
    explicit vincentys_packed_matrix(allocator_type_ alloc) noexcept : storage_(byte_allocator_t(alloc)) {}
    vincentys_packed_matrix(vincentys_packed_matrix &&) noexcept = default;
    vincentys_packed_matrix &operator=(vincentys_packed_matrix &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return storage_.empty(); }

    /** Borrows the buffer in the allocator's address space for a raw kernel call. */
    void const *data() const noexcept { return storage_.data(); }

    /** Bytes occupied by the packed data, including headers and alignment padding. */
    std::size_t size_bytes() const noexcept { return storage_.size_bytes(); }

    /** Storage available to @c vincentys_pack without moving the buffer. */
    std::size_t capacity_bytes() const noexcept { return storage_.capacity(); }

    /** Grows the buffer to at least @p bytes while preserving the current pack, which the host
     *  copies once all prior reads and writes finish. A failed allocation leaves it untouched. */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return storage_.reserve(bytes);
    }
};

/** Reads the point count from the header. An empty owner returns @c unexpected_dimensions_k.
 *  On a GPU this waits for @p stream. */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
expected<geospatial_packed_shape_t> vincentys_packed_shape(vincentys_packed_matrix<allocator_type_> const &packed,
                                                           stream<vendor_> const &stream = {}) noexcept {
    if (packed.empty()) return {{}, status_t::unexpected_dimensions_k};
    geospatial_packed_shape_t shape {};
    status_t const status = static_cast<status_t>(
        nk_vincentys_packed_shape_f64_best(packed.data(), &shape.points, stream.capabilities(), stream.get()));
    return {shape, status};
}

/**
 *  @brief Packs points as their longitudes and the sines and cosines of their reduced latitudes,
 *      growing @p packed as needed.
 *  @param[in] latitudes The latitudes, in radians.
 *  @param[in] longitudes The corresponding longitudes, in radians.
 *  @param[out] packed The owner to fill; its storage grows to @c vincentys_pack_size bytes.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k for strided or unequal runs; a failed kernel empties it.
 */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
status_t vincentys_pack(vector_view<f64_t> latitudes, vector_view<f64_t> longitudes,
                        vincentys_packed_matrix<allocator_type_> &packed, stream<vendor_> const &stream = {}) noexcept {
    if (!latitudes.is_contiguous() || !longitudes.is_contiguous() || latitudes.size() != longitudes.size())
        return status_t::unexpected_dimensions_k;
    auto const [bytes, size_status] = vincentys_pack_size(latitudes.size(), stream);
    if (failed(size_status)) return size_status;
    if (status_t const status = packed.storage_.resize_uninitialized(bytes, stream.get()); failed(status))
        return status;
    status_t const status = static_cast<status_t>(
        nk_vincentys_pack_f64_best(latitudes.raw_values_data(), longitudes.raw_values_data(), latitudes.size(),
                                   packed.storage_.data(), stream.capabilities(), stream.get()));
    if (failed(status)) packed.storage_.clear();
    return status;
}

/**
 *  @brief WGS-84 geodesic metres between every row and every column point of two Vincenty packs.
 *  @param[in] a The row points' pack.
 *  @param[in] b The column points' pack.
 *  @param[out] results The row-major @b [rows,columns] distances, sized to the packed point counts.
 *      The CPU kernel checks both counts against the headers and a GPU launch trusts them.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <typename a_allocator_type_, typename b_allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<a_allocator_type_, vendor_> && a_reachable_allocator_<b_allocator_type_, vendor_>
status_t vincentys_packed(vincentys_packed_matrix<a_allocator_type_> const &a,
                          vincentys_packed_matrix<b_allocator_type_> const &b, matrix_span<f64_t> results,
                          stream<vendor_> const &stream = {}) noexcept {
    if (a.empty() || b.empty() || !is_row_major(results)) return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(nk_vincentys_packed_f64_best(a.data(), results.extent(0), b.data(), results.extent(1),
                                                              results.raw_values_data(), results.stride_bytes(0),
                                                              stream.capabilities(), stream.get()));
}

/**
 *  @brief Returns the bytes the terrain pack of a @p rows × @p columns grid takes.
 *  @param[in] rows Number of grid rows.
 *  @param[in] columns Number of grid columns.
 *  @param[in] stream The stream to pack on, the CPU's by default.
 */
template <nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> terrain_pack_size(std::size_t rows, std::size_t columns,
                                        stream<vendor_> const &stream = {}) noexcept {
    nk_workspace_t workspace {};
    nk_status_t const status = nk_terrain_pack_size_f32_best(rows, columns, stream.capabilities(), &workspace);
    return {static_cast<std::size_t>(workspace.device.fastest_bytes), static_cast<status_t>(status)};
}

/**
 *  @brief Move-only pyramid of block maxima over a north-up height grid, for
 *      @c terrain_heights_packed and @c clearances_packed.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  @code{.cpp}
 *  nk::terrain_packed_matrix<> terrain;
 *  if (auto status = nk::terrain_pack(heights, 30.0, 30.0, terrain); nk::failed(status)) return status;
 *  nk::status_t status = nk::terrain_heights_packed(heights, terrain, points, results);
 *  @endcode
 */
template <typename allocator_type_ = aligned_allocator<byte_t>>
class terrain_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> storage_;

    template <typename pack_allocator_type_, nk_capability_t vendor_>
        requires a_reachable_allocator_<pack_allocator_type_, vendor_>
    friend status_t terrain_pack(matrix_view<f32_t>, f64_t, f64_t, terrain_packed_matrix<pack_allocator_type_> &,
                                 stream<vendor_> const &) noexcept;

  public:
    using allocator_type = allocator_type_;
    terrain_packed_matrix() noexcept = default;
    explicit terrain_packed_matrix(allocator_type_ alloc) noexcept : storage_(byte_allocator_t(alloc)) {}
    terrain_packed_matrix(terrain_packed_matrix &&) noexcept = default;
    terrain_packed_matrix &operator=(terrain_packed_matrix &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return storage_.empty(); }

    /** Borrows the buffer in the allocator's address space for a raw kernel call. */
    void const *data() const noexcept { return storage_.data(); }

    /** Bytes occupied by the packed data, including headers and alignment padding. */
    std::size_t size_bytes() const noexcept { return storage_.size_bytes(); }

    /** Storage available to @c terrain_pack without moving the buffer. */
    std::size_t capacity_bytes() const noexcept { return storage_.capacity(); }

    /** Grows the buffer to at least @p bytes while preserving the current pack, which the host
     *  copies once all prior reads and writes finish. A failed allocation leaves it untouched. */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return storage_.reserve(bytes);
    }
};

/** Reads the grid rows and columns from the header. An empty owner returns
 *  @c unexpected_dimensions_k. On a GPU this waits for @p stream. */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
expected<terrain_packed_shape_t> terrain_packed_shape(terrain_packed_matrix<allocator_type_> const &packed,
                                                      stream<vendor_> const &stream = {}) noexcept {
    if (packed.empty()) return {{}, status_t::unexpected_dimensions_k};
    terrain_packed_shape_t shape {};
    status_t const status = static_cast<status_t>(nk_terrain_packed_shape_f32_best(
        packed.data(), &shape.rows, &shape.columns, stream.capabilities(), stream.get()));
    return {shape, status};
}

/**
 *  @brief Packs the maxima of every 2ᵏ × 2ᵏ block of a north-up grid, its shape and scale.
 *  @param[in] heights The north-up grid of heights in metres, with contiguous columns.
 *  @param[in] row_metres Metres between adjacent rows.
 *  @param[in] column_metres Metres between adjacent columns.
 *  @param[out] packed The owner to fill; its storage grows to @c terrain_pack_size bytes.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k for strided columns. A kernel failure leaves the owner empty.
 */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
status_t terrain_pack(matrix_view<f32_t> heights, f64_t row_metres, f64_t column_metres,
                      terrain_packed_matrix<allocator_type_> &packed, stream<vendor_> const &stream = {}) noexcept {
    if (!is_row_major(heights)) return status_t::unexpected_dimensions_k;
    auto const [bytes, size_status] = terrain_pack_size(heights.extent(0), heights.extent(1), stream);
    if (failed(size_status)) return size_status;
    if (status_t const status = packed.storage_.resize_uninitialized(bytes, stream.get()); failed(status))
        return status;
    status_t const status = static_cast<status_t>(nk_terrain_pack_f32_best(
        heights.raw_values_data(), heights.extent(0), heights.extent(1), heights.stride_bytes(0), row_metres.raw_,
        column_metres.raw_, packed.storage_.data(), stream.capabilities(), stream.get()));
    if (failed(status)) packed.storage_.clear();
    return status;
}

/** Bilinear terrain heights under interleaved [column, row] points, NaN off the grid.
 *  Supply the original grid. The kernel reads the shape and row stride from @p packed
 *  without comparing them to @p heights. */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
status_t terrain_heights_packed(matrix_view<f32_t> heights, terrain_packed_matrix<allocator_type_> const &packed,
                                matrix_view<f32_t> points, vector_span<f32_t> results,
                                stream<vendor_> const &stream = {}) noexcept {
    if (packed.empty() || !is_row_major(heights) || points.rank() != 2 || points.extent(1) != 2 ||
        !points.is_contiguous() || !results.is_contiguous() || results.size() != points.extent(0))
        return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(nk_terrain_heights_packed_f32_best(
        heights.raw_values_data(), packed.data(), points.raw_values_data(), points.extent(0), results.raw_values_data(),
        stream.capabilities(), stream.get()));
}

/** Clearances in metres from every row viewpoint to every column target over the original grid.
 *  Both point sets hold [column, row, height] triples. Optional views supply four limits per
 *  viewpoint as @c nk_clearances_packed_f32_best defines them. The kernel trusts the grid shape
 *  and row stride in @p packed without comparing them to @p heights. */
template <typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
status_t clearances_packed(matrix_view<f32_t> heights, terrain_packed_matrix<allocator_type_> const &packed,
                           matrix_view<f32_t> viewpoints, matrix_view<f32_t> views, matrix_view<f32_t> targets,
                           f64_t refraction, matrix_span<f32_t> results, stream<vendor_> const &stream = {}) noexcept {
    if (packed.empty() || !is_row_major(heights) || viewpoints.rank() != 2 || viewpoints.extent(1) != 3 ||
        !viewpoints.is_contiguous() || targets.rank() != 2 || targets.extent(1) != 3 || !targets.is_contiguous() ||
        (views.rank() && (views.rank() != 2 || views.extent(0) != viewpoints.extent(0) || views.extent(1) != 4 ||
                          !views.is_contiguous())) ||
        !is_row_major(results) || results.extent(0) != viewpoints.extent(0) || results.extent(1) != targets.extent(0))
        return status_t::unexpected_dimensions_k;
    return static_cast<status_t>(nk_clearances_packed_f32_best(
        heights.raw_values_data(), packed.data(), viewpoints.raw_values_data(), views.raw_values_data(),
        viewpoints.extent(0), targets.raw_values_data(), targets.extent(0), refraction.raw_, results.raw_values_data(),
        results.stride_bytes(0), stream.capabilities(), stream.get()));
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_GEOSPATIAL_HPP
