/**
 *  @file cpp/numkong/maxsim.hpp
 *  @author Ash Vardanian
 *  @date February 28, 2026
 *  @brief C++ bindings for multi-target MaxSim, ColBERT late-interaction kernels.
 */
#ifndef NUMKONG_MAXSIM_HPP
#define NUMKONG_MAXSIM_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <type_traits> // `std::is_same_v`
#include <utility>     // `std::move`

#include "numkong/maxsim.h"    // `nk_maxsim_pack_size_bf16_best`
#include "numkong/devices.hpp" // `stream`
#include "numkong/tensor.hpp"  // `matrix_view`

namespace ashvardanian::numkong {

/**
 *  @brief Estimates the memory requirements for a maxsim packed vector set.
 *  @param[in] vector_count Number of vectors to pack.
 *  @param[in] depth Number of dimensions per vector.
 *  @param[in] stream The stream to pack on, the CPU's by default.
 *  @return Size in bytes of a @c maxsim_packed_matrix packed with the same @p stream.
 *
 *  @tparam value_type_ The input type, @c bf16_t, @c f32_t or @c f16_t.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> maxsim_pack_size(std::size_t vector_count, std::size_t depth,
                                       stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(vector_count, depth, &workspace, stream.capabilities()));
        return expected<std::size_t> {static_cast<std::size_t>(workspace.device.fastest_bytes), status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_maxsim_pack_size_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_maxsim_pack_size_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_maxsim_pack_size_f16_best);
    else static_assert(false, "nk_maxsim_pack_size has no kernel for this dtype");
}

/** Vector count and depth of a MaxSim pack. */
struct maxsim_packed_shape_t {
    nk_size_t vectors, depth;
};

/** Selects the kernel of @c maxsim_packed_matrix::assign for the dtype to fill @p packed. */
template <a_dtype value_type_, typename allocator_type_, a_readable_tensor_of<value_type_> matrix_type_>
status_t maxsim_pack_(packed_matrix_<allocator_type_> &packed, matrix_type_ const &vectors) noexcept {
    if (vectors.rank() != 2 || vectors.stride_bytes(1) != sizeof(value_type_) || vectors.stride_bytes(0) < 0)
        return status_t::unexpected_dimensions_k;
    auto const stream = allocator_stream_(packed.get_allocator());
    auto const [bytes, size_status] = maxsim_pack_size<value_type_>(vectors.extent(0), vectors.extent(1), stream);
    if (failed(size_status)) return size_status;
    auto const call = [&packed, &vectors, bytes, &stream](auto kernel) {
        return packed.repack_(bytes, stream.get(), [&](byte_t *target) {
            return kernel(vectors.raw_values_data(), vectors.extent(0), vectors.extent(1), vectors.stride_bytes(0),
                          target, stream.capabilities(), stream.get());
        });
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_maxsim_pack_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_maxsim_pack_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_maxsim_pack_f16_best);
    else static_assert(false, "nk_maxsim_pack has no kernel for this dtype");
}

/**
 *  @brief Move-only vector set for MaxSim late interaction.
 *  @tparam value_type_ The input type, @c bf16_t, @c f32_t or @c f16_t.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  Pack queries and documents independently with the same depth and capabilities. The two sets
 *  may have different counts and allocators. Each buffer holds its own header, quantized i8
 *  rows, metadata and original vectors. Screening chooses candidates by cosine and refinement
 *  uses their original values to compute Σᵢ minⱼ angular(qᵢ, dⱼ).
 *
 *  @code{.cpp}
 *  auto [queries, queries_status] = nk::maxsim_packed_matrix<nk::f32_t>::make(q);
 *  if (nk::failed(queries_status)) return queries_status;
 *  auto [documents, documents_status] = nk::maxsim_packed_matrix<nk::f32_t>::make(d);
 *  if (nk::failed(documents_status)) return documents_status;
 *  auto [distance, status] = nk::maxsim_packed(queries, documents);
 *  @endcode
 */
template <a_dtype value_type_, typename allocator_type_ = heap_allocator<byte_t>>
class maxsim_packed_matrix {
    packed_matrix_<allocator_type_> packed_;

  public:
    using value_type = value_type_;
    using allocator_type = allocator_type_;

    maxsim_packed_matrix() noexcept = default;
    explicit maxsim_packed_matrix(allocator_type_ allocator) noexcept : packed_(allocator) {}

    /** @copydoc packed_matrix_::empty */
    bool empty() const noexcept { return packed_.empty(); }
    /** @copydoc packed_matrix_::data */
    void const *data() const noexcept nk_lifetime_bound_ { return packed_.data(); }
    /** @copydoc packed_matrix_::get_allocator */
    allocator_type get_allocator() const noexcept { return packed_.get_allocator(); }
    /** @copydoc packed_matrix_::size_bytes */
    std::size_t size_bytes() const noexcept { return packed_.size_bytes(); }
    /** @copydoc packed_matrix_::capacity_bytes */
    std::size_t capacity_bytes() const noexcept { return packed_.capacity_bytes(); }
    /** @copydoc packed_matrix_::reserve */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return packed_.reserve(bytes);
    }

    /** Packs @p vectors into a new pack over @p allocator, as @c assign does. */
    static expected<maxsim_packed_matrix> make(a_readable_tensor_of<value_type_> auto const &vectors,
                                               allocator_type_ allocator = {}) noexcept {
        maxsim_packed_matrix made(allocator);
        status_t const status = made.assign(vectors);
        return {std::move(made), status};
    }

    /**
     *  @brief Packs one query or document matrix for @c maxsim_packed, growing the buffer to
     *      @c maxsim_pack_size bytes.
     *  @param[in] vectors A row-major @b [vector_count,depth] matrix with contiguous values
     *      in each row. Packing fuses no transposition, so depth-major vectors need a
     *      transposing pass first.
     *
     *  The pack is laid out for the allocator's stream and packed on it, so @c maxsim_packed takes
     *  that stream or another with the same capabilities. Finish outstanding reads before
     *  repacking. The storage is independent of @p vectors once packing completes. A kernel failure
     *  leaves the owner empty and ready for retry.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A rank other than two, strided values or a negative row stride.
     *  - The first failure of @c maxsim_pack_size, the allocation or the pack kernel.
     */
    status_t assign(a_readable_tensor_of<value_type_> auto const &vectors) noexcept {
        return maxsim_pack_<value_type_>(packed_, vectors);
    }
};

/** Reads the vector count and depth from the header. An empty owner returns
 *  @c unexpected_dimensions_k. On a GPU this waits for the allocator's stream. */
template <a_dtype value_type_, typename allocator_type_>
expected<maxsim_packed_shape_t> maxsim_packed_shape(
    maxsim_packed_matrix<value_type_, allocator_type_> const &packed) noexcept {
    if (packed.empty()) return {{}, status_t::unexpected_dimensions_k};
    auto const stream = allocator_stream_(packed.get_allocator());
    auto const call = [&packed, &stream](auto kernel) {
        maxsim_packed_shape_t shape {};
        status_t const status = static_cast<status_t>(
            kernel(packed.data(), &shape.vectors, &shape.depth, stream.capabilities(), stream.get()));
        return expected<maxsim_packed_shape_t> {shape, status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_maxsim_packed_shape_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_maxsim_packed_shape_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_maxsim_packed_shape_f16_best);
    else static_assert(false, "nk_maxsim_packed_shape has no kernel for this dtype");
}

/**
 *  @brief MaxSim late interaction on vectors packed with the same capabilities:
 *      Σᵢ minⱼ angular(qᵢ, dⱼ).
 *  @param[in] query_packed Query vectors in a @c maxsim_packed_matrix.
 *  @param[in] document_packed Document vectors in a @c maxsim_packed_matrix.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The sum of per-query minimum angular distances; @c unexpected_dimensions_k for an empty
 *      pack, @c missing_kernel_k for a pack of other capabilities than those of @p stream, and the
 *      kernel's status for mismatched depths.
 */
template <a_dtype value_type_, typename query_allocator_type_, typename document_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<query_allocator_type_>() &&
             vendor_ == allocator_vendor_<document_allocator_type_>())
expected<typename value_type_::maxsim_output_t> maxsim_packed(
    maxsim_packed_matrix<value_type_, query_allocator_type_> const &query_packed,
    maxsim_packed_matrix<value_type_, document_allocator_type_> const &document_packed,
    stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename value_type_::maxsim_output_t;
    if (query_packed.empty() || document_packed.empty()) return {result_t {}, status_t::unexpected_dimensions_k};
    if (stream.capabilities() != allocator_stream_(query_packed.get_allocator()).capabilities() ||
        stream.capabilities() != allocator_stream_(document_packed.get_allocator()).capabilities())
        return {result_t {}, status_t::missing_kernel_k};
    auto const call = [&query_packed, &document_packed, &stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(
            kernel(query_packed.data(), document_packed.data(), &result.raw_, stream.capabilities(), stream.get()));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_maxsim_packed_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_maxsim_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_maxsim_packed_f16_best);
    else static_assert(false, "nk_maxsim_packed has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_MAXSIM_HPP
