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

#include "numkong/maxsim.h"    // `nk_maxsim_pack_size_bf16_best`
#include "numkong/devices.hpp" // `stream`
#include "numkong/tensor.hpp"  // `matrix_view`

namespace ashvardanian::numkong {

/**
 *  @brief Estimates the memory requirements for a maxsim packed vector set.
 *  @param[in] vector_count Number of vectors to pack.
 *  @param[in] depth Number of dimensions per vector.
 *  @param[in] stream The stream to pack on, the CPU's by default.
 *  @return Size in bytes of the pack @c maxsim_pack writes with the same @p stream.
 *
 *  @tparam value_type_ The input type, @c bf16_t, @c f32_t or @c f16_t.
 */
template <a_numeric_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> maxsim_pack_size(std::size_t vector_count, std::size_t depth,
                                       stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(vector_count, depth, stream.capabilities(), &workspace));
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
 *  nk::maxsim_packed_matrix<nk::f32_t> queries, documents;
 *  if (auto status = nk::maxsim_pack(q, queries); nk::failed(status)) return status;
 *  if (auto status = nk::maxsim_pack(d, documents); nk::failed(status)) return status;
 *  auto [distance, status] = nk::maxsim(queries, documents);
 *  @endcode
 */
template <a_numeric_dtype value_type_, typename allocator_type_ = aligned_allocator<byte_t>>
class maxsim_packed_matrix {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> storage_;

    template <a_numeric_dtype pack_value_type_, typename pack_allocator_type_,
              a_const_matrix_of<pack_value_type_> matrix_type_, nk_capability_t vendor_>
        requires a_reachable_allocator_<pack_allocator_type_, vendor_>
    friend status_t maxsim_pack(matrix_type_ const &, maxsim_packed_matrix<pack_value_type_, pack_allocator_type_> &,
                                stream<vendor_> const &) noexcept;

  public:
    using value_type = value_type_;
    using allocator_type = allocator_type_;
    maxsim_packed_matrix() noexcept = default;
    explicit maxsim_packed_matrix(allocator_type_ alloc) noexcept : storage_(byte_allocator_t(alloc)) {}
    maxsim_packed_matrix(maxsim_packed_matrix &&) noexcept = default;
    maxsim_packed_matrix &operator=(maxsim_packed_matrix &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return storage_.empty(); }

    /** Borrows the buffer in the allocator's address space for a raw kernel call. */
    void const *data() const noexcept { return storage_.data(); }

    /** Bytes occupied by the packed data, including headers and alignment padding. */
    std::size_t size_bytes() const noexcept { return storage_.size_bytes(); }

    /** Storage available to @c maxsim_pack without moving the buffer. */
    std::size_t capacity_bytes() const noexcept { return storage_.capacity(); }

    /** Grows the buffer to at least @p bytes while preserving the current pack, which the host
     *  copies once all prior reads and writes finish. A failed allocation leaves it untouched. */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return storage_.reserve(bytes);
    }
};

/** Reads the vector count and depth from the header. An empty owner returns
 *  @c unexpected_dimensions_k. */
template <a_numeric_dtype value_type_, typename allocator_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
expected<maxsim_packed_shape_t> maxsim_packed_shape(maxsim_packed_matrix<value_type_, allocator_type_> const &packed,
                                                    stream<vendor_> const &stream = {}) noexcept {
    if (packed.empty()) return {{}, status_t::unexpected_dimensions_k};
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
 *  @brief Packs one query or document matrix for @c maxsim, growing @p packed as needed.
 *  @param[in] vectors A row-major @b [vector_count,depth] matrix with contiguous values in each
 *      row. Packing fuses no transposition, so depth-major vectors need a transposing pass first.
 *  @param[out] packed The owner to fill; its storage grows to @c maxsim_pack_size bytes.
 *  @param[in] stream The CPU by default; every consumer of the pack uses the same capabilities.
 *
 *  Finish outstanding reads before repacking. The storage is independent of @p vectors
 *  once packing completes. A kernel failure leaves the owner empty and ready for retry.
 *
 *  @par Statuses:
 *  - @c unexpected_dimensions_k A rank other than two, strided values or a negative row stride.
 *  - The first failure of @c maxsim_pack_size, the allocation or the pack kernel.
 */
template <a_numeric_dtype value_type_, typename allocator_type_, a_const_matrix_of<value_type_> matrix_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<allocator_type_, vendor_>
status_t maxsim_pack(matrix_type_ const &vectors, maxsim_packed_matrix<value_type_, allocator_type_> &packed,
                     stream<vendor_> const &stream = {}) noexcept {
    if (vectors.rank() != 2 || vectors.stride_bytes(1) != sizeof(value_type_) || vectors.stride_bytes(0) < 0)
        return status_t::unexpected_dimensions_k;
    auto const [bytes, size_status] = maxsim_pack_size<value_type_>(vectors.extent(0), vectors.extent(1), stream);
    if (failed(size_status)) return size_status;
    if (status_t const status = packed.storage_.resize_uninitialized(bytes, stream.get()); failed(status))
        return status;
    auto const call = [&vectors, &packed, &stream](auto kernel) {
        status_t const status = static_cast<status_t>(
            kernel(vectors.raw_values_data(), vectors.extent(0), vectors.extent(1), vectors.stride_bytes(0),
                   packed.storage_.data(), stream.capabilities(), stream.get()));
        if (failed(status)) packed.storage_.clear();
        return status;
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_maxsim_pack_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_maxsim_pack_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_maxsim_pack_f16_best);
    else static_assert(false, "nk_maxsim_pack has no kernel for this dtype");
}

/**
 *  @brief MaxSim late interaction on vectors packed with the same capabilities:
 *      Σᵢ minⱼ angular(qᵢ, dⱼ).
 *  @param[in] queries Query vectors from @c maxsim_pack.
 *  @param[in] documents Document vectors from @c maxsim_pack.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The sum of per-query minimum angular distances; @c unexpected_dimensions_k for an empty
 *      pack, and the kernel's status for mismatched depths.
 */
template <a_numeric_dtype value_type_, typename query_allocator_type_, typename document_allocator_type_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_reachable_allocator_<query_allocator_type_, vendor_> &&
             a_reachable_allocator_<document_allocator_type_, vendor_>
expected<typename value_type_::maxsim_result_t> maxsim(
    maxsim_packed_matrix<value_type_, query_allocator_type_> const &queries,
    maxsim_packed_matrix<value_type_, document_allocator_type_> const &documents,
    stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename value_type_::maxsim_result_t;
    if (queries.empty() || documents.empty()) return {result_t {}, status_t::unexpected_dimensions_k};
    auto const call = [&queries, &documents, &stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(
            kernel(queries.data(), documents.data(), &result.raw_, stream.capabilities(), stream.get()));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_maxsim_packed_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_maxsim_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_maxsim_packed_f16_best);
    else static_assert(false, "nk_maxsim_packed has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_MAXSIM_HPP
