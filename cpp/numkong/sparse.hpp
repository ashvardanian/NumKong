/**
 *  @file cpp/numkong/sparse.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ bindings for sparse-vector kernels.
 */
#ifndef NUMKONG_SPARSE_HPP
#define NUMKONG_SPARSE_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/sparse.h" // `nk_sparse_intersect_u16_best`

#include "numkong/tensor.hpp"  // `size`, `a_readable_vector_of`
#include "numkong/types.hpp"   // `a_readable_vector_of`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/**
 *  @brief Counts the indices two sorted runs of unique indices share.
 *  @param[in] a First sorted index run, ascending and unique.
 *  @param[in] b Second sorted index run, ascending and unique.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The count, or @c unexpected_dimensions_k when a run is strided.
 *
 *  @tparam dtype_ The index type, @c u16_t, @c u32_t or @c u64_t, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype index_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> sparse_intersect(a_type_ const &a, a_readable_vector_of<index_type_> auto const &b,
                                       stream<vendor_> const &stream = {}) noexcept {
    auto const [a_values, a_status] = values_of<index_type_ const>(a);
    auto const [b_values, b_status] = values_of<index_type_ const>(b);
    if (failed(a_status) || failed(b_status)) return {0, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &stream](auto kernel) {
        nk_size_t count = 0;
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             a_values.size(), b_values.size(), nullptr, &count,
                                                             stream.capabilities(), stream.get()));
        return expected<std::size_t> {static_cast<std::size_t>(count), status};
    };
    if constexpr (std::is_same_v<index_type_, u16_t>) return call(nk_sparse_intersect_u16_best);
    else if constexpr (std::is_same_v<index_type_, u32_t>) return call(nk_sparse_intersect_u32_best);
    else if constexpr (std::is_same_v<index_type_, u64_t>) return call(nk_sparse_intersect_u64_best);
    else static_assert(false, "nk_sparse_intersect has no kernel for this dtype");
}

/**
 *  @brief Writes the indices two sorted runs of unique indices share into @p output.
 *  @param[in] a First sorted index run, ascending and unique.
 *  @param[in] b Second sorted index run, ascending and unique.
 *  @param[out] output Contiguous room for the shorter run's size of shared indices.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The count written, or @c unexpected_dimensions_k before writing when a run is strided or
 *      @p output is too short.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype index_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> sparse_intersect(a_type_ const &a, a_readable_vector_of<index_type_> auto const &b,
                                       vector_span<index_type_> output, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_values, a_status] = values_of<index_type_ const>(a);
    auto const [b_values, b_status] = values_of<index_type_ const>(b);
    auto const [shared, shared_status] = values_of<index_type_>(output);
    if (failed(a_status) || failed(b_status) || failed(shared_status) ||
        (shared.size() < a_values.size() && shared.size() < b_values.size()))
        return {0, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &shared, &stream](auto kernel) {
        nk_size_t count = 0;
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             a_values.size(), b_values.size(), &shared.data()->raw_,
                                                             &count, stream.capabilities(), stream.get()));
        return expected<std::size_t> {static_cast<std::size_t>(count), status};
    };
    if constexpr (std::is_same_v<index_type_, u16_t>) return call(nk_sparse_intersect_u16_best);
    else if constexpr (std::is_same_v<index_type_, u32_t>) return call(nk_sparse_intersect_u32_best);
    else if constexpr (std::is_same_v<index_type_, u64_t>) return call(nk_sparse_intersect_u64_best);
    else static_assert(false, "nk_sparse_intersect has no kernel for this dtype");
}

/**
 *  @brief Sparse weighted dot product: Σ aₖ × bₖ over shared indices.
 *  @param[in] a First sorted index run, ascending and unique.
 *  @param[in] b Second sorted index run, ascending and unique.
 *  @param[in] a_weights Weights of the indices of @p a.
 *  @param[in] b_weights Weights of the indices of @p b.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The product, or @c unexpected_dimensions_k when a weight run's size differs from its
 *      index run's, or any run is strided or ends mid-value.
 *
 *  Sums @p a_weights[i] × @p b_weights[j] for all i, j where a[i] == b[j].
 *
 *  @tparam index_dtype_ The index type, @c u16_t with @c bf16_t weights or @c u32_t with @c f32_t
 *      ones, when the storage is raw.
 *  @tparam weight_dtype_ The weight type, when the storage is raw.
 */
template <
    typename index_dtype_ = void, typename weight_dtype_ = void, a_readable_vector_of<index_dtype_> a_type_,
    a_readable_vector_of<weight_dtype_> a_weights_type_, a_plain_dtype index_type_ = dtype_of<a_type_, index_dtype_>,
    a_plain_dtype weight_type_ = dtype_of<a_weights_type_, weight_dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename weight_type_::dot_result_t> sparse_dot(a_type_ const &a,
                                                         a_readable_vector_of<index_type_> auto const &b,
                                                         a_weights_type_ const &a_weights,
                                                         a_readable_vector_of<weight_type_> auto const &b_weights,
                                                         stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename weight_type_::dot_result_t;
    auto const [a_values, a_status] = values_of<index_type_ const>(a);
    auto const [b_values, b_status] = values_of<index_type_ const>(b);
    auto const [a_weights_values, a_weights_status] = values_of<weight_type_ const>(a_weights);
    auto const [b_weights_values, b_weights_status] = values_of<weight_type_ const>(b_weights);
    if (failed(a_status) || failed(b_status) || failed(a_weights_status) || failed(b_weights_status) ||
        a_weights_values.size() != a_values.size() || b_weights_values.size() != b_values.size())
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &a_weights_values, &b_weights_values, &stream](auto kernel) {
        result_t product {};
        status_t const status = static_cast<status_t>(
            kernel(&a_values.data()->raw_, &b_values.data()->raw_, &a_weights_values.data()->raw_,
                   &b_weights_values.data()->raw_, a_values.size(), b_values.size(), &product.raw_,
                   stream.capabilities(), stream.get()));
        return expected<result_t> {product, status};
    };
    if constexpr (std::is_same_v<index_type_, u16_t> && std::is_same_v<weight_type_, bf16_t>)
        return call(nk_sparse_dot_u16bf16_best);
    else if constexpr (std::is_same_v<index_type_, u32_t> && std::is_same_v<weight_type_, f32_t>)
        return call(nk_sparse_dot_u32f32_best);
    else static_assert(false, "nk_sparse_dot has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SPARSE_HPP
