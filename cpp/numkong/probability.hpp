/**
 *  @file cpp/numkong/probability.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ wrappers for SIMD-accelerated similarity measures for probability distributions.
 */
#ifndef NUMKONG_PROBABILITY_HPP
#define NUMKONG_PROBABILITY_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/probability.h" // `nk_kullbackleibler_f16_best`

#include "numkong/tensor.hpp"  // `a_readable_vector_of`
#include "numkong/types.hpp"   // `f64_t`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/**
 *  @brief Kullback-Leibler divergence: Σ pᵢ × log(pᵢ / qᵢ).
 *  @param[in] a First probability distribution, contiguous and filling whole values.
 *  @param[in] b Second probability distribution, of as many dimensions as @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The divergence, or @c unexpected_dimensions_k when the vectors differ in length,
 *      either is strided, ends mid-value or is a tensor of another rank than one.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::probability_output_t> kullbackleibler(a_type_ const &a,
                                                                     a_readable_vector_of<value_type_> auto const &b,
                                                                     stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename value_type_::probability_output_t;
    auto const [a_values, a_status] = values_of<value_type_ const>(a);
    auto const [b_values, b_status] = values_of<value_type_ const>(b);
    if (failed(a_status) || failed(b_status) || a_values.size() != b_values.size())
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             a_values.size() * dimensions_per_value<value_type_>(),
                                                             &result.raw_, stream.capabilities(), stream.get()));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_kullbackleibler_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_kullbackleibler_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_kullbackleibler_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_kullbackleibler_bf16_best);
    else static_assert(false, "nk_kullbackleibler has no kernel for this dtype");
}

/**
 *  @brief Jensen-Shannon distance: √(½ × (KL(p‖m) + KL(q‖m))), where m = (p + q) / 2.
 *  @param[in] a First probability distribution, contiguous and filling whole values.
 *  @param[in] b Second probability distribution, of as many dimensions as @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The distance, refusing like @c kullbackleibler.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::probability_output_t> jensenshannon(a_type_ const &a,
                                                                   a_readable_vector_of<value_type_> auto const &b,
                                                                   stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename value_type_::probability_output_t;
    auto const [a_values, a_status] = values_of<value_type_ const>(a);
    auto const [b_values, b_status] = values_of<value_type_ const>(b);
    if (failed(a_status) || failed(b_status) || a_values.size() != b_values.size())
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             a_values.size() * dimensions_per_value<value_type_>(),
                                                             &result.raw_, stream.capabilities(), stream.get()));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_jensenshannon_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_jensenshannon_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_jensenshannon_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_jensenshannon_bf16_best);
    else static_assert(false, "nk_jensenshannon has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_PROBABILITY_HPP
