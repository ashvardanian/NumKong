/**
 *  @file cpp/numkong/set.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ bindings for Hamming and Jaccard distances.
 */
#ifndef NUMKONG_SET_HPP
#define NUMKONG_SET_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/set.h" // `nk_hamming_u1_best`
#include "numkong/sets.h"      // `nk_stream_t`
#include "numkong/tensor.hpp"  // `a_vector_operand`
#include "numkong/types.hpp"   // `u1x8_t`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

/**
 *  @brief Hamming distance: Σ(aᵢ ≠ bᵢ), over bits or bytes.
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The count, or @c unexpected_dimensions_k when the vectors differ in length, either is
 *      strided, ends mid-value or is a tensor of another rank than one.
 *
 *  @tparam dtype_ The input type, @c u1x8_t or @c u8_t, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::hamming_result_t> hamming(a_type_ const &a, a_vector_of<value_type_> auto const &b,
                                                         nk_capability_t capabilities = default_capabilities(),
                                                         nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::hamming_result_t;
    auto const [a_values, a_status] = values_of<value_type_ const>(a);
    auto const [b_values, b_status] = values_of<value_type_ const>(b);
    if (failed(a_status) || failed(b_status) || a_values.size() != b_values.size())
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, capabilities, stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             a_values.size() * dimensions_per_value<value_type_>(),
                                                             &result.raw_, capabilities, stream));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_hamming_u1_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_hamming_u8_best);
    else static_assert(false, "nk_hamming has no kernel for this dtype");
}

/**
 *  @brief Jaccard distance: 1 − |A ∩ B| / |A ∪ B|.
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The distance, refusing like @c hamming.
 *
 *  For u1x8_t bit vectors, that is 1 − popcount(AND) / popcount(OR). For u16_t/u32_t element
 *  vectors, it is 1 − the count of matching elements / total.
 *
 *  @tparam dtype_ The input type, @c u1x8_t, @c u16_t or @c u32_t, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::jaccard_result_t> jaccard(a_type_ const &a, a_vector_of<value_type_> auto const &b,
                                                         nk_capability_t capabilities = default_capabilities(),
                                                         nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::jaccard_result_t;
    auto const [a_values, a_status] = values_of<value_type_ const>(a);
    auto const [b_values, b_status] = values_of<value_type_ const>(b);
    if (failed(a_status) || failed(b_status) || a_values.size() != b_values.size())
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, capabilities, stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             a_values.size() * dimensions_per_value<value_type_>(),
                                                             &result.raw_, capabilities, stream));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_jaccard_u1_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_jaccard_u16_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_jaccard_u32_best);
    else static_assert(false, "nk_jaccard has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SET_HPP
