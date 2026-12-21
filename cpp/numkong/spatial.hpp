/**
 *  @file cpp/numkong/spatial.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ wrappers for SIMD-accelerated spatial similarity measures.
 */
#ifndef NUMKONG_SPATIAL_HPP
#define NUMKONG_SPATIAL_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/spatial.h" // `nk_euclidean_f64_best`

#include "numkong/tensor.hpp"  // `a_vector_operand`
#include "numkong/types.hpp"   // `f64_t`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

/**
 *  @brief L₂ (Euclidean) distance: √Σ(aᵢ − bᵢ)².
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The distance, or @c unexpected_dimensions_k when the vectors differ in length, either is
 *      strided, ends mid-value or is a tensor of another rank than one.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::euclidean_result_t> euclidean(a_type_ const &a, a_vector_of<value_type_> auto const &b,
                                                             nk_capability_t capabilities = default_capabilities(),
                                                             nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::euclidean_result_t;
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
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_euclidean_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_euclidean_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_euclidean_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_euclidean_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_euclidean_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_euclidean_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_euclidean_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_euclidean_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_euclidean_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_euclidean_u8_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_euclidean_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_euclidean_u4_best);
    else static_assert(false, "nk_euclidean has no kernel for this dtype");
}

/**
 *  @brief Squared L₂ distance: Σ(aᵢ − bᵢ)².
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The distance, refusing like @c euclidean.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::sqeuclidean_result_t> sqeuclidean(a_type_ const &a,
                                                                 a_vector_of<value_type_> auto const &b,
                                                                 nk_capability_t capabilities = default_capabilities(),
                                                                 nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::sqeuclidean_result_t;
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
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_sqeuclidean_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_sqeuclidean_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_sqeuclidean_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_sqeuclidean_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_sqeuclidean_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_sqeuclidean_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_sqeuclidean_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_sqeuclidean_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_sqeuclidean_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_sqeuclidean_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_sqeuclidean_u8_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_sqeuclidean_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_sqeuclidean_u4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_sqeuclidean_u1_best);
    else static_assert(false, "nk_sqeuclidean has no kernel for this dtype");
}

/**
 *  @brief Angular (cosine) distance: 1 − ⟨a,b⟩ / (‖a‖ × ‖b‖).
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The distance, refusing like @c euclidean.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::angular_result_t> angular(a_type_ const &a, a_vector_of<value_type_> auto const &b,
                                                         nk_capability_t capabilities = default_capabilities(),
                                                         nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::angular_result_t;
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
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_angular_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_angular_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_angular_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_angular_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_angular_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_angular_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_angular_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_angular_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_angular_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_angular_u8_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_angular_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_angular_u4_best);
    else static_assert(false, "nk_angular has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SPATIAL_HPP
