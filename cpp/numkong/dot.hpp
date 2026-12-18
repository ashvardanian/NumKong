/**
 *  @file cpp/numkong/dot.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ bindings for dot-product kernels: ⟨a,b⟩ = Σ aᵢ × bᵢ
 */
#ifndef NUMKONG_DOT_HPP
#define NUMKONG_DOT_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/dot.h" // `nk_dot_f32_best`

#include "numkong/tensor.hpp"  // `a_vector_operand`
#include "numkong/types.hpp"   // `f64c_t`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

/**
 *  @brief Dot product: ⟨a,b⟩ = Σ aᵢ × bᵢ.
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The product, or @c unexpected_dimensions_k when the vectors differ in length, either is
 *      strided, ends mid-value or is a tensor of another rank than one.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::dot_result_t> dot(a_type_ const &a, a_vector_of<value_type_> auto const &b,
                                                 nk_capability_t capabilities = default_capabilities(),
                                                 nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::dot_result_t;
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
    if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dot_f32_best);
    else if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dot_f64_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dot_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dot_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dot_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dot_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dot_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dot_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dot_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dot_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dot_u8_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_dot_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_dot_f64c_best);
    else if constexpr (std::is_same_v<value_type_, f16c_t>) return call(nk_dot_f16c_best);
    else if constexpr (std::is_same_v<value_type_, bf16c_t>) return call(nk_dot_bf16c_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dot_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dot_u4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dot_u1_best);
    else static_assert(false, "nk_dot has no kernel for this dtype");
}

/**
 *  @brief Conjugated dot product: Σ conj(aᵢ) × bᵢ, over complex vectors.
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The product, refusing like @c dot.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> a_type_, typename value_type_ = dtype_of<a_type_, dtype_>>
expected<typename value_type_::dot_result_t> vdot(a_type_ const &a, a_vector_of<value_type_> auto const &b,
                                                  nk_capability_t capabilities = default_capabilities(),
                                                  nk_stream_t stream = nullptr) noexcept {
    using result_t = typename value_type_::dot_result_t;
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
    if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_vdot_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_vdot_f64c_best);
    else if constexpr (std::is_same_v<value_type_, f16c_t>) return call(nk_vdot_f16c_best);
    else if constexpr (std::is_same_v<value_type_, bf16c_t>) return call(nk_vdot_bf16c_best);
    else static_assert(false, "nk_vdot has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_DOT_HPP
