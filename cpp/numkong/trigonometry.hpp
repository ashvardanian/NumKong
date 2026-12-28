/**
 *  @file cpp/numkong/trigonometry.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ bindings for trigonometric kernels.
 */
#ifndef NUMKONG_TRIGONOMETRY_HPP
#define NUMKONG_TRIGONOMETRY_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/trigonometry.h" // `nk_trig_sin_f64_best`

#include "numkong/tensor.hpp"  // `a_readable_vector_of`
#include "numkong/types.hpp"   // `f64_t`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/**
 *  @brief Array sine: outᵢ = sin(inᵢ)
 *  @param[in] input Input, a run or a tensor of any rank.
 *  @param[out] output Output, shaped like @p input.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes differ
 *      or an operand is not a whole-value run.
 *
 *  @tparam dtype_ The input type, @c f32_t, @c f64_t or @c f16_t, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> input_type_,
          a_plain_dtype value_type_ = dtype_of<input_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t sin(input_type_ const &input, a_writable_vector_of<value_type_> auto &&output,
             stream<vendor_> const &stream = {}) noexcept {
    auto const [input_view, input_status] = view_of<value_type_>(input);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(input_status) || failed(output_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&input_view, &output_span, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(input_view, output_span, kernel, stream.capabilities(), stream.get());
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_trig_sin_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_trig_sin_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_trig_sin_f16_best);
    else static_assert(false, "nk_trig_sin has no kernel for this dtype");
}

/**
 *  @brief Array cosine: outᵢ = cos(inᵢ)
 *  @param[in] input Input, a run or a tensor of any rank.
 *  @param[out] output Output, shaped like @p input.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes differ
 *      or an operand is not a whole-value run.
 *
 *  @tparam dtype_ The input type, @c f32_t, @c f64_t or @c f16_t, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> input_type_,
          a_plain_dtype value_type_ = dtype_of<input_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t cos(input_type_ const &input, a_writable_vector_of<value_type_> auto &&output,
             stream<vendor_> const &stream = {}) noexcept {
    auto const [input_view, input_status] = view_of<value_type_>(input);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(input_status) || failed(output_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&input_view, &output_span, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(input_view, output_span, kernel, stream.capabilities(), stream.get());
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_trig_cos_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_trig_cos_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_trig_cos_f16_best);
    else static_assert(false, "nk_trig_cos has no kernel for this dtype");
}

/**
 *  @brief Array arctangent: outᵢ = arctan(inᵢ)
 *  @param[in] input Input, a run or a tensor of any rank.
 *  @param[out] output Output, shaped like @p input.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes differ
 *      or an operand is not a whole-value run.
 *
 *  @tparam dtype_ The input type, @c f32_t, @c f64_t or @c f16_t, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> input_type_,
          a_plain_dtype value_type_ = dtype_of<input_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t atan(input_type_ const &input, a_writable_vector_of<value_type_> auto &&output,
              stream<vendor_> const &stream = {}) noexcept {
    auto const [input_view, input_status] = view_of<value_type_>(input);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(input_status) || failed(output_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&input_view, &output_span, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(input_view, output_span, kernel, stream.capabilities(), stream.get());
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_trig_atan_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_trig_atan_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_trig_atan_f16_best);
    else static_assert(false, "nk_trig_atan has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_TRIGONOMETRY_HPP
