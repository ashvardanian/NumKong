/**
 *  @file cpp/numkong/each.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ wrappers for SIMD-accelerated elementwise arithmetic.
 */
#ifndef NUMKONG_EACH_HPP
#define NUMKONG_EACH_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <type_traits> // `std::is_same_v`

#include "numkong/each.h" // `nk_each_scale_f64_best`

#include "numkong/tensor.hpp"  // `a_vector_operand`
#include "numkong/types.hpp"   // `f32_t`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

#pragma region Elementwise

/**
 *  @brief Elementwise addition: cᵢ = aᵢ + bᵢ.
 *  @param[in] lhs First input, a run or a tensor of any rank.
 *  @param[in] rhs Second input, shaped like @p lhs.
 *  @param[out] output Output, shaped like @p lhs.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the shapes differ or a run is strided or ends mid-value.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> lhs_type_,
          typename value_type_ = dtype_of<lhs_type_, dtype_>>
status_t add(lhs_type_ const &lhs, a_vector_of<value_type_> auto const &rhs,
             a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
             nk_stream_t stream = nullptr) noexcept {
    auto const [lhs_view, lhs_status] = view_of<value_type_>(lhs);
    auto const [rhs_view, rhs_status] = view_of<value_type_>(rhs);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(lhs_status) || failed(rhs_status) || failed(output_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&lhs_view, &rhs_view, &output_span, capabilities, stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(lhs_view, rhs_view, output_span, kernel, capabilities, stream);
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_each_sum_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_sum_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_sum_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_sum_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_each_sum_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_each_sum_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_each_sum_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_each_sum_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_each_sum_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_each_sum_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_each_sum_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_each_sum_u64_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_each_sum_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_each_sum_f64c_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_sum_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_each_sum_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_each_sum_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_each_sum_e3m2_best);
    else static_assert(false, "nk_each_sum has no kernel for this dtype");
}

/**
 *  @brief Elementwise scale: cᵢ = α × aᵢ + β.
 *  @param[in] input Input, a run or a tensor of any rank.
 *  @param[in] alpha Scale coefficient.
 *  @param[in] beta Shift coefficient.
 *  @param[out] output Output, shaped like @p input.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k as @c add.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
status_t scale(input_type_ const &input, typename value_type_::scale_t alpha, typename value_type_::scale_t beta,
               a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
               nk_stream_t stream = nullptr) noexcept {
    auto const [input_view, input_status] = view_of<value_type_>(input);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(input_status) || failed(output_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&input_view, &output_span, &alpha, &beta, capabilities, stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(input_view, output_span, kernel, capabilities, stream, &alpha, &beta);
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_each_scale_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_scale_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_scale_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_scale_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_each_scale_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_each_scale_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_each_scale_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_each_scale_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_each_scale_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_each_scale_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_each_scale_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_each_scale_u64_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_each_scale_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_each_scale_f64c_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_scale_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_each_scale_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_each_scale_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_each_scale_e3m2_best);
    else static_assert(false, "nk_each_scale has no kernel for this dtype");
}

/**
 *  @brief Blend: cᵢ = α × aᵢ + β × bᵢ.
 *  @param[in] lhs First input, a run or a tensor of any rank.
 *  @param[in] rhs Second input, shaped like @p lhs.
 *  @param[in] alpha Weight coefficient of @p lhs.
 *  @param[in] beta Weight coefficient of @p rhs.
 *  @param[out] output Output, shaped like @p lhs.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k as @c add.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> lhs_type_,
          typename value_type_ = dtype_of<lhs_type_, dtype_>>
status_t blend(lhs_type_ const &lhs, a_vector_of<value_type_> auto const &rhs, typename value_type_::scale_t alpha,
               typename value_type_::scale_t beta, a_mutable_vector_of<value_type_> auto &&output,
               nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [lhs_view, lhs_status] = view_of<value_type_>(lhs);
    auto const [rhs_view, rhs_status] = view_of<value_type_>(rhs);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(lhs_status) || failed(rhs_status) || failed(output_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&lhs_view, &rhs_view, &output_span, &alpha, &beta, capabilities, stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(lhs_view, rhs_view, output_span, kernel, capabilities, stream, &alpha,
                                                 &beta);
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_each_blend_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_blend_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_blend_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_blend_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_each_blend_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_each_blend_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_each_blend_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_each_blend_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_each_blend_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_each_blend_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_each_blend_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_each_blend_u64_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_each_blend_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_each_blend_f64c_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_blend_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_each_blend_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_each_blend_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_each_blend_e3m2_best);
    else static_assert(false, "nk_each_blend has no kernel for this dtype");
}

/**
 *  @brief Elementwise FMA: outᵢ = α × aᵢ × bᵢ + β × cᵢ.
 *  @param[in] lhs First input, a run or a tensor of any rank.
 *  @param[in] rhs Second input, shaped like @p lhs.
 *  @param[in] addend Third input, shaped like @p lhs.
 *  @param[in] alpha Coefficient of the product.
 *  @param[in] beta Coefficient of @p addend.
 *  @param[out] output Output, shaped like @p lhs.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k as @c add.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> lhs_type_,
          typename value_type_ = dtype_of<lhs_type_, dtype_>>
status_t fma(lhs_type_ const &lhs, a_vector_of<value_type_> auto const &rhs,
             a_vector_of<value_type_> auto const &addend, typename value_type_::scale_t alpha,
             typename value_type_::scale_t beta, a_mutable_vector_of<value_type_> auto &&output,
             nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [lhs_view, lhs_status] = view_of<value_type_>(lhs);
    auto const [rhs_view, rhs_status] = view_of<value_type_>(rhs);
    auto const [addend_view, addend_status] = view_of<value_type_>(addend);
    auto const [output_span, output_status] = span_of<value_type_>(output);
    if (failed(lhs_status) || failed(rhs_status) || failed(addend_status) || failed(output_status))
        return status_t::unexpected_dimensions_k;
    auto const call = [&lhs_view, &rhs_view, &addend_view, &output_span, &alpha, &beta, capabilities,
                       stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(lhs_view, rhs_view, addend_view, output_span, kernel, capabilities,
                                                 stream, &alpha, &beta);
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_each_fma_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_fma_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_fma_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_fma_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_each_fma_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_each_fma_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_each_fma_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_each_fma_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_each_fma_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_each_fma_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_each_fma_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_each_fma_u64_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_each_fma_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_each_fma_f64c_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_fma_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_each_fma_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_each_fma_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_each_fma_e3m2_best);
    else static_assert(false, "nk_each_fma has no kernel for this dtype");
}

/** Elementwise add scalar: outputᵢ = inputᵢ + scalar, refusing as @c scale. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
status_t add(input_type_ const &input, typename value_type_::scale_t scalar,
             a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
             nk_stream_t stream = nullptr) noexcept {
    return scale<value_type_>(input, typename value_type_::scale_t {1}, scalar, output, capabilities, stream);
}

/** Elementwise subtraction: cᵢ = aᵢ − bᵢ, refusing as @c add. */
template <typename dtype_ = void, a_vector_operand<dtype_> lhs_type_,
          typename value_type_ = dtype_of<lhs_type_, dtype_>>
status_t sub(lhs_type_ const &lhs, a_vector_of<value_type_> auto const &rhs,
             a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
             nk_stream_t stream = nullptr) noexcept {
    return blend<value_type_>(lhs, rhs, typename value_type_::scale_t {1}, typename value_type_::scale_t {-1}, output,
                              capabilities, stream);
}

/** Elementwise sub scalar: outputᵢ = inputᵢ − scalar, refusing as @c scale. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
status_t sub(input_type_ const &input, typename value_type_::scale_t scalar,
             a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
             nk_stream_t stream = nullptr) noexcept {
    return scale<value_type_>(input, typename value_type_::scale_t {1}, -scalar, output, capabilities, stream);
}

/** Elementwise multiplication: cᵢ = aᵢ × bᵢ, refusing as @c add. */
template <typename dtype_ = void, a_vector_operand<dtype_> lhs_type_,
          typename value_type_ = dtype_of<lhs_type_, dtype_>>
status_t mul(lhs_type_ const &lhs, a_vector_of<value_type_> auto const &rhs,
             a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
             nk_stream_t stream = nullptr) noexcept {
    return fma<value_type_>(lhs, rhs, output, typename value_type_::scale_t {1}, typename value_type_::scale_t {0},
                            output, capabilities, stream);
}

/** Elementwise multiply by scalar: outputᵢ = inputᵢ × scalar, refusing as @c scale. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
status_t mul(input_type_ const &input, typename value_type_::scale_t scalar,
             a_mutable_vector_of<value_type_> auto &&output, nk_capability_t capabilities = default_capabilities(),
             nk_stream_t stream = nullptr) noexcept {
    return scale<value_type_>(input, scalar, typename value_type_::scale_t {0}, output, capabilities, stream);
}

#pragma endregion Elementwise

#pragma region Rows

/**
 *  @brief Fused SwiGLU: yᵢ = silu(gateᵢ · @p gate_scale) · upᵢ · @p output_scale.
 *
 *  With an empty @p up this reduces to plain SiLU.
 *
 *  @param[in] gate Gate input, shape @b [rows,columns], with contiguous rows.
 *  @param[in] up Up input, same shape as @p gate, or empty for plain SiLU.
 *  @param[out] output Output, same shape as @p gate; may alias @p gate.
 *  @param[in] gate_scale Scalar applied to each loaded gate element, the E4M3 descale or 1.0.
 *  @param[in] output_scale Scalar applied to each result before it is stored.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the shapes disagree,
 *      a row is strided or rows run backwards.
 */
template <a_numeric_dtype value_type_>
status_t swiglu(matrix_view<value_type_> gate, matrix_view<value_type_> up, matrix_span<value_type_> output,
                f32_t gate_scale, f32_t output_scale, nk_capability_t capabilities = default_capabilities(),
                nk_stream_t stream = nullptr) noexcept {
    if (!is_row_major(gate) || !is_row_major(output) || gate.extent(0) != output.extent(0) ||
        gate.extent(1) != output.extent(1))
        return status_t::unexpected_dimensions_k;
    if (!up.empty() && (!is_row_major(up) || up.extent(0) != gate.extent(0) || up.extent(1) != gate.extent(1)))
        return status_t::unexpected_dimensions_k;
    auto const call = [&gate, &up, &output, &gate_scale, &output_scale, capabilities, stream](auto kernel) {
        return static_cast<status_t>(
            kernel(gate.raw_values_data(), up.empty() ? nullptr : up.raw_values_data(), output.raw_values_data(),
                   gate.extent(0), gate.extent(1), gate.stride_bytes(0), up.empty() ? 0 : up.stride_bytes(0),
                   output.stride_bytes(0), gate_scale.raw_, output_scale.raw_, capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_swiglu_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_swiglu_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_swiglu_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_swiglu_e4m3_best);
    else static_assert(false, "nk_each_swiglu has no kernel for this dtype");
}

/**
 *  @brief Grouped RMSNorm: yᵢ = xᵢ · rsqrt(mean(x²) + epsilon) · gammaᵢ.
 *
 *  Each row holds @p groups independent vectors of equal length, normalized separately.
 *
 *  @param[in] input Input matrix, shaped @b [rows,groups×columns], with contiguous rows.
 *  @param[in] gamma Per-column gain, of one group's length and shared by groups,
 *      or empty for unit scale.
 *  @param[out] output Output matrix, same shape as @p input; may alias @p input.
 *  @param[in] groups Logical group count, dividing the row length.
 *  @param[in] epsilon Variance epsilon added before the reciprocal square root.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return @c unexpected_dimensions_k when the shapes, the groups or @p gamma disagree with each
 *      other, a row is strided or rows run backwards.
 */
template <a_numeric_dtype value_type_>
status_t rmsnorm(matrix_view<value_type_> input, vector_view<f32_t> gamma, matrix_span<value_type_> output,
                 std::size_t groups, f32_t epsilon, nk_capability_t capabilities = default_capabilities(),
                 nk_stream_t stream = nullptr) noexcept {
    if (!is_row_major(input) || !is_row_major(output) || input.extent(0) != output.extent(0) ||
        input.extent(1) != output.extent(1) || groups == 0 || input.extent(1) % groups != 0)
        return status_t::unexpected_dimensions_k;
    std::size_t const columns = input.extent(1) / groups;
    if (!gamma.empty() && (!gamma.is_contiguous() || gamma.size() != columns)) return status_t::unexpected_dimensions_k;
    auto const call = [&input, &gamma, &output, groups, columns, &epsilon, capabilities, stream](auto kernel) {
        return static_cast<status_t>(kernel(input.raw_values_data(), gamma.empty() ? nullptr : gamma.raw_values_data(),
                                            output.raw_values_data(), input.extent(0), groups, columns,
                                            input.stride_bytes(0), output.stride_bytes(0), epsilon.raw_, capabilities,
                                            stream));
    };
    if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_rmsnorm_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_rmsnorm_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_rmsnorm_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_rmsnorm_e4m3_best);
    else static_assert(false, "nk_each_rmsnorm has no kernel for this dtype");
}

#pragma endregion Rows

} // namespace ashvardanian::numkong

#endif // NUMKONG_EACH_HPP
