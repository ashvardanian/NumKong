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

#include "numkong/tensor.hpp"  // `a_readable_vector_of`
#include "numkong/types.hpp"   // `f32_t`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

#pragma region Elementwise

/**
 *  @brief Elementwise addition: cᵢ = aᵢ + bᵢ.
 *  @param[in] a First input, a run or a tensor of any rank.
 *  @param[in] b Second input, shaped like @p a.
 *  @param[out] result Output, shaped like @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes differ or a run is strided or ends mid-value.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t add(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b,
             a_writable_vector_of<value_type_> auto &&result, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_>(a);
    auto const [b_view, b_status] = view_of<value_type_>(b);
    auto const [result_span, result_status] = span_of<value_type_>(result);
    if (failed(a_status) || failed(b_status) || failed(result_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&a_view, &b_view, &result_span, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(a_view, b_view, result_span, kernel, stream.capabilities(),
                                                 stream.get());
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_each_add_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_each_add_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_each_add_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_each_add_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_each_add_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_each_add_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_each_add_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_each_add_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_each_add_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_each_add_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_each_add_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_each_add_u64_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_each_add_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_each_add_f64c_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_each_add_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_each_add_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_each_add_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_each_add_e3m2_best);
    else static_assert(false, "nk_each_add has no kernel for this dtype");
}

/**
 *  @brief Elementwise scale: cᵢ = α × aᵢ + β.
 *  @param[in] a Input, a run or a tensor of any rank.
 *  @param[in] alpha Scale coefficient.
 *  @param[in] beta Shift coefficient.
 *  @param[out] result Output, shaped like @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k as @c add.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t scale(a_type_ const &a, typename value_type_::scale_t alpha, typename value_type_::scale_t beta,
               a_writable_vector_of<value_type_> auto &&result, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_>(a);
    auto const [result_span, result_status] = span_of<value_type_>(result);
    if (failed(a_status) || failed(result_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&a_view, &result_span, &alpha, &beta, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(a_view, result_span, kernel, stream.capabilities(), stream.get(),
                                                 &alpha, &beta);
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
 *  @param[in] a First input, a run or a tensor of any rank.
 *  @param[in] b Second input, shaped like @p a.
 *  @param[in] alpha Weight coefficient of @p a.
 *  @param[in] beta Weight coefficient of @p b.
 *  @param[out] result Output, shaped like @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k as @c add.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t blend(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b, typename value_type_::scale_t alpha,
               typename value_type_::scale_t beta, a_writable_vector_of<value_type_> auto &&result,
               stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_>(a);
    auto const [b_view, b_status] = view_of<value_type_>(b);
    auto const [result_span, result_status] = span_of<value_type_>(result);
    if (failed(a_status) || failed(b_status) || failed(result_status)) return status_t::unexpected_dimensions_k;
    auto const call = [&a_view, &b_view, &result_span, &alpha, &beta, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(a_view, b_view, result_span, kernel, stream.capabilities(),
                                                 stream.get(), &alpha, &beta);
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
 *  @param[in] a First input, a run or a tensor of any rank.
 *  @param[in] b Second input, shaped like @p a.
 *  @param[in] c Third input, shaped like @p a.
 *  @param[in] alpha Coefficient of the product.
 *  @param[in] beta Coefficient of @p c.
 *  @param[out] result Output, shaped like @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k as @c add.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t fma(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b,
             a_readable_vector_of<value_type_> auto const &c, typename value_type_::scale_t alpha,
             typename value_type_::scale_t beta, a_writable_vector_of<value_type_> auto &&result,
             stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_>(a);
    auto const [b_view, b_status] = view_of<value_type_>(b);
    auto const [c_view, c_status] = view_of<value_type_>(c);
    auto const [result_span, result_status] = span_of<value_type_>(result);
    if (failed(a_status) || failed(b_status) || failed(c_status) || failed(result_status))
        return status_t::unexpected_dimensions_k;
    auto const call = [&a_view, &b_view, &c_view, &result_span, &alpha, &beta, &stream](auto kernel) {
        return elementwise_into_<value_type_, 8>(a_view, b_view, c_view, result_span, kernel, stream.capabilities(),
                                                 stream.get(), &alpha, &beta);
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

/** Elementwise add scalar: resultᵢ = aᵢ + scalar, refusing as @c scale. */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t add(a_type_ const &a, typename value_type_::scale_t scalar, a_writable_vector_of<value_type_> auto &&result,
             stream<vendor_> const &stream = {}) noexcept {
    return scale<value_type_>(a, typename value_type_::scale_t {1}, scalar, result, stream);
}

/** Elementwise subtraction: cᵢ = aᵢ − bᵢ, refusing as @c add. */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t sub(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b,
             a_writable_vector_of<value_type_> auto &&result, stream<vendor_> const &stream = {}) noexcept {
    return blend<value_type_>(a, b, typename value_type_::scale_t {1}, typename value_type_::scale_t {-1}, result,
                              stream);
}

/** Elementwise sub scalar: resultᵢ = aᵢ − scalar, refusing as @c scale. */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t sub(a_type_ const &a, typename value_type_::scale_t scalar, a_writable_vector_of<value_type_> auto &&result,
             stream<vendor_> const &stream = {}) noexcept {
    return scale<value_type_>(a, typename value_type_::scale_t {1}, -scalar, result, stream);
}

/** Elementwise multiplication: cᵢ = aᵢ × bᵢ, refusing as @c add. */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t mul(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b,
             a_writable_vector_of<value_type_> auto &&result, stream<vendor_> const &stream = {}) noexcept {
    return fma<value_type_>(a, b, result, typename value_type_::scale_t {1}, typename value_type_::scale_t {0}, result,
                            stream);
}

/** Elementwise multiply by scalar: resultᵢ = aᵢ × scalar, refusing as @c scale. */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t mul(a_type_ const &a, typename value_type_::scale_t scalar, a_writable_vector_of<value_type_> auto &&result,
             stream<vendor_> const &stream = {}) noexcept {
    return scale<value_type_>(a, scalar, typename value_type_::scale_t {0}, result, stream);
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
 *  @param[out] y Output, same shape as @p gate; may alias @p gate.
 *  @param[in] gate_scale Scalar applied to each loaded gate element, the E4M3 descale or 1.0.
 *  @param[in] output_scale Scalar applied to each result before it is stored.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes disagree,
 *      a row is strided or rows run backwards.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t swiglu(matrix_view<value_type_> gate, matrix_view<value_type_> up, matrix_span<value_type_> y,
                f32_t gate_scale, f32_t output_scale, stream<vendor_> const &stream = {}) noexcept {
    if (!is_row_major(gate) || !is_row_major(y) || gate.extent(0) != y.extent(0) || gate.extent(1) != y.extent(1))
        return status_t::unexpected_dimensions_k;
    if (!up.empty() && (!is_row_major(up) || up.extent(0) != gate.extent(0) || up.extent(1) != gate.extent(1)))
        return status_t::unexpected_dimensions_k;
    auto const call = [&gate, &up, &y, &gate_scale, &output_scale, &stream](auto kernel) {
        return static_cast<status_t>(kernel(gate.raw_values_data(), up.empty() ? nullptr : up.raw_values_data(),
                                            y.raw_values_data(), gate.extent(0), gate.extent(1), gate.stride_bytes(0),
                                            up.empty() ? 0 : up.stride_bytes(0), y.stride_bytes(0), gate_scale.raw_,
                                            output_scale.raw_, stream.capabilities(), stream.get()));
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
 *  @param[in] x Input matrix, shaped @b [rows,groups×columns], with contiguous rows.
 *  @param[in] gamma Per-column gain, of one group's length and shared by groups,
 *      or empty for unit scale.
 *  @param[out] y Output matrix, same shape as @p x; may alias @p x.
 *  @param[in] groups Logical group count, dividing the row length.
 *  @param[in] epsilon Variance epsilon added before the reciprocal square root.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes, the groups or @p gamma disagree with each
 *      other, a row is strided or rows run backwards.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t rmsnorm(matrix_view<value_type_> x, vector_view<f32_t> gamma, matrix_span<value_type_> y, std::size_t groups,
                 f32_t epsilon, stream<vendor_> const &stream = {}) noexcept {
    if (!is_row_major(x) || !is_row_major(y) || x.extent(0) != y.extent(0) || x.extent(1) != y.extent(1) ||
        groups == 0 || x.extent(1) % groups != 0)
        return status_t::unexpected_dimensions_k;
    std::size_t const columns = x.extent(1) / groups;
    if (!gamma.empty() && (!gamma.is_contiguous() || gamma.size() != columns)) return status_t::unexpected_dimensions_k;
    auto const call = [&x, &gamma, &y, groups, columns, &epsilon, &stream](auto kernel) {
        return static_cast<status_t>(kernel(x.raw_values_data(), gamma.empty() ? nullptr : gamma.raw_values_data(),
                                            y.raw_values_data(), x.extent(0), groups, columns, x.stride_bytes(0),
                                            y.stride_bytes(0), epsilon.raw_, stream.capabilities(), stream.get()));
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
