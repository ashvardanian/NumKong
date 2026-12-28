/**
 *  @file cpp/numkong/curved.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief Curved-space kernels: bilinear, mahalanobis.
 */
#ifndef NUMKONG_CURVED_HPP
#define NUMKONG_CURVED_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstdint> // `std::uint32_t`

#include <limits>      // `std::numeric_limits`
#include <type_traits> // `std::is_same_v`

#include "numkong/curved.h" // `nk_bilinear_f64_best`

#include "numkong/tensor.hpp"  // `a_readable_vector_of`
#include "numkong/types.hpp"   // `f64_t`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

template <typename matrix_type_>
constexpr bool tight_square_metric_(matrix_type_ const &metric, std::size_t dimensions) noexcept {
    constexpr std::size_t bytes = sizeof(*metric.data());
    return metric.rank() == 2 && metric.extent(0) == dimensions && metric.extent(1) == dimensions &&
           metric.stride_bytes(1) == bytes && metric.stride_bytes(0) >= 0 &&
           dimensions <= (std::numeric_limits<std::size_t>::max)() / bytes &&
           static_cast<std::size_t>(metric.stride_bytes(0)) == dimensions * bytes;
}

/**
 *  @brief Bilinear form: aᵀ × C × b where C is a d × d matrix, row-major.
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] metric Row-major d × d matrix with contiguous rows and no padding.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The form, or @c unexpected_dimensions_k when the vectors differ in length, either is
 *      strided or ends mid-value, or @p metric is not a contiguous square of their dimensions.
 *
 *  Weighs inner products, as Mahalanobis distances do.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::curved_result_t> bilinear(a_type_ const &a,
                                                         a_readable_vector_of<value_type_> auto const &b,
                                                         a_readable_tensor_of<value_type_> auto const &metric,
                                                         stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename value_type_::curved_result_t;
    auto const [a_values, a_status] = values_of<value_type_ const>(a);
    auto const [b_values, b_status] = values_of<value_type_ const>(b);
    std::size_t const dimensions = a_values.size() * dimensions_per_value<value_type_>();
    if (failed(a_status) || failed(b_status) || a_values.size() != b_values.size() ||
        !tight_square_metric_(metric, dimensions))
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &metric, dimensions, &stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             metric.raw_values_data(), dimensions, &result.raw_,
                                                             stream.capabilities(), stream.get()));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_bilinear_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_bilinear_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_bilinear_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_bilinear_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_bilinear_f64c_best);
    else if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_bilinear_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f16c_t>) return call(nk_bilinear_f16c_best);
    else if constexpr (std::is_same_v<value_type_, bf16c_t>) return call(nk_bilinear_bf16c_best);
    else static_assert(false, "nk_bilinear has no kernel for this dtype");
}

/**
 *  @brief Mahalanobis distance: √((a−b)ᵀ × C × (a−b)) where C is a positive semi-definite
 *      d × d matrix.
 *  @param[in] a First input vector, contiguous and filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] metric Row-major d × d matrix with contiguous rows and no padding.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The distance, refusing like @c bilinear.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::curved_result_t> mahalanobis(a_type_ const &a,
                                                            a_readable_vector_of<value_type_> auto const &b,
                                                            a_readable_tensor_of<value_type_> auto const &metric,
                                                            stream<vendor_> const &stream = {}) noexcept {
    using result_t = typename value_type_::curved_result_t;
    auto const [a_values, a_status] = values_of<value_type_ const>(a);
    auto const [b_values, b_status] = values_of<value_type_ const>(b);
    std::size_t const dimensions = a_values.size() * dimensions_per_value<value_type_>();
    if (failed(a_status) || failed(b_status) || a_values.size() != b_values.size() ||
        !tight_square_metric_(metric, dimensions))
        return {{}, status_t::unexpected_dimensions_k};
    auto const call = [&a_values, &b_values, &metric, dimensions, &stream](auto kernel) {
        result_t result {};
        status_t const status = static_cast<status_t>(kernel(&a_values.data()->raw_, &b_values.data()->raw_,
                                                             metric.raw_values_data(), dimensions, &result.raw_,
                                                             stream.capabilities(), stream.get()));
        return expected<result_t> {result, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_mahalanobis_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_mahalanobis_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_mahalanobis_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_mahalanobis_bf16_best);
    else static_assert(false, "nk_mahalanobis has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_CURVED_HPP
