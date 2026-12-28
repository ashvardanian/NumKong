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

#include "numkong/tensor.hpp"  // `values_of`
#include "numkong/types.hpp"   // `a_dtype`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/** The one result of @p kernel over two equally long vectors, plain or block-scaled. */
template <a_dtype dtype_, typename result_type_, nk_capability_t vendor_>
expected<result_type_> invoke_pairwise_(a_readable_vector_of<dtype_> auto const &a,
                                        a_readable_vector_of<dtype_> auto const &b, auto kernel,
                                        stream<vendor_> const &stream) noexcept {
    auto const [a_view, a_status] = view_of<dtype_, 1>(a);
    auto const [b_view, b_status] = view_of<dtype_, 1>(b);
    if (failed(a_status) || failed(b_status) || !a_view.is_packed() || !b_view.is_packed() ||
        a_view.extent(0) != b_view.extent(0) || (a_view.size() && (!a_view.data() || !b_view.data())))
        return {{}, status_t::unexpected_dimensions_k};
    result_type_ result {};
    nk_status_t const status = kernel(a_view.raw_values_data(), b_view.raw_values_data(), a_view.extent(0),
                                      &result.raw_, stream.capabilities(), stream.get());
    return {result, static_cast<status_t>(status)};
}

/**
 *  @brief Dot product: ⟨a,b⟩ = Σ aᵢ × bᵢ.
 *  @param[in] a First contiguous vector or rank-one scaled tensor view, filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The product, or zero for two empty vectors. Unequal lengths, incomplete values,
 *      unpacked planes and tensors of another rank return @c unexpected_dimensions_k.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          typename value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::dot_result_t> dot(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b,
                                                 stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&a, &b, &stream](auto kernel) {
        return invoke_pairwise_<value_type_, typename value_type_::dot_result_t>(a, b, kernel, stream);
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
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dot_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dot_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dot_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dot_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dot_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dot_mxfp8e5m2_best);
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
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The product, refusing like @c dot.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          a_plain_dtype value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::dot_result_t> vdot(a_type_ const &a, a_readable_vector_of<value_type_> auto const &b,
                                                  stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&a, &b, &stream](auto kernel) {
        return invoke_pairwise_<value_type_, typename value_type_::dot_result_t>(a, b, kernel, stream);
    };
    if constexpr (std::is_same_v<value_type_, f32c_t>) return call(nk_vdot_f32c_best);
    else if constexpr (std::is_same_v<value_type_, f64c_t>) return call(nk_vdot_f64c_best);
    else if constexpr (std::is_same_v<value_type_, f16c_t>) return call(nk_vdot_f16c_best);
    else if constexpr (std::is_same_v<value_type_, bf16c_t>) return call(nk_vdot_bf16c_best);
    else static_assert(false, "nk_vdot has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_DOT_HPP
