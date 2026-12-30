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

#include <type_traits> // `std::is_same_v`

#include "numkong/spatial.h" // `nk_euclidean_f64_best`

#include "numkong/dot.hpp"     // `invoke_pairwise_`
#include "numkong/types.hpp"   // `a_dtype`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/**
 *  @brief L₂ (Euclidean) distance: √Σ(aᵢ − bᵢ)².
 *  @param[in] a First contiguous vector or rank-one scaled tensor view, filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The distance, or zero for two empty vectors. Unequal lengths, incomplete values,
 *      unpacked planes and tensors of another rank return @c unexpected_dimensions_k.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          typename value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::euclidean_output_t> euclidean(a_type_ const &a,
                                                             a_readable_vector_of<value_type_> auto const &b,
                                                             stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&a, &b, &stream](auto kernel) {
        return invoke_pairwise_<value_type_, typename value_type_::euclidean_output_t>(a, b, kernel, stream);
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_euclidean_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_euclidean_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_euclidean_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_euclidean_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_euclidean_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_euclidean_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_euclidean_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_euclidean_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_euclidean_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_euclidean_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_euclidean_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_euclidean_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_euclidean_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_euclidean_mxfp8e5m2_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_euclidean_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_euclidean_u8_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_euclidean_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_euclidean_u4_best);
    else static_assert(false, "nk_euclidean has no kernel for this dtype");
}

/**
 *  @brief Squared L₂ distance: Σ(aᵢ − bᵢ)².
 *  @param[in] a First contiguous vector or rank-one scaled tensor view, filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The distance, refusing like @c euclidean.
 *  @note E2M1 dimensions fill pairs and U1 bits fill octets.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          typename value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::sqeuclidean_output_t> sqeuclidean(a_type_ const &a,
                                                                 a_readable_vector_of<value_type_> auto const &b,
                                                                 stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&a, &b, &stream](auto kernel) {
        return invoke_pairwise_<value_type_, typename value_type_::sqeuclidean_output_t>(a, b, kernel, stream);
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
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_sqeuclidean_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_sqeuclidean_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_sqeuclidean_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_sqeuclidean_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_sqeuclidean_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_sqeuclidean_mxfp8e5m2_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_sqeuclidean_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_sqeuclidean_u8_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_sqeuclidean_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_sqeuclidean_u4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_sqeuclidean_u1_best);
    else static_assert(false, "nk_sqeuclidean has no kernel for this dtype");
}

/**
 *  @brief Angular (cosine) distance: 1 − ⟨a,b⟩ / (‖a‖ × ‖b‖).
 *  @param[in] a First contiguous vector or rank-one scaled tensor view, filling whole values.
 *  @param[in] b Second input vector, of as many dimensions as @p a.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return The distance, refusing like @c euclidean.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_vector_of<dtype_> a_type_,
          typename value_type_ = dtype_of<a_type_, dtype_>, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<typename value_type_::angular_output_t> angular(a_type_ const &a,
                                                         a_readable_vector_of<value_type_> auto const &b,
                                                         stream<vendor_> const &stream = {}) noexcept {
    auto const call = [&a, &b, &stream](auto kernel) {
        return invoke_pairwise_<value_type_, typename value_type_::angular_output_t>(a, b, kernel, stream);
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_angular_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_angular_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_angular_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_angular_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_angular_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_angular_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_angular_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_angular_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_angular_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_angular_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_angular_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_angular_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_angular_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_angular_mxfp8e5m2_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_angular_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_angular_u8_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_angular_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_angular_u4_best);
    else static_assert(false, "nk_angular has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SPATIAL_HPP
