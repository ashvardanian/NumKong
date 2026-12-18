/**
 *  @file cpp/numkong/scalar.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief C++ verbs over the scalar math of @c c/numkong/scalar.h: square roots, fused
 *      multiply-add, saturating integer arithmetic and the total order of the narrow floats.
 *
 *  Each verb runs the multiversioned kernel the mask picks. The plain overloads take the default
 *  mask and return the value; the overloads taking a mask and a stream return an @c expected, which
 *  holds @c missing_kernel_k for a stream or for a mask without a CPU capability, as scalar kernels
 *  run on the CPU only.
 *
 *  @code{.cpp}
 *  nk::f32_t root = nk::sqrt(nk::f32_t {2.0f});
 *  int sign = nk::order(nk::f16_t::one(), nk::f16_t::zero());             // 1
 *  nk::i8_t clamped = nk::saturating_add(nk::i8_t {100}, nk::i8_t {100}); // 127
 *  @endcode
 */
#ifndef NUMKONG_SCALAR_HPP
#define NUMKONG_SCALAR_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <type_traits> // `std::is_same_v`

#include "numkong/scalar.h" // `nk_f32_sqrt_best`

#include "numkong/devices.hpp" // `default_capabilities`
#include "numkong/types.hpp"   // `a_numeric_dtype`

namespace ashvardanian::numkong {

/** The status of a scalar verb under an explicit mask and stream: scalar kernels run on the CPU. */
inline status_t scalar_status_(nk_capability_t capabilities, nk_stream_t stream) noexcept {
    bool const runs = !stream && (capabilities & nk_cap_cpus_k);
    return runs ? status_t::success_k : status_t::missing_kernel_k;
}

/**
 *  @brief The square root of @p value, from @c nk_f32_sqrt_best and its @c f64 and @c f16 twins.
 *  @param[in] value The operand.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The result, or @c missing_kernel_k for a @p stream or a mask without CPU capabilities.
 */
template <a_numeric_dtype scalar_type_>
expected<scalar_type_> sqrt(scalar_type_ value, nk_capability_t capabilities, nk_stream_t stream) noexcept {
    status_t const status = scalar_status_(capabilities, stream);
    if (failed(status)) return {scalar_type_ {}, status};
    auto const call = [&value, capabilities, status](auto kernel) {
        return expected<scalar_type_> {scalar_type_::from_raw(kernel(value.raw_, capabilities)), status};
    };
    if constexpr (std::is_same_v<scalar_type_, f32_t>) return call(nk_f32_sqrt_best);
    else if constexpr (std::is_same_v<scalar_type_, f64_t>) return call(nk_f64_sqrt_best);
    else if constexpr (std::is_same_v<scalar_type_, f16_t>) return call(nk_f16_sqrt_best);
    else static_assert(false, "nk_*_sqrt has no kernel for this dtype");
}

/** The square root of @p value under the default mask, never refused on a CPU. */
template <a_numeric_dtype scalar_type_>
scalar_type_ sqrt(scalar_type_ value) noexcept {
    auto const [root, status] = sqrt(value, default_capabilities(), nullptr);
    return root;
}

/**
 *  @brief The reciprocal square root of @p value, from @c nk_f32_rsqrt_best and its twins.
 *  @param[in] value The operand.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The result, or @c missing_kernel_k for a @p stream or a mask without CPU capabilities.
 */
template <a_numeric_dtype scalar_type_>
expected<scalar_type_> rsqrt(scalar_type_ value, nk_capability_t capabilities, nk_stream_t stream) noexcept {
    status_t const status = scalar_status_(capabilities, stream);
    if (failed(status)) return {scalar_type_ {}, status};
    auto const call = [&value, capabilities, status](auto kernel) {
        return expected<scalar_type_> {scalar_type_::from_raw(kernel(value.raw_, capabilities)), status};
    };
    if constexpr (std::is_same_v<scalar_type_, f32_t>) return call(nk_f32_rsqrt_best);
    else if constexpr (std::is_same_v<scalar_type_, f64_t>) return call(nk_f64_rsqrt_best);
    else if constexpr (std::is_same_v<scalar_type_, f16_t>) return call(nk_f16_rsqrt_best);
    else static_assert(false, "nk_*_rsqrt has no kernel for this dtype");
}

/** The reciprocal square root of @p value under the default mask, never refused on a CPU. */
template <a_numeric_dtype scalar_type_>
scalar_type_ rsqrt(scalar_type_ value) noexcept {
    auto const [inverse_root, status] = rsqrt(value, default_capabilities(), nullptr);
    return inverse_root;
}

/**
 *  @brief @p a × @p b + @p c rounded once, from @c nk_f32_fma_best and its twins.
 *  @param[in] a First factor.
 *  @param[in] b Second factor.
 *  @param[in] c Addend.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The result, or @c missing_kernel_k for a @p stream or a mask without CPU capabilities.
 */
template <a_numeric_dtype scalar_type_>
expected<scalar_type_> fma(scalar_type_ a, scalar_type_ b, scalar_type_ c, nk_capability_t capabilities,
                           nk_stream_t stream) noexcept {
    status_t const status = scalar_status_(capabilities, stream);
    if (failed(status)) return {scalar_type_ {}, status};
    auto const call = [&a, &b, &c, capabilities, status](auto kernel) {
        return expected<scalar_type_> {scalar_type_::from_raw(kernel(a.raw_, b.raw_, c.raw_, capabilities)), status};
    };
    if constexpr (std::is_same_v<scalar_type_, f32_t>) return call(nk_f32_fma_best);
    else if constexpr (std::is_same_v<scalar_type_, f64_t>) return call(nk_f64_fma_best);
    else if constexpr (std::is_same_v<scalar_type_, f16_t>) return call(nk_f16_fma_best);
    else static_assert(false, "nk_*_fma has no kernel for this dtype");
}

/** @p a × @p b + @p c rounded once under the default mask, never refused on a CPU. */
template <a_numeric_dtype scalar_type_>
scalar_type_ fma(scalar_type_ a, scalar_type_ b, scalar_type_ c) noexcept {
    auto const [fused, status] = fma(a, b, c, default_capabilities(), nullptr);
    return fused;
}

/**
 *  @brief @p a + @p b clamped to an integer range, from @c nk_i8_saturating_add_best and twins.
 *  @param[in] a First operand.
 *  @param[in] b Second operand.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The result, or @c missing_kernel_k for a @p stream or a mask without CPU capabilities.
 */
template <a_numeric_dtype scalar_type_>
expected<scalar_type_> saturating_add(scalar_type_ a, scalar_type_ b, nk_capability_t capabilities,
                                      nk_stream_t stream) noexcept {
    status_t const status = scalar_status_(capabilities, stream);
    if (failed(status)) return {scalar_type_ {}, status};
    auto const call = [&a, &b, capabilities, status](auto kernel) {
        return expected<scalar_type_> {scalar_type_::from_raw(kernel(a.raw_, b.raw_, capabilities)), status};
    };
    if constexpr (std::is_same_v<scalar_type_, u8_t>) return call(nk_u8_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, i8_t>) return call(nk_i8_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, u16_t>) return call(nk_u16_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, i16_t>) return call(nk_i16_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, u32_t>) return call(nk_u32_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, i32_t>) return call(nk_i32_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, u64_t>) return call(nk_u64_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, i64_t>) return call(nk_i64_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, i4x2_t>) return call(nk_i4x2_saturating_add_best);
    else if constexpr (std::is_same_v<scalar_type_, u4x2_t>) return call(nk_u4x2_saturating_add_best);
    else static_assert(false, "nk_*_saturating_add has no kernel for this dtype");
}

/** @p a + @p b clamped to an integer range under the default mask, never refused on a CPU. */
template <a_numeric_dtype scalar_type_>
scalar_type_ saturating_add(scalar_type_ a, scalar_type_ b) noexcept {
    auto const [sum, status] = saturating_add(a, b, default_capabilities(), nullptr);
    return sum;
}

/**
 *  @brief @p a × @p b clamped to an integer range, from @c nk_i8_saturating_mul_best and twins.
 *  @param[in] a First operand.
 *  @param[in] b Second operand.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The result, or @c missing_kernel_k for a @p stream or a mask without CPU capabilities.
 */
template <a_numeric_dtype scalar_type_>
expected<scalar_type_> saturating_mul(scalar_type_ a, scalar_type_ b, nk_capability_t capabilities,
                                      nk_stream_t stream) noexcept {
    status_t const status = scalar_status_(capabilities, stream);
    if (failed(status)) return {scalar_type_ {}, status};
    auto const call = [&a, &b, capabilities, status](auto kernel) {
        return expected<scalar_type_> {scalar_type_::from_raw(kernel(a.raw_, b.raw_, capabilities)), status};
    };
    if constexpr (std::is_same_v<scalar_type_, u8_t>) return call(nk_u8_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, i8_t>) return call(nk_i8_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, u16_t>) return call(nk_u16_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, i16_t>) return call(nk_i16_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, u32_t>) return call(nk_u32_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, i32_t>) return call(nk_i32_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, u64_t>) return call(nk_u64_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, i64_t>) return call(nk_i64_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, i4x2_t>) return call(nk_i4x2_saturating_mul_best);
    else if constexpr (std::is_same_v<scalar_type_, u4x2_t>) return call(nk_u4x2_saturating_mul_best);
    else static_assert(false, "nk_*_saturating_mul has no kernel for this dtype");
}

/** @p a × @p b clamped to an integer range under the default mask, never refused on a CPU. */
template <a_numeric_dtype scalar_type_>
scalar_type_ saturating_mul(scalar_type_ a, scalar_type_ b) noexcept {
    auto const [product, status] = saturating_mul(a, b, default_capabilities(), nullptr);
    return product;
}

/**
 *  @brief The total order of two narrow floats, -NaN < -Inf < ... < +Inf < +NaN, from
 *      @c nk_f16_order_best and its twins.
 *  @param[in] a First operand.
 *  @param[in] b Second operand.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return Negative, zero or positive, as @p a sorts before, with or after @p b, or
 *      @c missing_kernel_k for a @p stream or a mask without CPU capabilities.
 */
template <a_numeric_dtype scalar_type_>
expected<int> order(scalar_type_ a, scalar_type_ b, nk_capability_t capabilities, nk_stream_t stream) noexcept {
    status_t const status = scalar_status_(capabilities, stream);
    if (failed(status)) return {0, status};
    auto const call = [&a, &b, capabilities, status](auto kernel) {
        return expected<int> {kernel(a.raw_, b.raw_, capabilities), status};
    };
    if constexpr (std::is_same_v<scalar_type_, f16_t>) return call(nk_f16_order_best);
    else if constexpr (std::is_same_v<scalar_type_, bf16_t>) return call(nk_bf16_order_best);
    else if constexpr (std::is_same_v<scalar_type_, e4m3_t>) return call(nk_e4m3_order_best);
    else if constexpr (std::is_same_v<scalar_type_, e5m2_t>) return call(nk_e5m2_order_best);
    else if constexpr (std::is_same_v<scalar_type_, e2m3_t>) return call(nk_e2m3_order_best);
    else if constexpr (std::is_same_v<scalar_type_, e3m2_t>) return call(nk_e3m2_order_best);
    else static_assert(false, "nk_*_order has no kernel for this dtype");
}

/** The total order of @p a and @p b under the default mask, never refused on a CPU. */
template <a_numeric_dtype scalar_type_>
int order(scalar_type_ a, scalar_type_ b) noexcept {
    auto const [ordering, status] = order(a, b, default_capabilities(), nullptr);
    return ordering;
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_SCALAR_HPP
