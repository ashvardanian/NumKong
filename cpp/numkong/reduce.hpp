/**
 *  @file cpp/numkong/reduce.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief Reduction kernels: moments (sum, sum-of-squares), minmax (min/max/indices).
 */
#ifndef NUMKONG_REDUCE_HPP
#define NUMKONG_REDUCE_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::byte`, `std::size_t`
#include <cstdint> // `std::uint32_t`

#include <concepts>    // `std::totally_ordered`
#include <type_traits> // `std::is_same_v`

#include "numkong/reduce.h" // `nk_reduce_moments_f64_best`

#include "numkong/tensor.hpp" // `a_vector_operand`
#include "numkong/types.hpp"  // `failed`
#include "numkong/vector.hpp" // `view`
#include "numkong/devices.hpp" // `default_capabilities`
#include "numkong/scalar.hpp"  // `saturating_add`, `order`

namespace ashvardanian::numkong {

#pragma region Tensor Reduction Helpers

/** Result of detecting how many trailing dimensions form a single arithmetic progression:
 *  @c tail_dims collapsible trailing dimensions, @c element_count product of collapsed extents,
 *  @c stride absolute stride of the innermost collapsed dimension. */
struct uniform_stride_tail_result_t_ {
    std::size_t tail_dims;
    std::size_t element_count;
    std::size_t stride;
};

/**
 *  @brief Detects trailing dimensions where <tt>stride[i] == stride[i+1] * extent[i+1]</tt>.
 *
 *  When this holds, the tail is a single strided sequence and can be passed to a SIMD kernel in one
 *  call with @c element_count and @c stride.
 */
template <typename value_type_, std::size_t max_rank_>
uniform_stride_tail_result_t_ uniform_stride_tail_(tensor_view<value_type_, max_rank_> input) noexcept {
    if constexpr (dimensions_per_value<value_type_>() > 1) return {0, 0, 0};
    std::size_t const rank = input.rank();
    if (rank == 0) return {0, 1, sizeof(value_type_)};
    std::size_t tail = 1;
    std::ptrdiff_t const innermost_stride = input.stride_bytes(rank - 1);
    std::ptrdiff_t expected_stride = innermost_stride;
    for (std::size_t i = rank - 1; i > 0; --i) {
        expected_stride *= static_cast<std::ptrdiff_t>(input.extent(i));
        if (input.stride_bytes(i - 1) != expected_stride) break;
        ++tail;
    }
    std::size_t count = 1;
    for (std::size_t i = rank - tail; i < rank; ++i) count *= input.extent(i);
    return {tail, count, static_cast<std::size_t>(innermost_stride < 0 ? -innermost_stride : innermost_stride)};
}

/** Collapses trailing <tt>tail.tail_dims</tt> dimensions into one, preserving outer dims and strides. */
template <typename value_type_, std::size_t max_rank_>
tensor_view<value_type_, max_rank_> collapse_uniform_tail_(tensor_view<value_type_, max_rank_> input,
                                                           uniform_stride_tail_result_t_ const &tail) noexcept {
    shape_storage_<max_rank_> s;
    s.rank = input.rank() - tail.tail_dims + 1;
    for (std::size_t i = 0; i + tail.tail_dims < input.rank(); ++i) {
        s.extents[i] = input.extent(i);
        s.strides[i] = input.stride_bytes(i);
    }
    s.extents[s.rank - 1] = tail.element_count;
    s.strides[s.rank - 1] = input.stride_bytes(input.rank() - 1);
    return {input.byte_data(), s};
}

/** Normalize a fully-collapsed tail for SIMD kernel consumption, handling negative strides. */
template <typename value_type_, std::size_t max_rank_>
normalized_rank1_lane_<value_type_, max_rank_> normalize_rank1_lane_from_tail_(
    tensor_view<value_type_, max_rank_> input, uniform_stride_tail_result_t_ const &tail) noexcept {
    normalized_rank1_lane_<value_type_, max_rank_> lane;
    lane.count = tail.element_count;
    lane.stride = tail.stride;
    std::ptrdiff_t const innermost_stride = input.stride_bytes(input.rank() - 1);
    if (innermost_stride >= 0) {
        lane.data = input.data();
        lane.reversed = false;
    }
    else {
        lane.data = reinterpret_cast<value_type_ const *>(
            input.byte_data() + static_cast<std::ptrdiff_t>(lane.count - 1) * innermost_stride);
        lane.reversed = true;
    }
    return lane;
}

template <a_numeric_dtype value_type_, std::size_t max_rank_, typename result_type_, typename lane_kernel_>
status_t reduce_rank1_moments_(tensor_view<value_type_, max_rank_> input, result_type_ &result,
                               lane_kernel_ &&lane_kernel) noexcept {
    if (input.rank() != 1 || input.byte_data() == nullptr) return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(input) || !can_reduce_rank1_with_kernel_(input)) return status_t::misaligned_k;
    normalized_rank1_lane_<value_type_, max_rank_> lane = normalize_rank1_lane_(input);
    return lane_kernel(lane.data, lane.count, lane.stride, result);
}

template <a_numeric_dtype value_type_, std::size_t max_rank_, typename result_type_, typename lane_kernel_>
status_t reduce_rank1_minmax_(tensor_view<value_type_, max_rank_> input, result_type_ &result,
                              lane_kernel_ &&lane_kernel) noexcept {
    if (input.rank() != 1 || input.byte_data() == nullptr) return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(input) || !can_reduce_rank1_with_kernel_(input)) return status_t::misaligned_k;
    normalized_rank1_lane_<value_type_, max_rank_> lane = normalize_rank1_lane_(input);
    if (status_t status = lane_kernel(lane.data, lane.count, lane.stride, result); failed(status)) return status;
    if (lane.reversed && result.min_index != NUMKONG_SIZE_MAX) {
        result.min_index = lane.count - 1 - result.min_index;
        result.max_index = lane.count - 1 - result.max_index;
    }
    return status_t::success_k;
}

#pragma endregion Tensor Reduction Helpers

#pragma region Scalar Reductions

/** Whether @p a sorts before @p b: the order kernel for a narrow float, the type's own comparison
 *  otherwise. Slice results return to the host, so it combines them under the CPU mask. */
template <typename value_type_>
expected<bool> sorts_before_(value_type_ a, value_type_ b) noexcept {
    return {a < b, status_t::success_k};
}

/** @copydoc sorts_before_ */
template <typename value_type_>
    requires(!std::totally_ordered<value_type_>)
expected<bool> sorts_before_(value_type_ a, value_type_ b) noexcept {
    auto const [ordering, status] = order(a, b, default_capabilities(), nullptr);
    return {ordering < 0, status};
}

/** @p a + @p b clamped to the range of @p sum_type_ on the host: the saturating-add kernel for an
 *  integer sum, the clamp of a floating one otherwise. */
template <typename sum_type_>
expected<sum_type_> saturating_sum_(sum_type_ a, sum_type_ b) noexcept {
    if constexpr (is_integral_dtype<sum_type_>()) return saturating_add(a, b, default_capabilities(), nullptr);
    else return {a.saturating_add(b), status_t::success_k};
}

/**
 *  @brief Computes sum and sum of squares in a single pass: sum = Σ dataᵢ, sumsq = Σ dataᵢ².
 *  @param[in] input A run or a tensor of any rank, strided or not; an empty one gives zeros.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The pair of sums, @c unexpected_dimensions_k for a run ending mid-value, or
 *      @c misaligned_k for an unsupported layout or a sub-byte lane whose step is not a whole byte.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<moments_result<typename value_type_::reduce_moments_sum_t, typename value_type_::reduce_moments_sumsq_t>>
moments(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
        nk_stream_t stream = nullptr) noexcept {
    using result_t =
        moments_result<typename value_type_::reduce_moments_sum_t, typename value_type_::reduce_moments_sumsq_t>;
    auto const [view, view_status] = view_of<value_type_>(input);
    result_t result {};
    if (failed(view_status)) return {result, status_t::unexpected_dimensions_k};
    if (view.empty() || view.numel() == 0) return {result, status_t::success_k};
    auto const call = [capabilities, stream, &view, &result](auto kernel) -> expected<result_t> {
        auto const run_lane = [kernel, capabilities, stream](value_type_ const *data, std::size_t count,
                                                             std::size_t stride, result_t &lane_result) {
            return static_cast<status_t>(kernel(&data->raw_, count, stride, &lane_result.sum.raw_,
                                                &lane_result.sumsq.raw_, capabilities, stream));
        };
        if (view.rank() == 0) {
            status_t const status = run_lane(view.data(), 1, sizeof(value_type_), result);
            return {result, status};
        }
        if (!tensor_layout_supported_(view)) return {result, status_t::misaligned_k};
        uniform_stride_tail_result_t_ const tail = uniform_stride_tail_(view);
        if (tail.tail_dims == view.rank()) {
            normalized_rank1_lane_<value_type_, 8> lane = normalize_rank1_lane_from_tail_<value_type_, 8>(view, tail);
            status_t const status = run_lane(lane.data, lane.count, lane.stride, result);
            return {result, status};
        }
        if (tail.tail_dims >= 2) return moments<value_type_>(collapse_uniform_tail_(view, tail), capabilities, stream);
        if (view.rank() == 1) {
            status_t const status = reduce_rank1_moments_(view, result, run_lane);
            return {result, status};
        }
        for (std::size_t i = 0; i < view.extent(0); ++i) {
            auto const [slice_result, slice_status] = moments<value_type_>(
                view.slice_leading(static_cast<std::ptrdiff_t>(i)), capabilities, stream);
            if (failed(slice_status)) return {result, slice_status};
            auto const [sum, sum_status] = saturating_sum_(result.sum, slice_result.sum);
            auto const [sumsq, sumsq_status] = saturating_sum_(result.sumsq, slice_result.sumsq);
            if (failed(sum_status) || failed(sumsq_status))
                return {result, failed(sum_status) ? sum_status : sumsq_status};
            result.sum = sum, result.sumsq = sumsq;
        }
        return {result, status_t::success_k};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_reduce_moments_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_reduce_moments_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_reduce_moments_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_reduce_moments_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_reduce_moments_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_reduce_moments_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_reduce_moments_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_reduce_moments_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_reduce_moments_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_reduce_moments_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_reduce_moments_u4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_reduce_moments_u1_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_reduce_moments_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_reduce_moments_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_reduce_moments_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_reduce_moments_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_reduce_moments_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_reduce_moments_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_reduce_moments_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_reduce_moments_u64_best);
    else static_assert(false, "nk_reduce_moments has no kernel for this dtype");
}

/**
 *  @brief Finds the minimum and maximum elements with their flat indices in a single pass.
 *  @param[in] input A run or a tensor of any rank, strided or not.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 *  @return The values and indices, @c NUMKONG_SIZE_MAX indices for an empty @p input or when every
 *      value is NaN, which no minimum or maximum can index; failing like @c moments.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<minmax_result<typename value_type_::reduce_minmax_value_t>> minmax(
    input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
    nk_stream_t stream = nullptr) noexcept {
    using result_t = minmax_result<typename value_type_::reduce_minmax_value_t>;
    static_assert(sizeof(std::size_t) == sizeof(nk_size_t),
                  "kernels report offsets as nk_size_t, which the cast into std::size_t must carry without truncation");
    auto const [view, view_status] = view_of<value_type_>(input);
    result_t result {{}, NUMKONG_SIZE_MAX, {}, NUMKONG_SIZE_MAX};
    if (failed(view_status)) return {result, status_t::unexpected_dimensions_k};
    if (view.empty() || view.numel() == 0) return {result, status_t::success_k};
    auto const call = [capabilities, stream, &view, &result](auto kernel) -> expected<result_t> {
        auto const run_lane = [kernel, capabilities, stream](value_type_ const *data, std::size_t count,
                                                             std::size_t stride, result_t &lane_result) {
            nk_size_t min_offset = NUMKONG_SIZE_MAX, max_offset = NUMKONG_SIZE_MAX;
            status_t const status = static_cast<status_t>(
                kernel(&data->raw_, count, stride, &lane_result.min_value.raw_, &min_offset,
                       &lane_result.max_value.raw_, &max_offset, capabilities, stream));
            if (succeeded(status))
                lane_result.min_index = static_cast<std::size_t>(min_offset),
                lane_result.max_index = static_cast<std::size_t>(max_offset);
            return status;
        };
        if (view.rank() == 0) {
            status_t const status = run_lane(view.data(), 1, sizeof(value_type_), result);
            return {result, status};
        }
        if (!tensor_layout_supported_(view)) return {result, status_t::misaligned_k};
        uniform_stride_tail_result_t_ const tail = uniform_stride_tail_(view);
        if (tail.tail_dims == view.rank()) {
            normalized_rank1_lane_<value_type_, 8> lane = normalize_rank1_lane_from_tail_<value_type_, 8>(view, tail);
            status_t const status = run_lane(lane.data, lane.count, lane.stride, result);
            if (failed(status)) return {result, status};
            if (lane.reversed && result.min_index != NUMKONG_SIZE_MAX) {
                result.min_index = tail.element_count - 1 - result.min_index;
                result.max_index = tail.element_count - 1 - result.max_index;
            }
            return {result, status_t::success_k};
        }
        if (tail.tail_dims >= 2) return minmax<value_type_>(collapse_uniform_tail_(view, tail), capabilities, stream);
        if (view.rank() == 1) {
            status_t const status = reduce_rank1_minmax_(view, result, run_lane);
            return {result, status};
        }
        auto const [first_result, first_status] = minmax<value_type_>(view.slice_leading(0), capabilities, stream);
        if (failed(first_status)) return {first_result, first_status};
        result = first_result;
        std::size_t base = 0;
        for (std::size_t i = 1; i < view.extent(0); ++i) {
            tensor_view<value_type_> slice = view.slice_leading(static_cast<std::ptrdiff_t>(i));
            base += slice.numel();
            auto const [slice_result, slice_status] = minmax<value_type_>(slice, capabilities, stream);
            if (failed(slice_status)) return {result, slice_status};
            if (slice_result.min_index == NUMKONG_SIZE_MAX) continue;
            auto const [lower, lower_status] = sorts_before_(slice_result.min_value, result.min_value);
            auto const [higher, higher_status] = sorts_before_(result.max_value, slice_result.max_value);
            if (failed(lower_status) || failed(higher_status))
                return {result, failed(lower_status) ? lower_status : higher_status};
            if (result.min_index == NUMKONG_SIZE_MAX || lower)
                result.min_value = slice_result.min_value, result.min_index = base + slice_result.min_index;
            if (result.max_index == NUMKONG_SIZE_MAX || higher)
                result.max_value = slice_result.max_value, result.max_index = base + slice_result.max_index;
        }
        return {result, status_t::success_k};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_reduce_minmax_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_reduce_minmax_f32_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_reduce_minmax_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_reduce_minmax_u8_best);
    else if constexpr (std::is_same_v<value_type_, i16_t>) return call(nk_reduce_minmax_i16_best);
    else if constexpr (std::is_same_v<value_type_, u16_t>) return call(nk_reduce_minmax_u16_best);
    else if constexpr (std::is_same_v<value_type_, i32_t>) return call(nk_reduce_minmax_i32_best);
    else if constexpr (std::is_same_v<value_type_, u32_t>) return call(nk_reduce_minmax_u32_best);
    else if constexpr (std::is_same_v<value_type_, i64_t>) return call(nk_reduce_minmax_i64_best);
    else if constexpr (std::is_same_v<value_type_, u64_t>) return call(nk_reduce_minmax_u64_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_reduce_minmax_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_reduce_minmax_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_reduce_minmax_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_reduce_minmax_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_reduce_minmax_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_reduce_minmax_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_reduce_minmax_i4_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_reduce_minmax_u4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_reduce_minmax_u1_best);
    else static_assert(false, "nk_reduce_minmax has no kernel for this dtype");
}

/** Σ of all elements; fails like @c moments. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<typename value_type_::reduce_moments_sum_t> sum(input_type_ const &input,
                                                         nk_capability_t capabilities = default_capabilities(),
                                                         nk_stream_t stream = nullptr) noexcept {
    auto const [result, status] = moments<value_type_>(input, capabilities, stream);
    return {result.sum, status};
}

/** The minimum element value; fails like @c moments. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<typename value_type_::reduce_minmax_value_t>(min)(input_type_ const &input,
                                                           nk_capability_t capabilities = default_capabilities(),
                                                           nk_stream_t stream = nullptr) noexcept {
    auto const [result, status] = minmax<value_type_>(input, capabilities, stream);
    return {result.min_value, status};
}

/** The maximum element value; fails like @c moments. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<typename value_type_::reduce_minmax_value_t>(max)(input_type_ const &input,
                                                           nk_capability_t capabilities = default_capabilities(),
                                                           nk_stream_t stream = nullptr) noexcept {
    auto const [result, status] = minmax<value_type_>(input, capabilities, stream);
    return {result.max_value, status};
}

/** Flat index of the minimum element; fails like @c moments. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<std::size_t> argmin(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
                             nk_stream_t stream = nullptr) noexcept {
    auto const [result, status] = minmax<value_type_>(input, capabilities, stream);
    return {result.min_index, status};
}

/** Flat index of the maximum element; fails like @c moments. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
expected<std::size_t> argmax(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
                             nk_stream_t stream = nullptr) noexcept {
    auto const [result, status] = minmax<value_type_>(input, capabilities, stream);
    return {result.max_index, status};
}

/** Population count of packed bits by @c nk_reduce_moments_u1_best, or 0 for an empty @p input. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
    requires std::is_same_v<value_type_, u1x8_t>
expected<u64_t> popcount(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
                         nk_stream_t stream = nullptr) noexcept {
    return sum<value_type_>(input, capabilities, stream);
}

/** Whether any packed bit is set, suffixed @c _set to avoid the @c all slice marker of
 *  <tt>vector.hpp</tt>. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
    requires std::is_same_v<value_type_, u1x8_t>
expected<bool> any_set(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
                       nk_stream_t stream = nullptr) noexcept {
    auto const [count, status] = popcount<value_type_>(input, capabilities, stream);
    return {count.raw_ != 0, status};
}

/** Whether no packed bit is set. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
    requires std::is_same_v<value_type_, u1x8_t>
expected<bool> none_set(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
                        nk_stream_t stream = nullptr) noexcept {
    auto const [count, status] = popcount<value_type_>(input, capabilities, stream);
    return {count.raw_ == 0, status};
}

/** Whether every packed bit is set. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>>
    requires std::is_same_v<value_type_, u1x8_t>
expected<bool> all_set(input_type_ const &input, nk_capability_t capabilities = default_capabilities(),
                       nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return {false, status_t::unexpected_dimensions_k};
    auto const [count, status] = popcount<value_type_>(input, capabilities, stream);
    return {count.raw_ == view.numel(), status};
}

#pragma endregion Scalar Reductions

#pragma region Axis Reductions

template <typename result_type_, typename output_type_>
void store_reduced_(result_type_ const &result, output_type_ &&output) noexcept {
    output = result;
}

template <typename sum_type_, typename sumsq_type_, typename sums_type_, typename sumsqs_type_>
void store_reduced_(moments_result<sum_type_, sumsq_type_> const &result, sums_type_ &&sum,
                    sumsqs_type_ &&sumsq) noexcept {
    sum = result.sum;
    sumsq = result.sumsq;
}

template <typename value_type_, typename mins_type_, typename maxs_type_>
void store_reduced_(minmax_result<value_type_> const &result, mins_type_ &&min, maxs_type_ &&max) noexcept {
    min = result.min_value;
    max = result.max_value;
}

template <a_numeric_dtype value_type_, std::size_t max_rank_, typename output_value_type_, std::size_t output_rank_,
          typename reduce_type_, typename... rest_type_>
status_t reduce_axis_(tensor_view<value_type_, max_rank_> input, std::size_t axis, reduce_type_ reduce,
                      tensor_span<output_value_type_, output_rank_> first, rest_type_... rest) noexcept {
    if (axis >= input.rank()) return status_t::unexpected_dimensions_k;
    if (input.empty())
        return first.empty() && (rest.empty() && ...) ? status_t::success_k : status_t::unexpected_dimensions_k;
    shape_storage_<max_rank_> const shape = reduced_shape_<output_value_type_>(
        input.shape(), axis, first.rank() == input.rank() ? keep_dims_k : collapse_dims_k);
    auto const matches = [&shape]<typename output_type_>(output_type_ const &output) {
        if (output.empty() || output.rank() != shape.rank) return false;
        for (std::size_t i = 0; i < shape.rank; ++i)
            if (output.extent(i) != shape.extents[i]) return false;
        return true;
    };
    if (!matches(first) || !(matches(rest) && ...)) return status_t::unexpected_dimensions_k;
    if constexpr (dimensions_per_value<value_type_>() > 1)
        if (axis + 1 != input.rank()) return status_t::misaligned_k;
    return for_each_axis_lane_(
        input, axis, [&reduce, &first, &rest...](tensor_view<value_type_, max_rank_> lane, std::size_t index) {
            auto const [result, status] = reduce(lane);
            if (failed(status)) return status;
            store_reduced_(result, first[index], rest[index]...);
            return status;
        });
}

/** Σ along one axis into a span with that axis removed or reduced to length one.
 *  An invalid axis or shape returns @c unexpected_dimensions_k.
 *  An unsupported layout returns @c misaligned_k.
 *  Sub-byte inputs reduce only along the last axis. An empty input requires an empty output. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t sum(input_type_ const &input, std::size_t axis,
             tensor_span<typename value_type_::reduce_moments_sum_t, output_rank_> sums,
             nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::sum<value_type_>(lane, capabilities, stream);
        },
        sums);
}

/** Σxᵢ and Σxᵢ² per slice into matching spans. Fails like the axis @c sum. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t moments(input_type_ const &input, std::size_t axis,
                 tensor_span<typename value_type_::reduce_moments_sum_t, output_rank_> sums,
                 tensor_span<typename value_type_::reduce_moments_sumsq_t, output_rank_> sumsqs,
                 nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::moments<value_type_>(lane, capabilities, stream);
        },
        sums, sumsqs);
}

/** Min and max values along an axis into matching spans. Fails like the axis @c sum. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t minmax(input_type_ const &input, std::size_t axis,
                tensor_span<typename value_type_::reduce_minmax_value_t, output_rank_> mins,
                tensor_span<typename value_type_::reduce_minmax_value_t, output_rank_> maxs,
                nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::minmax<value_type_>(lane, capabilities, stream);
        },
        mins, maxs);
}

/** Argmin along an axis. Fails like @c sum, with @c missing_kernel_k for sub-byte inputs. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t argmin(input_type_ const &input, std::size_t axis, tensor_span<std::size_t, output_rank_> indices,
                nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        if (!view.empty() && axis < view.rank()) return status_t::missing_kernel_k;
    }
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::argmin<value_type_>(lane, capabilities, stream);
        },
        indices);
}

/** Argmax along an axis. Fails like @c argmin. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t argmax(input_type_ const &input, std::size_t axis, tensor_span<std::size_t, output_rank_> indices,
                nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        if (!view.empty() && axis < view.rank()) return status_t::missing_kernel_k;
    }
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::argmax<value_type_>(lane, capabilities, stream);
        },
        indices);
}

/** Min along an axis. Fails like the axis @c minmax. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t(min)(input_type_ const &input, std::size_t axis,
              tensor_span<typename value_type_::reduce_minmax_value_t, output_rank_> mins,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::min<value_type_>(lane, capabilities, stream);
        },
        mins);
}

/** Max along an axis. Fails like the axis @c minmax. */
template <typename dtype_ = void, a_vector_operand<dtype_> input_type_,
          typename value_type_ = dtype_of<input_type_, dtype_>, std::size_t output_rank_>
status_t(max)(input_type_ const &input, std::size_t axis,
              tensor_span<typename value_type_::reduce_minmax_value_t, output_rank_> maxs,
              nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    auto const [view, view_status] = view_of<value_type_>(input);
    if (failed(view_status)) return status_t::unexpected_dimensions_k;
    return reduce_axis_(
        view, axis,
        [capabilities, stream](tensor_view<value_type_> lane) {
            return numkong::max<value_type_>(lane, capabilities, stream);
        },
        maxs);
}

#pragma endregion Axis Reductions

} // namespace ashvardanian::numkong

#endif // NUMKONG_REDUCE_HPP
