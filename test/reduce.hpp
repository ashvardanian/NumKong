/**
 *  @file test/reduce.hpp
 *  @author Ash Vardanian
 *  @date October 1, 2026
 *  @brief Backend-neutral reduction scenarios, run on the host and on devices alike.
 *
 *  Every scenario is a template over the input type and a backend owning where the operands live
 *  and when results become readable, @c host_backend_t by default. Inputs sit a random number of
 *  bytes apart, aligned or not.
 */
#pragma once
#ifndef NUMKONG_TEST_REDUCE_HPP
#define NUMKONG_TEST_REDUCE_HPP

#include <cmath>   // `std::ldexp`, `std::ilogb`
#include <cstddef> // `std::ptrdiff_t`
#include <cstring> // `std::memcpy`

#include <initializer_list> // `std::initializer_list`
#include <iterator>         // `std::back_inserter`
#include <limits>           // `std::numeric_limits`
#include <optional>         // `std::optional`
#include <string>           // `std::string`
#include <string_view>      // `std::string_view`
#include <vector>           // `std::vector`

#include <fmt/ranges.h> // `std::vector` through `{}`

#include "numkong/reduce.hpp" // `nk::moments`, `nk::minmax`

#include "harness.hpp" // `error_stats_t`

namespace ashvardanian::numkong::test {

/** Reads the storage value holding logical dimension @p index, even when an odd stride
 *  misaligns it. */
template <typename input_type_>
input_type_ reduction_value(nk::vector_view<input_type_> input, std::size_t index) noexcept {
    std::size_t const storage_index = index / nk::dimensions_per_value<input_type_>();
    input_type_ value;
    std::memcpy(&value, input.byte_data() + static_cast<std::ptrdiff_t>(storage_index) * input.stride_bytes(),
                sizeof(value));
    return value;
}

/** Σᵢ xᵢ and Σᵢ xᵢ² over the logical dimensions of @p input, in their original order.
 *  The view unpacks sub-byte dimensions and skips the padding between storage values.
 *  The two sums saturate independently in their respective integer result types. Floating
 *  reductions track both sums at the reference precision of @p input_type_, the sum in units of
 *  the largest finite input's power of two, so it overflows only where the exact sum does. */
template <typename input_type_>
nk::moments_result<bounded_reference_for<input_type_, typename input_type_::reduce_moments_sum_t>,
                   bounded_reference_for<input_type_, typename input_type_::reduce_moments_sumsq_t>>
moments_reference(nk::vector_view<input_type_> input) noexcept {
    using sum_t = bounded_reference_for<input_type_, typename input_type_::reduce_moments_sum_t>;
    using sumsq_t = bounded_reference_for<input_type_, typename input_type_::reduce_moments_sumsq_t>;
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    nk::moments_result<sum_t, sumsq_t> result;
    int exponent = 0;
    if constexpr (!nk::is_integral_dtype<sum_t>()) {
        double largest = 0;
        for (std::size_t i = 0; i < input.size(); ++i) {
            input_type_ const storage = reduction_value(input, i);
            double const value = to_double(nk::dimension_at_<input_type_>(&storage, i % dims_per_value));
            if (std::isfinite(value)) largest = nk::max_of(largest, std::fabs(value));
        }
        exponent = largest >= 1 ? std::ilogb(largest) : 0;
    }
    for (std::size_t i = 0; i < input.size(); ++i) {
        input_type_ const storage = reduction_value(input, i);
        auto const value = nk::dimension_at_<input_type_>(&storage, i % dims_per_value);
        if constexpr (nk::is_integral_dtype<sum_t>()) result.sum = saturating_add_reference(result.sum, value);
        else result.sum = result.sum + sum_t(value) * sum_t(std::ldexp(1.0, -exponent));
        result.sumsq = saturating_fma_reference(value, value, result.sumsq);
    }
    if constexpr (!nk::is_integral_dtype<sum_t>()) result.sum = result.sum * sum_t(std::ldexp(1.0, exponent));
    return result;
}

/** The smallest and largest values of @p input and the first logical index attaining each.
 *  The first non-NaN value takes both positions, even when it is an infinity. Later NaNs are
 *  ignored. An all-NaN run leaves both positions at @c NUMKONG_SIZE_MAX and both values at
 *  the initial extremes of the result type. */
template <typename in_type_>
nk::minmax_result<typename in_type_::reduce_minmax_value_t> minmax_reference(nk::vector_view<in_type_> input) noexcept {
    using minmax_type_ = typename in_type_::reduce_minmax_value_t;
    std::size_t const dims_per_value = nk::dimensions_per_value<in_type_>();
    std::size_t min_offset = NUMKONG_SIZE_MAX, max_offset = NUMKONG_SIZE_MAX;
    minmax_type_ best_min = nk::finite_max<minmax_type_>(), best_max = nk::finite_min<minmax_type_>();
    if constexpr (nk::an_infinity_capable_dtype<minmax_type_>)
        best_min = minmax_type_::positive_infinity(), best_max = minmax_type_::negative_infinity();
    for (std::size_t i = 0; i < input.size(); ++i) {
        in_type_ const storage = reduction_value(input, i);
        minmax_type_ const value(nk::dimension_at_<in_type_>(&storage, i % dims_per_value));
        if (nk::is_nan(value)) continue;
        if (min_offset == NUMKONG_SIZE_MAX || sorts_before_reference(value, best_min)) best_min = value, min_offset = i;
        if (max_offset == NUMKONG_SIZE_MAX || sorts_before_reference(best_max, value)) best_max = value, max_offset = i;
    }
    return nk::minmax_result<minmax_type_> {best_min, min_offset, best_max, max_offset};
}

/** The widest stride, in bytes, that moments and minmax cases read random values at. */
constexpr std::size_t max_stride_k = 50;

/** The values one moments case sums. */
enum class moments_values_t {

    /** Drawn from the configured distribution. */
    random_k,

    /** The case's head and tail around a body of one repeated value. */
    placed_k,
};

inline std::string_view format_as(moments_values_t values) noexcept {
    return values == moments_values_t::random_k ? "random" : "placed";
}

/** One case: Σᵢ xᵢ and Σᵢ xᵢ² over @c count dimensions, @c stride bytes apart in a buffer that
 *  ends at the last value, so a kernel reading past it trips the sanitizers. */
struct moments_case_t {

    /** The values summed. */
    moments_values_t values;

    /** Logical dimensions summed. */
    std::size_t count;

    /** Bytes between consecutive storage values, odd ones misaligning multi-byte types. */
    std::size_t stride;

    /** The placed value between the head and the tail. */
    double body = 0;

    /** The first placed values. */
    std::vector<double> head {};

    /** The last placed values. */
    std::vector<double> tail {};

    /** The IEEE sums the kernel must return exactly, or none to judge by @c moments_reference. */
    std::optional<nk::moments_result<double, double>> exact {};
};

/** The row a failed moments case prints, like "4 placed values 2 bytes apart, head [1, 2], body 0,
 *  tail []". */
inline std::string format_as(moments_case_t const &test_case) {
    std::string row = fmt::format("{} {} values {} bytes apart", test_case.count, test_case.values, test_case.stride);
    if (test_case.values == moments_values_t::placed_k)
        fmt::format_to(std::back_inserter(row), ", head {}, body {}, tail {}", test_case.head, test_case.body,
                       test_case.tail);
    return row;
}

/** One moments case: the kernel's sums exactly as the case expects them, or within the error bound
 *  of @c moments_reference over the same view. */
template <typename input_type_, typename backend_type_>
void check_moments_case(error_stats_t &stats, backend_type_ &backend,
                        typename input_type_::reduce_moments_kernel_t kernel, split_mix_generator_t &generator,
                        moments_case_t const &test_case) {
    using sum_t = typename input_type_::reduce_moments_sum_t;
    using sumsq_t = typename input_type_::reduce_moments_sumsq_t;
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    std::size_t const values = test_case.count / dims_per_value;
    std::size_t const bytes = (values - 1) * test_case.stride + sizeof(input_type_);
    auto buffer = make_vector<input_type_>(backend, nk::divide_round_up(bytes, sizeof(input_type_)) * dims_per_value);
    auto sum = make_vector<sum_t>(backend, 1);
    auto sumsq = make_vector<sumsq_t>(backend, 1);
    if (test_case.values == moments_values_t::random_k) fill_random(generator, buffer);
    else if constexpr (nk::dimensions_per_value<input_type_>() == 1) {
        auto *const storage = buffer.span().byte_data();
        std::size_t const tail_start = values - test_case.tail.size();
        for (std::size_t index = 0; index != values; ++index) {
            double const placed = index < test_case.head.size() ? test_case.head[index]
                                  : index >= tail_start         ? test_case.tail[index - tail_start]
                                                                : test_case.body;
            input_type_ const value = narrow<input_type_>(placed);
            std::memcpy(storage + index * test_case.stride, &value, sizeof(value));
        }
    }
    nk::vector_view<input_type_> const input {buffer.view().byte_data(), test_case.count, test_case.stride};
    stats.error_bound = nk_reduce_moments_error_bound(input_type_::dtype(), test_case.count);
    backend.call(kernel, input.raw_values_data(), test_case.count, test_case.stride, sum.raw_values_data(),
                 sumsq.raw_values_data());
    if (!stats.expect_status(backend.synchronize())) return;
    if (test_case.exact) {
        auto const same = [](double actual, double expected) {
            return std::isnan(expected) ? std::isnan(actual) : actual == expected;
        };
        expect_true(same(to_double(sum[0]), test_case.exact->sum) && same(to_double(sumsq[0]), test_case.exact->sumsq),
                    "{}: moments break IEEE, observed {} and {}", test_case, to_double(sum[0]), to_double(sumsq[0]));
        return;
    }
    auto const reference = moments_reference(input);
    stats.accumulate(sum[0], reference.sum);
    stats.accumulate(sumsq[0], reference.sumsq);
}

/** One pass of @c check_moments_case over long runs of the largest magnitude for 8- and 16-bit
 *  types, which overflow any narrow accumulator not split in time. Narrow floats of F32's range
 *  then sum values cancelling near its limit, which must stay finite, and non-finite values,
 *  whose sums must follow IEEE exactly. Floats summed in their own range cancel near it too. */
template <typename input_type_, typename backend_type_>
void check_moments_extremes(error_stats_t &stats, backend_type_ &backend,
                            typename input_type_::reduce_moments_kernel_t kernel, split_mix_generator_t &generator) {
    using sum_t = typename input_type_::reduce_moments_sum_t;
    moments_values_t const placed = moments_values_t::placed_k;
    std::size_t const bytes = sizeof(input_type_);
    std::vector<moments_case_t> cases;
    if constexpr (input_type_::bits_per_dimension() <= 16 && nk::dimensions_per_value<input_type_>() == 1) {
        input_type_ value = input_type_::finite_max();
        if constexpr (nk::is_integral_dtype<input_type_>() && nk::is_signed_dtype<input_type_>())
            value = input_type_::finite_min();
        else if constexpr (!nk::is_integral_dtype<input_type_>())
            value = narrow<input_type_>(std::ldexp(1.0, std::ilogb(to_double(value)))); // powers of two sum exactly
        std::size_t const count = 1'048'577;
        cases.push_back({placed, 33, bytes, to_double(value)});
        cases.push_back({placed, count, bytes, to_double(value)});
        cases.push_back({placed, count, 8 * bytes, to_double(value)});
    }
    if constexpr (is_narrow_float<input_type_>() &&
                  std::numeric_limits<input_type_>::max_exponent == std::numeric_limits<sum_t>::max_exponent) {
        double const nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
        std::vector<double> const near_max = {0x1p127, -0x1p103, 0x1p127, -0x1p103};
        // Squares 1/8 ULP below F32_MAX, whose 3-value tail rounds up when grouped
        std::vector<double> squares = {0x1p63, 0x1p63,       0x1p63, 69 * 0x1p52, 0, 0,
                                       0,      246 * 0x1p52, 0,      0,           0, 2032 * 0x1p52};
        for (std::size_t group = 3; group != 11; ++group) squares.insert(squares.end(), {0, 0, 0, 0x1.8p50});
        squares.insert(squares.end(), {0x1p51, 0x1p51, 0x1p51});
        // An in-range serial chunk whose rounded squares and the next chunk's sum past F32_MAX
        std::vector<double> const chunk = {2032 * 0x1p52, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50,
                                           0x1.8p50,      0x1.8p50, 0x1.8p50, 0x1p51,   0x1p51,   0x1p51};
        cases.insert(
            cases.end(),
            {
                {placed, 4, bytes, 0, near_max}, // exactly F32_MAX
                {placed, 4, bytes, 0, {0x1p127, 0x1p127, -0x1p103, -0x1p103}},
                {placed, 4, bytes, 0, {-0x1p127, 0x1p103, -0x1p127, 0x1p103}},
                {placed, 4, 3 * bytes, 0, near_max},
                {placed, 4, 3, 0, near_max},
                {placed, 3, bytes, 0, {0x1p127, -0x1p127, 0x1p127}},
                {placed, 6, bytes, 0, {0x1p-133, 0, 0, 0, 1, -1}}, // a subnormal body, a cancelling tail
                {placed, 2'097'155, bytes, 0, {0x1p127, -0x1p103}, {0x1p127, -0x1p103}}, // spans every tier's chunks
                {placed, squares.size(), bytes, 0, squares},
                {placed, 65'541, bytes, 0, chunk, {0x1p63, 0x1p63, 0x1p63, 69 * 0x1p52, 246 * 0x1p52}},
                // Ones over many GPU blocks, then a pair whose squares overflow: no block is lost
                {placed, 65'538, bytes, 1, {}, {0x1p127, -0x1p127}, {{65'536, inf}}},
                {placed, 2, bytes, 0, {nan, 1}, {}, {{nan, nan}}},
                {placed, 2, bytes, 0, {inf, 1}, {}, {{inf, inf}}},
                {placed, 2, bytes, 0, {-inf, 1}, {}, {{-inf, inf}}},
                {placed, 2, bytes, 0, {inf, -inf}, {}, {{nan, inf}}},
                {placed, 2, bytes, 0, {inf, nan}, {}, {{nan, nan}}},
                {placed, 3, bytes, 0, {-inf, 0x1p127, 0x1p127}, {}, {{-inf, inf}}},
                {placed, 3, bytes, 0, {0x1p127, -inf, 0x1p127}, {}, {{-inf, inf}}},
                {placed, 2, bytes, 0, {0x1p127, 0x1p127}, {}, {{inf, inf}}},
                {placed, 2, bytes, 0, {-0x1p127, -0x1p127}, {}, {{-inf, inf}}},
                {placed, 2, bytes, 0, {0x1p127, -0x1p127}, {}, {{0, inf}}},
                {placed, 3, bytes, 0, {0x1p127, -0x1p127, 0x1p-133}, {}, {{0x1p-133, inf}}},
                {placed, 4, bytes, 0, {0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, {}, {{0x1p-73, 0x1p-148}}},
            });
    }
    if constexpr (!nk::is_integral_dtype<input_type_>() && !is_narrow_float<input_type_>() &&
                  std::numeric_limits<input_type_>::max_exponent == std::numeric_limits<sum_t>::max_exponent) {
        double const inf = std::numeric_limits<double>::infinity();
        double const top = std::ldexp(1.0, std::numeric_limits<input_type_>::max_exponent - 1);
        cases.insert(cases.end(), {
                                      {placed, 4, bytes, 0, {top, -top, top, -top}, {}, {{0, inf}}},
                                      {placed, 3, bytes, 0, {top, top, -top}, {}, {{top, inf}}},
                                      {placed, 2, bytes, 0, {top, top}, {}, {{inf, inf}}},
                                      // Cancels only across GPU blocks, so the sum is rescanned
                                      {placed, 65'538, bytes, 1, {top, top}, {-top, -top}, {{65'534, inf}}},
                                  });
    }
    for (moments_case_t const &test_case : cases) {
        stats.row = fmt::format("{}", test_case);
        check_moments_case<input_type_>(stats, backend, kernel, generator, test_case);
    }
}

/** Random values of @p count dimensions at every stride up to @c max_stride_k bytes. */
template <typename input_type_>
std::vector<moments_case_t> moments_cases(std::size_t count) {
    std::vector<moments_case_t> cases;
    for (std::size_t stride = 1; stride <= max_stride_k; ++stride)
        cases.push_back({moments_values_t::random_k, count, stride});
    return cases;
}

/** Σᵢ xᵢ and Σᵢ xᵢ² over @c check_moments_extremes once, then over @c moments_cases of the
 *  configured dimensions through @c check_moments_case until the deadline. */
template <typename input_type_, typename backend_type_ = host_backend_t>
error_stats_t test_reduce_moments(typename input_type_::reduce_moments_kernel_t kernel) {
    backend_type_ backend = make_backend<backend_type_>();
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_reduce_moments_error_bound(input_type_::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    check_moments_extremes<input_type_>(stats, backend, kernel, generator);
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<moments_case_t> const cases = moments_cases<input_type_>(n);
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        moments_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_moments_case<input_type_>(stats, backend, kernel, generator, test_case);
    }
    return stats;
}

/** The values one minmax case scans. */
enum class minmax_values_t {

    /** Drawn from the configured distribution. */
    random_k,

    /** Every value the type's largest finite one, which never wins a strict comparison. */
    largest_k,

    /** Every value NaN, which leaves both indices at @c NUMKONG_SIZE_MAX. */
    nan_k,
};

inline std::string_view format_as(minmax_values_t values) noexcept {
    constexpr std::string_view names[] = {"random", "largest", "NaN"};
    return names[static_cast<std::size_t>(values)];
}

/** One case: the extremes of @c count dimensions, @c stride bytes apart in a buffer that ends at
 *  the last value. */
struct minmax_case_t {

    /** The values scanned. */
    minmax_values_t values;

    /** Logical dimensions scanned. */
    std::size_t count;

    /** Bytes between consecutive storage values, odd ones misaligning multi-byte types. */
    std::size_t stride;
};

/** The row a failed minmax case prints, like "1536 NaN values 5 bytes apart". */
inline std::string format_as(minmax_case_t const &test_case) {
    return fmt::format("{} {} values {} bytes apart", test_case.count, test_case.values, test_case.stride);
}

/** Uniform inputs of @p count dimensions, which never win a strict comparison, yet only an all-NaN
 *  one lacks an index, both read packed and an odd number of bytes apart, then random ones at every
 *  stride up to @c max_stride_k bytes. */
template <typename input_type_>
std::vector<minmax_case_t> minmax_cases(std::size_t count) {
    std::vector<minmax_case_t> cases;
    for (std::size_t const stride : {sizeof(input_type_), 2 * sizeof(input_type_) + 1}) {
        cases.push_back({minmax_values_t::largest_k, count, stride});
        if constexpr (nk::a_nan_capable_dtype<input_type_>) cases.push_back({minmax_values_t::nan_k, count, stride});
    }
    for (std::size_t stride = 1; stride <= max_stride_k; ++stride)
        cases.push_back({minmax_values_t::random_k, count, stride});
    return cases;
}

/** One minmax case: the kernel's extremes and their first indices against @c minmax_reference over
 *  the same view, the values only where an index exists. */
template <typename input_type_, typename backend_type_>
void check_minmax_case(error_stats_t &stats, backend_type_ &backend,
                       typename input_type_::reduce_minmax_kernel_t kernel, split_mix_generator_t &generator,
                       minmax_case_t const &test_case) {
    using output_t = typename input_type_::reduce_minmax_value_t;
    static_assert(sizeof(nk_size_t) <= sizeof(nk_u64_t), "indices are stored in U64 slots");
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    std::size_t const values = test_case.count / dims_per_value;
    std::size_t const bytes = (values - 1) * test_case.stride + sizeof(input_type_);
    auto buffer = make_vector<input_type_>(backend, nk::divide_round_up(bytes, sizeof(input_type_)) * dims_per_value);
    auto extrema = make_vector<output_t>(backend, 2);
    auto indices = make_vector<u64_t>(backend, 2);
    auto *const index_values = reinterpret_cast<nk_size_t *>(indices.raw_values_data());
    input_type_ uniform = nk::finite_max<input_type_>();
    if constexpr (nk::a_nan_capable_dtype<input_type_>)
        if (test_case.values == minmax_values_t::nan_k) uniform = input_type_::quiet_nan();
    auto *const storage = buffer.span().byte_data();
    if (test_case.values == minmax_values_t::random_k) fill_random(generator, buffer);
    else
        for (std::size_t index = 0; index != values; ++index)
            std::memcpy(storage + index * test_case.stride, &uniform, sizeof(uniform));
    backend.call(kernel, buffer.raw_values_data(), test_case.count, test_case.stride, extrema.raw_values_data() + 0,
                 index_values + 0, extrema.raw_values_data() + 1, index_values + 1);
    if (!stats.expect_status(backend.synchronize())) return;
    nk::vector_view<input_type_> const input {buffer.view().byte_data(), test_case.count, test_case.stride};
    nk::minmax_result<output_t> const reference = minmax_reference(input);
    stats.accumulate(index_values[0], static_cast<nk_size_t>(reference.min_index));
    stats.accumulate(index_values[1], static_cast<nk_size_t>(reference.max_index));
    if (reference.min_index == NUMKONG_SIZE_MAX) return;
    stats.accumulate(extrema[0], reference.min_value);
    stats.accumulate(extrema[1], reference.max_value);
}

/** Extremes and their first indices over @c minmax_cases of the configured dimensions through
 *  @c check_minmax_case until the deadline. */
template <typename input_type_, typename backend_type_ = host_backend_t>
error_stats_t test_reduce_minmax(typename input_type_::reduce_minmax_kernel_t kernel) {
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::exact_k);
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<minmax_case_t> const cases = minmax_cases<input_type_>(n);
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        minmax_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_minmax_case<input_type_>(stats, backend, kernel, generator, test_case);
    }
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_REDUCE_HPP
