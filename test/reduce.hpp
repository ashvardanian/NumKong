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
#include <cstddef> // `std::byte`
#include <cstring> // `std::memcpy`

#include <algorithm>        // `std::fill_n`
#include <initializer_list> // `std::initializer_list`
#include <limits>           // `std::numeric_limits`
#include <random>           // `std::uniform_int_distribution`
#include <type_traits>      // `std::is_same_v`

#include "numkong/reduce.hpp" // `nk::reduce_moments`, `nk::reduce_minmax`

#include "harness.hpp"

namespace ashvardanian::numkong::test {

/** Σ dataᵢ and Σ dataᵢ² over @p count values @p stride bytes apart, saturating in @p sum_type_ and
 *  @p sumsq_type_, the oracle of the moments kernels. */
template <typename in_type_, typename sum_type_, typename sumsq_type_>
void reduce_moments_reference(in_type_ const *data, std::size_t count, std::size_t stride, sum_type_ *sum,
                              sumsq_type_ *sumsq) noexcept {
    sum_type_ running_sum {};
    sumsq_type_ running_sumsq {};
    // Sub-byte views yield raw FP4 codes, so pairs decode through their nibble accessors
    if constexpr (std::is_same_v<in_type_, e2m1x2_t>) {
        char const *bytes = reinterpret_cast<char const *>(data);
        for (std::size_t i = 0; i < count; ++i) {
            e2m1x2_t const pair = *reinterpret_cast<e2m1x2_t const *>(bytes + (i / 2) * stride);
            float const value = (i & 1) ? pair.second() : pair.first();
            running_sum = saturating_add_reference(running_sum, sum_type_(value));
            running_sumsq = saturating_add_reference(running_sumsq, sumsq_type_(value * value));
        }
    }
    else {
        nk::vector_view<in_type_> values(reinterpret_cast<char const *>(data), count, stride);
        for (std::size_t i = 0; i < count; ++i) {
            running_sum = saturating_add_reference(running_sum, values[i]);
            running_sumsq = saturating_fma_reference(values[i], values[i], running_sumsq);
        }
    }
    *sum = running_sum;
    *sumsq = running_sumsq;
}

/** The smallest and largest of @p count values @p stride bytes apart in @p minmax_type_, with their
 *  indices, where the first value that is not NaN takes both sides and an all-NaN run has
 *  @c NUMKONG_SIZE_MAX indices, the oracle of the minmax kernels. */
template <typename in_type_, typename minmax_type_>
void reduce_minmax_reference(in_type_ const *data, std::size_t count, std::size_t stride, minmax_type_ *min_value,
                             std::size_t *min_index, minmax_type_ *max_value, std::size_t *max_index) noexcept {
    std::size_t min_offset = NUMKONG_SIZE_MAX, max_offset = NUMKONG_SIZE_MAX;
    minmax_type_ best_min = nk::finite_max<minmax_type_>(), best_max = nk::finite_min<minmax_type_>();
    if constexpr (nk::an_infinity_capable_dtype<minmax_type_>)
        best_min = minmax_type_::positive_infinity(), best_max = minmax_type_::negative_infinity();
    constexpr std::size_t dims_per_value = nk::dimensions_per_value<in_type_>();
    auto const *bytes = reinterpret_cast<nk_byte_t const *>(data);
    for (std::size_t i = 0; i < count; ++i) {
        in_type_ encoded;
        std::memcpy(&encoded, bytes + (i / dims_per_value) * stride, sizeof(encoded));
        minmax_type_ value = minmax_type_(nk::dimension_at_<in_type_>(&encoded, i % dims_per_value));
        if (nk::is_nan(value)) continue;
        if (min_offset == NUMKONG_SIZE_MAX || sorts_before_reference(value, best_min)) best_min = value, min_offset = i;
        if (max_offset == NUMKONG_SIZE_MAX || sorts_before_reference(best_max, value)) best_max = value, max_offset = i;
    }
    *min_value = best_min, *max_value = best_max;
    *min_index = min_offset, *max_index = max_offset;
}

constexpr std::size_t max_stride_k = 50;

template <typename input_type_, typename backend_type_ = host_backend_t>
error_stats_t test_reduce_moments(typename input_type_::reduce_moments_kernel_t kernel) {
    using sum_t = typename input_type_::reduce_moments_sum_t;
    using sumsq_t = typename input_type_::reduce_moments_sumsq_t;
    using sum_reference_t = bounded_reference_for<input_type_, sum_t>;
    using sumsq_reference_t = bounded_reference_for<input_type_, sumsq_t>;
    backend_type_ backend = make_backend<backend_type_>();
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_reduce_moments_error_bound(input_type_::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    std::uniform_int_distribution<std::size_t> stride_distribution(1, max_stride_k);
    auto buffer = make_vector<input_type_>(backend, n * (max_stride_k + sizeof(input_type_)));
    auto sum = make_vector<sum_t>(backend, 1);
    auto sumsq = make_vector<sumsq_t>(backend, 1);
    auto compare_against = [&](backend_vector<input_type_, backend_type_> const &input, std::size_t count,
                               std::size_t stride, backend_vector<input_type_, backend_type_> const &oracle,
                               std::size_t oracle_stride) -> bool {
        stats.error_bound = nk_reduce_moments_error_bound(input_type_::dtype(), count);
        backend.call(kernel, input.raw_values_data(), count, stride, sum.raw_values_data(), sumsq.raw_values_data());
        if (!stats.expect_status(backend.synchronize())) return false;
        sum_reference_t sum_reference;
        sumsq_reference_t sumsq_reference;
        reduce_moments_reference<input_type_, sum_reference_t, sumsq_reference_t>(
            oracle.values_data(), count, oracle_stride, &sum_reference, &sumsq_reference);
        stats.accumulate(sum[0], sum_reference);
        stats.accumulate(sumsq[0], sumsq_reference);
        return true;
    };
    auto compare = [&](backend_vector<input_type_, backend_type_> const &input, std::size_t count,
                       std::size_t stride) -> bool { return compare_against(input, count, stride, input, stride); };
    // Long runs of the largest magnitude overflow any narrow accumulator that is not split in time.
    if constexpr (input_type_::bits_per_dimension() <= 16 && nk::dimensions_per_value<input_type_>() == 1) {
        std::size_t const count = 1'048'577;
        auto extremes = make_vector<input_type_>(backend, count * 8);
        input_type_ value = input_type_::finite_max();
        if constexpr (nk::is_integral_dtype<input_type_>() && nk::is_signed_dtype<input_type_>())
            value = input_type_::finite_min();
        else if constexpr (!nk::is_integral_dtype<input_type_>())
            value = narrow<input_type_>(std::ldexp(1.0, std::ilogb(to_double(value)))); // powers of two sum exactly
        std::fill_n(extremes.values_data(), extremes.size_values(), value);
        if (!compare(extremes, 33, sizeof(input_type_)) || !compare(extremes, count, sizeof(input_type_)) ||
            !compare(extremes, count, 8 * sizeof(input_type_)))
            return stats;
    }
    // BF16 shares F32's range: sums cancelling near it stay finite, and non-finite ones stay IEEE.
    if constexpr (std::is_same_v<input_type_, bf16_t>) {
        // Each buffer ends at its last value, so a kernel reading past it trips the sanitizers.
        auto place = [&](std::initializer_list<double> head, std::initializer_list<double> tail, std::size_t count,
                         std::size_t step = 1) -> backend_vector<input_type_, backend_type_> {
            auto values = make_vector<input_type_>(backend, (count - 1) * step + 1);
            std::size_t index = 0;
            for (double value : head) values[step * index++] = narrow<input_type_>(value);
            index = count - tail.size();
            for (double value : tail) values[step * index++] = narrow<input_type_>(value);
            return values;
        };
        std::size_t const bytes = sizeof(input_type_);
        if (!compare(place({0x1p127, -0x1p103, 0x1p127, -0x1p103}, {}, 4), 4, bytes) || // exactly F32_MAX
            !compare(place({0x1p127, 0x1p127, -0x1p103, -0x1p103}, {}, 4), 4, bytes) ||
            !compare(place({-0x1p127, 0x1p103, -0x1p127, 0x1p103}, {}, 4), 4, bytes) ||
            !compare(place({0x1p127, -0x1p103, 0x1p127, -0x1p103}, {}, 4, 3), 4, 3 * bytes) ||
            !compare(place({0x1p127, -0x1p127, 0x1p127}, {}, 3), 3, bytes) ||
            !compare(place({0x1p-133, 0, 0, 0, 1, -1}, {}, 6), 6, bytes)) // a subnormal body, a cancelling tail
            return stats;
        // Values 3 bytes apart: the rescan reads each unaligned, and the oracle reads them aligned
        backend_vector<input_type_, backend_type_> const aligned = place({0x1p127, -0x1p103, 0x1p127, -0x1p103}, {}, 4);
        backend_vector<input_type_, backend_type_> unaligned = make_vector<input_type_>(backend, 6);
        for (std::size_t index = 0; index != 4; ++index)
            std::memcpy(reinterpret_cast<std::byte *>(unaligned.values_data()) + 3 * index,
                        aligned.values_data() + index, bytes);
        if (!compare_against(unaligned, 4, 3, aligned, bytes)) return stats;
        std::size_t const count = 2'097'155; // spans the chunks of every tier
        if (!compare(place({0x1p127, -0x1p103}, {0x1p127, -0x1p103}, count), count, bytes)) return stats;
        // Squares 1/8 ULP below F32_MAX, whose 3-value tail rounds up when grouped
        auto squares = place({0x1p63, 0x1p63, 0x1p63, 69 * 0x1p52, 0, 0, 0, 246 * 0x1p52, 0, 0, 0, 2032 * 0x1p52}, {},
                             47);
        for (std::size_t pack = 3; pack != 11; ++pack) squares[pack * 4 + 3] = narrow<input_type_>(0x1.8p50);
        for (std::size_t index = 44; index != 47; ++index) squares[index] = narrow<input_type_>(0x1p51);
        if (!compare(squares, 47, bytes)) return stats;
        // An in-range serial chunk whose rounded squares and the next chunk's sum past F32_MAX
        auto chunks = place({2032 * 0x1p52, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50, 0x1.8p50,
                             0x1.8p50, 0x1p51, 0x1p51, 0x1p51},
                            {0x1p63, 0x1p63, 0x1p63, 69 * 0x1p52, 246 * 0x1p52}, 65'541);
        if (!compare(chunks, 65'541, bytes)) return stats;
        auto expect_exact = [&](backend_vector<input_type_, backend_type_> const &input, std::size_t count,
                                double expected_sum, double expected_sumsq) -> bool {
            backend.call(kernel, input.raw_values_data(), count, bytes, sum.raw_values_data(), sumsq.raw_values_data());
            if (!stats.expect_status(backend.synchronize())) return false;
            auto same = [](double actual, double expected) -> bool {
                return std::isnan(expected) ? std::isnan(actual) : actual == expected;
            };
            return stats.expect_true(same(to_double(sum[0]), expected_sum) && same(to_double(sumsq[0]), expected_sumsq),
                                     "BF16 moments at F32's range break IEEE");
        };
        auto expect_classes = [&](std::initializer_list<double> values, double expected_sum,
                                  double expected_sumsq) -> bool {
            return expect_exact(place(values, {}, values.size()), values.size(), expected_sum, expected_sumsq);
        };
        double const nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
        // Ones across many GPU blocks, then a pair whose squares overflow: every block's sum counts
        std::size_t const spread = 65'538;
        backend_vector<input_type_, backend_type_> ones = place({}, {0x1p127, -0x1p127}, spread);
        std::fill_n(ones.values_data(), spread - 2, narrow<input_type_>(1.0));
        if (!expect_exact(ones, spread, 65'536, inf)) return stats;
        if (!expect_classes({nan, 1}, nan, nan) || !expect_classes({inf, 1}, inf, inf) ||
            !expect_classes({-inf, 1}, -inf, inf) || !expect_classes({inf, -inf}, nan, inf) ||
            !expect_classes({inf, nan}, nan, nan) || !expect_classes({-inf, 0x1p127, 0x1p127}, -inf, inf) ||
            !expect_classes({0x1p127, -inf, 0x1p127}, -inf, inf) || !expect_classes({0x1p127, 0x1p127}, inf, inf) ||
            !expect_classes({-0x1p127, -0x1p127}, -inf, inf) || !expect_classes({0x1p127, -0x1p127}, 0, inf) ||
            !expect_classes({0x1p127, -0x1p127, 0x1p-133}, 0x1p-133, inf) ||
            !expect_classes({0x1p-75, 0x1p-75, 0x1p-75, 0x1p-75}, 0x1p-73, 0x1p-148))
            return stats;
    }
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, buffer);
        if (!compare(buffer, n, stride_distribution(generator))) return stats;
    }
    return stats;
}

template <typename input_type_, typename backend_type_ = host_backend_t>
error_stats_t test_reduce_minmax(typename input_type_::reduce_minmax_kernel_t kernel) {
    using output_t = typename input_type_::reduce_minmax_value_t;
    static_assert(sizeof(nk_size_t) <= sizeof(nk_u64_t), "indices are stored in U64 slots");
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::exact_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_int_distribution<std::size_t> stride_distribution(1, max_stride_k);
    std::size_t const dims_per_value = nk::dimensions_per_value<input_type_>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    auto buffer = make_vector<input_type_>(backend, n * (max_stride_k + sizeof(input_type_)));
    auto extrema = make_vector<output_t>(backend, 2);
    auto indices = make_vector<u64_t>(backend, 2);
    auto *index_values = reinterpret_cast<nk_size_t *>(indices.raw_values_data());
    auto compare = [&](std::size_t stride) {
        backend.call(kernel, buffer.raw_values_data(), n, stride, extrema.raw_values_data() + 0, index_values + 0,
                     extrema.raw_values_data() + 1, index_values + 1);
        if (!stats.expect_status(backend.synchronize())) return false;
        output_t reference_min, reference_max;
        std::size_t reference_min_index, reference_max_index;
        reduce_minmax_reference<input_type_, output_t>(buffer.values_data(), n, stride, &reference_min,
                                                       &reference_min_index, &reference_max, &reference_max_index);
        stats.accumulate(index_values[0], static_cast<nk_size_t>(reference_min_index));
        stats.accumulate(index_values[1], static_cast<nk_size_t>(reference_max_index));
        if (reference_min_index == NUMKONG_SIZE_MAX) return true; // No index, so the values are only sentinels
        stats.accumulate(extrema[0], reference_min);
        stats.accumulate(extrema[1], reference_max);
        return true;
    };
    // Uniform inputs never win a strict comparison, yet only an all-NaN one lacks an index, both
    // read packed and an odd number of bytes apart
    auto compare_uniform = [&](input_type_ value, std::size_t stride) {
        auto *bytes = reinterpret_cast<nk_byte_t *>(buffer.raw_values_data());
        for (std::size_t i = 0; i < n / dims_per_value; ++i) std::memcpy(bytes + i * stride, &value, sizeof(value));
        return compare(stride);
    };
    for (std::size_t const stride : {sizeof(input_type_), 2 * sizeof(input_type_) + 1}) {
        if (!compare_uniform(nk::finite_max<input_type_>(), stride)) return stats;
        if constexpr (nk::a_nan_capable_dtype<input_type_>)
            if (!compare_uniform(input_type_::quiet_nan(), stride)) return stats;
    }
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        std::size_t stride = stride_distribution(generator);
        fill_random(generator, buffer);
        if (!compare(stride)) return stats;
    }
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_REDUCE_HPP
