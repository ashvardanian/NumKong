/**
 *  @file test/spatial.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief Spatial distance tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"         // `error_stats_t`, `narrow`
#include "numkong/spatial.hpp" // `angular`

namespace ashvardanian::numkong::test {

/**
 *  @brief Σᵢ (aᵢ − bᵢ)² over the logical dimensions of two vectors of equal length.
 *
 *  Squared Euclidean distance uses the sum directly. Euclidean distance takes its square root
 *  before rounding to @p result_type_, so the square of a representable distance may exceed the
 *  result's range. Integer sums use the kernel's result type. Floating sums track the magnitudes
 *  of their terms at the reference precision of @p scalar_type_.
 */
template <typename result_type_, typename scalar_type_>
bounded_reference_for<scalar_type_, result_type_> squared_distance_reference(nk::vector_view<scalar_type_> a,
                                                                             nk::vector_view<scalar_type_> b) noexcept {
    bounded_reference_for<scalar_type_, result_type_> sum {};
    for (std::size_t i = 0; i < a.size(); ++i) sum = fdsa_reference(a[i], b[i], sum);
    return sum;
}

/**
 *  @brief 1 − ⟨a,b⟩ / (‖a‖ × ‖b‖), with both norms and the dot accumulated at the input's
 *      reference precision.
 *
 *  Two zero vectors have distance zero. A single zero vector or an orthogonal pair has distance
 *  one. Clamp a negative rounding residue to zero without masking a NaN.
 */
template <typename scalar_type_>
bounded_reference_for<scalar_type_, typename scalar_type_::angular_output_t> angular_reference(
    nk::vector_view<scalar_type_> a, nk::vector_view<scalar_type_> b) noexcept {
    using result_type_ = bounded_reference_for<scalar_type_, typename scalar_type_::angular_output_t>;
    result_type_ ab {}, aa {}, bb {};
    for (std::size_t i = 0; i < a.size(); ++i) {
        ab = fma_reference(a[i], b[i], ab);
        aa = fma_reference(a[i], a[i], aa);
        bb = fma_reference(b[i], b[i], bb);
    }
    result_type_ const zero(0), one(1);
    result_type_ distance = one - ab / (square_root_reference(aa) * square_root_reference(bb));
    if (aa == zero && bb == zero) distance = zero;
    else if (ab == zero || aa == zero || bb == zero) distance = one;
    return distance < zero ? zero : distance;
}

template <typename input_type_, typename result_type_>
constexpr bool shares_result_range = std::numeric_limits<input_type_>::has_infinity &&
                                     std::numeric_limits<input_type_>::max_exponent ==
                                         std::numeric_limits<result_type_>::max_exponent;

/** Squared Euclidean distance over logical dimensions, including every lane of a packed value. */
template <typename scalar_type_>
error_stats_t test_sqeuclidean(typename scalar_type_::sqeuclidean_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::sqeuclidean_output_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_sqeuclidean_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    if constexpr (shares_result_range<scalar_t, result_t>) {
        raw_t *const a_values = a.raw_values_data(), *const b_values = b.raw_values_data();
        std::fill_n(a_values, n,
                    narrow<scalar_t>(std::ldexp(1.0, std::numeric_limits<result_t>::max_exponent / 2)).raw_);
        std::fill_n(b_values, n, narrow<scalar_t>(0.0).raw_);
        result_t result;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0, "overflowing squares give +inf");
        // Finite squares, 4 of which overflow: for some counts a lane does so at its last addition
        std::fill_n(a_values, n,
                    narrow<scalar_t>(std::ldexp(1.0, std::numeric_limits<result_t>::max_exponent / 2 - 1)).raw_);
        for (std::size_t count = 4; count <= n; ++count) {
            stats.expect_status(kernel(a_values, b_values, count, &result.raw_, nullptr));
            stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0, "overflowing sums give +inf");
        }
        if (n >= 2) {
            // The second pair's difference cancels in a² + b² − 2ab beside the equal first pair
            std::fill_n(a_values, n, narrow<scalar_t>(0.0).raw_);
            a_values[0] = b_values[0] = narrow<scalar_t>(1.0).raw_;
            a_values[1] = narrow<scalar_t>(0x1.02p-12).raw_, b_values[1] = narrow<scalar_t>(0x1.bcp-12).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t(0x1.74p-13 * 0x1.74p-13));
        }
    }

    if constexpr (nk::a_packed_dtype<scalar_t>) {
        raw_t const lowest = scalar_t::finite_min().raw(), highest = scalar_t::finite_max().raw();
        auto const difference = to_double(scalar_t::component_max()) - to_double(scalar_t::component_min());
        result_t result;
        stats.expect_status(kernel(&lowest, &highest, 0, &result.raw_, nullptr));
        stats.expect_true(result.raw() == 0, "empty packed vectors must have zero distance");
        stats.expect_status(kernel(&lowest, &highest, dims_per_value, &result.raw_, nullptr));
        stats.expect_true(result.raw() == dims_per_value * difference * difference,
                          "one packed value must contribute every squared difference");
        // 520 bytes pass the 496-byte U8 popcount window and leave a partial tail
        constexpr std::size_t ragged_values = 520;
        auto lows = make_vector<scalar_t>(ragged_values * dims_per_value);
        auto highs = make_vector<scalar_t>(ragged_values * dims_per_value);
        std::fill_n(lows.raw_values_data(), ragged_values, lowest);
        std::fill_n(highs.raw_values_data(), ragged_values, highest);
        stats.expect_status(kernel(lows.raw_values_data(), highs.raw_values_data(), ragged_values * dims_per_value,
                                   &result.raw_, nullptr));
        stats.expect_true(result.raw() == ragged_values * dims_per_value * difference * difference,
                          "ragged packed vectors over many steps must add every squared difference");
    }

    // The longest run of the widest differences whose squares still fit an integer result, and half
    // of it with a ragged tail, which no narrower or signed accumulator can hold
    if constexpr (nk::is_integral_dtype<scalar_t>() && nk::dimensions_per_value<scalar_t>() == 1) {
        using result_raw_t = typename result_t::raw_t;
        auto const difference = static_cast<std::uint64_t>(to_double(scalar_t::finite_max()) -
                                                           to_double(scalar_t::finite_min()));
        std::size_t const longest = (std::numeric_limits<result_raw_t>::max)() / (difference * difference);
        for (std::size_t const count : {longest, longest / 2 + 4}) {
            auto lowest = make_vector<scalar_t>(count), highest = make_vector<scalar_t>(count);
            std::fill_n(lowest.raw_values_data(), count, scalar_t::finite_min().raw_);
            std::fill_n(highest.raw_values_data(), count, scalar_t::finite_max().raw_);
            result_t result;
            stats.expect_status(
                kernel(lowest.raw_values_data(), highest.raw_values_data(), count, &result.raw_, nullptr));
            stats.expect_true(static_cast<std::uint64_t>(result.raw_) == count * difference * difference,
                              "the widest differences overflow the sum of their squares");
        }
    }

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        stats.accumulate(result, squared_distance_reference<result_t>(a.view(), b.view()));
    }
    return stats;
}

/** Unified angular, or cosine, distance test for float types. Works with f32_t, f64_t, f16_t,
 *  bf16_t wrapper types. */
template <typename scalar_type_>
error_stats_t test_angular(typename scalar_type_::angular_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::angular_output_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_angular_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    if constexpr (std::numeric_limits<raw_t>::has_quiet_NaN) {
        fill_random(generator, a);
        fill_random(generator, b);
        a[0] = scalar_t::quiet_nan();
        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));
        stats.expect_true(std::isnan(result.raw_), "a NaN input gives NaN");
    }
    if constexpr (is_narrow_float<scalar_t>() && shares_result_range<scalar_t, result_t>)
        if (n >= 4) {
            raw_t *const a_values = a.raw_values_data(), *const b_values = b.raw_values_data();
            raw_t const zero = narrow<scalar_t>(0.0).raw_;
            result_t result;
            std::fill_n(a_values, n, zero), std::fill_n(b_values, n, zero);
            a_values[0] = narrow<scalar_t>(0x1p64).raw_, b_values[0] = narrow<scalar_t>(0x1p65).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t {reference_for<scalar_t>(0.0), 2.0});
            for (std::size_t i = 0; i != 4; ++i)
                a_values[i] = narrow<scalar_t>(0x1p-75).raw_, b_values[i] = narrow<scalar_t>(-0x1p-75).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t {reference_for<scalar_t>(2.0), 2.0});
            // Both norms subnormal, where the product of their reciprocal roots overflows
            for (std::size_t i = 0; i != 4; ++i)
                a_values[i] = i == 0 ? narrow<scalar_t>(-0x1p-70).raw_ : zero,
                b_values[i] = narrow<scalar_t>(0x1p-70).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t {reference_for<scalar_t>(1.5), 1.5});
        }

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        stats.accumulate(result, angular_reference(a.view(), b.view()));
    }
    return stats;
}

template <typename scalar_type_>
void expect_euclidean_range(error_stats_t &stats, typename scalar_type_::euclidean_kernel_t kernel,
                            nk::vector_span<scalar_type_> a, nk::vector_span<scalar_type_> b) {
    std::size_t const n = a.size();
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::euclidean_output_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;
    raw_t *const a_values = a.raw_values_data(), *const b_values = b.raw_values_data();
    raw_t const zero = narrow<scalar_t>(0.0).raw_;
    raw_t const infinity = narrow<scalar_t>(std::numeric_limits<double>::infinity()).raw_;
    result_t result;
    constexpr int exponent = std::numeric_limits<result_t>::max_exponent * 5 / 8;
    for (double const value : {std::ldexp(1.0, -exponent), std::ldexp(1.0, exponent)}) {
        std::fill_n(a_values, n, narrow<scalar_t>(value).raw_);
        std::fill_n(b_values, n, zero);
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.accumulate(result, reference_t(to_double(a[0]) * std::sqrt(static_cast<double>(n))));
    }
    if constexpr (std::is_same_v<scalar_t, result_t>) {
        double const expected = a_values[0] * std::sqrt(static_cast<double>(n));
        stats.expect_status(kernel(a_values, b_values, n, a_values, nullptr));
        result.raw_ = a_values[0];
        stats.accumulate(result, reference_t(expected));
    }
    std::fill_n(a_values, n, scalar_t::finite_max().raw_);
    std::fill_n(b_values, n, scalar_t::finite_max().raw_);
    stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
    stats.accumulate_bounded(result, 0.0, 0.0);
    std::fill_n(a_values, n, zero);
    std::fill_n(b_values, n, zero);
    a_values[0] = std::numeric_limits<scalar_t>::denorm_min().raw_;
    stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
    stats.accumulate(result, reference_t(to_double(std::numeric_limits<scalar_t>::denorm_min())));
    if (n >= 2) {
        // The second pair's difference cancels in a² + b² − 2ab beside the equal first pair
        a_values[0] = b_values[0] = narrow<scalar_t>(1.0).raw_;
        a_values[1] = narrow<scalar_t>(0x1.02p-12).raw_, b_values[1] = narrow<scalar_t>(0x1.bcp-12).raw_;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.accumulate(result, reference_t(0x1.74p-13));
    }
    std::fill_n(a_values, n, zero);
    std::fill_n(b_values, n, zero);
    if constexpr (std::is_same_v<scalar_t, result_t>) {
        a_values[0] = 0x1.fffffffffffffp1023;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.accumulate(result, reference_t(0x1.fffffffffffffp1023));
        if (n >= 2) {
            // The first difference rounds up to the largest F64, the exact distance down to it
            b_values[0] = 0x1.8p969, a_values[1] = 0x1.cp997;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t(0x1.fffffffffffffp1023));
            // The exact distance lies 2^-159 under the rounding midpoint above the largest F64
            b_values[0] = -0x1p968, a_values[1] = 0x1.3988e1409212ep997, b_values[1] = -0x1.1c7e6b68a8198p943;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t(0x1.fffffffffffffp1023));
            b_values[0] = -0x1.fffffffffffffp969, a_values[1] = 0x1p989, b_values[1] = zero;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0,
                              "a distance 2^-71 past the rounding midpoint gives +inf");
        }
        if (n >= 101) {
            // A hundred equal terms leave the exact distance 2^-101 under the midpoint
            b_values[0] = 0x1p970;
            std::fill_n(a_values + 1, 100, 0x1.999999999998fp994);
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t(0x1.fffffffffffffp1023));
        }
    }
    else if (n >= 3) {
        // The true distance rounds to the largest F32, 2^-30 under the overflow boundary
        a_values[0] = narrow<scalar_t>(0x1.fep127).raw_, b_values[0] = narrow<scalar_t>(-0x1.fep119).raw_;
        a_values[1] = narrow<scalar_t>(0x1.68p120).raw_, a_values[2] = narrow<scalar_t>(0x1.16p117).raw_;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.accumulate(result, reference_t(0x1.fffffep127));
        a_values[2] = narrow<scalar_t>(0x1.22p117).raw_;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0,
                          "a distance 2^-26 past the rounding midpoint gives +inf");
        if (n >= 6) {
            // The exact distance lies 2^-51 under the midpoint, finer than an F32 sum resolves
            double const smaller[] = {0x1.44p124, 0x1.22p120, 0x1.b2p115, 0x1.eep109, 0x1.4cp106};
            b_values[0] = narrow<scalar_t>(-0x1.9p117).raw_;
            for (std::size_t i = 0; i != 5; ++i) a_values[1 + i] = narrow<scalar_t>(smaller[i]).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, reference_t(0x1.fffffep127));
        }
    }
    if (n >= 4) {
        std::fill_n(a_values, n, zero);
        std::fill_n(b_values, n, zero);
        std::fill_n(a_values, 4,
                    narrow<scalar_t>(std::ldexp(1.0, std::numeric_limits<result_t>::max_exponent - 1)).raw_);
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0, "finite differences past the range give +inf");
    }
    std::fill_n(a_values, n, scalar_t::finite_max().raw_);
    std::fill_n(b_values, n, scalar_t::finite_min().raw_);
    stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
    stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0, "a distance past the range gives +inf");
    std::fill_n(a_values, n, zero);
    std::fill_n(b_values, n, zero);
    a_values[0] = infinity;
    stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
    stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0, "an infinite input gives +inf");
    b_values[0] = infinity;
    stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
    stats.expect_true(std::isnan(result.raw_), "an infinity minus itself gives NaN");
    if (n >= 2) {
        b_values[0] = zero, a_values[1] = narrow<scalar_t>(std::numeric_limits<double>::quiet_NaN()).raw_;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.expect_true(std::isnan(result.raw_), "a NaN after an infinity gives NaN");
    }
}

/** Unified Euclidean distance test for float types. Works with f32_t, f64_t, f16_t, bf16_t, e2m3_t,
 *  e3m2_t wrapper types. */
template <typename scalar_type_>
error_stats_t test_euclidean(typename scalar_type_::euclidean_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::euclidean_output_t;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_euclidean_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    if constexpr (std::numeric_limits<raw_t>::has_quiet_NaN) {
        fill_random(generator, a);
        fill_random(generator, b);
        a[0] = scalar_t::quiet_nan();
        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));
        stats.expect_true(std::isnan(result.raw_), "a NaN input gives NaN");
    }
    if constexpr (shares_result_range<scalar_t, result_t>)
        expect_euclidean_range<scalar_t>(stats, kernel, a.span(), b.span());

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        stats.accumulate(result, square_root_reference(squared_distance_reference<result_t>(a.view(), b.view())));
    }
    return stats;
}

/** Block-scaled angular, Euclidean and squared Euclidean distances of planar rows against an F64
 *  oracle, each within its bound, also for a row with blocks under the smallest scale, the largest
 *  whose squares stay finite and a zero scale code; equal largest values beside a smallest one kept
 *  only by subtracting first, and NaN for a NaN scale. */
template <typename scalar_type_>
error_stats_t test_spatial_block_scaled(typename scalar_type_::angular_kernel_t angular_kernel,
                                        typename scalar_type_::euclidean_kernel_t euclidean_kernel,
                                        typename scalar_type_::sqeuclidean_kernel_t sqeuclidean_kernel) {
    using reference_t = tracked<reference_for<scalar_type_>>;
    using angular_t = typename scalar_type_::angular_output_t;
    using euclidean_t = typename scalar_type_::euclidean_output_t;
    using sqeuclidean_t = typename scalar_type_::sqeuclidean_output_t;
    using cref_t = typename scalar_type_::cref_t;
    using scale_t = typename scalar_type_::scale_t;
    constexpr std::size_t block = scalar_type_::dimensions_per_value();
    std::size_t n = nk::max_of(std::size_t(3), nk::divide_round_up(test_run.settings.dense_dimensions, block)) * block;
    if (n % 128 == 0) n += block;
    error_stats_t angular_stats(nk_angular_error_bound(scalar_type_::dtype(), n));
    error_stats_t euclidean_stats(nk_euclidean_error_bound(scalar_type_::dtype(), n));
    error_stats_t sqeuclidean_stats(nk_sqeuclidean_error_bound(scalar_type_::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_type_>(n), b = make_vector<scalar_type_>(n);
    cref_t const a_row = a.view().cref(), b_row = b.view().cref();

    auto const accumulate_pair = [&] {
        reference_t ab, aa, bb, squares;
        for (std::size_t i = 0; i != n; ++i) {
            reference_t const a_value(block_scaled_value_at<scalar_type_>(a_row, i));
            reference_t const b_value(block_scaled_value_at<scalar_type_>(b_row, i));
            ab = ab + a_value * b_value, aa = aa + a_value * a_value, bb = bb + b_value * b_value;
            reference_t const difference = a_value - b_value;
            squares = squares + difference * difference;
        }
        reference_t const one(1), zero(0);
        reference_t angular = one - ab / (aa.sqrt() * bb.sqrt());
        if (angular < zero) angular = zero;
        angular_t angular_result;
        euclidean_t euclidean_result;
        sqeuclidean_t sqeuclidean_result;
        angular_stats.expect_status(angular_kernel(&a_row, &b_row, n, &angular_result.raw_, nullptr));
        angular_stats.accumulate(angular_result, angular);
        euclidean_stats.expect_status(euclidean_kernel(&a_row, &b_row, n, &euclidean_result.raw_, nullptr));
        euclidean_stats.accumulate(euclidean_result, squares.sqrt());
        sqeuclidean_stats.expect_status(sqeuclidean_kernel(&a_row, &b_row, n, &sqeuclidean_result.raw_, nullptr));
        sqeuclidean_stats.accumulate(sqeuclidean_result, squares);
    };
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random_block_scaled(generator, a);
        fill_random_block_scaled(generator, b);
        accumulate_pair();
    }

    narrow_codes_t const codes = find_narrow_codes(1 + scalar_type_::exponent_bits() + scalar_type_::mantissa_bits(),
                                                   block_scaled_code_value<scalar_type_>);
    double const largest = block_scaled_code_value<scalar_type_>(codes.largest),
                 smallest = block_scaled_code_value<scalar_type_>(codes.smallest);
    // The largest scale whose largest squares stay finite over the row, and the smallest whose
    // smallest square stays normal, both in F32
    nk_u8_t wide = 0, narrow = 0;
    double wide_scale = 0, narrow_scale = std::numeric_limits<double>::infinity();
    for (unsigned code = 0; code != 256; ++code) {
        double const scale = to_double(scale_t::from_raw(static_cast<nk_u8_t>(code)));
        if (!std::isfinite(scale) || scale <= 0) continue;
        double const largest_square = largest * scale * largest * scale,
                     smallest_square = smallest * scale * smallest * scale;
        if (scale > wide_scale && largest_square * n <= (std::numeric_limits<float>::max)())
            wide_scale = scale, wide = static_cast<nk_u8_t>(code);
        if (scale < narrow_scale && smallest_square >= (std::numeric_limits<float>::min)())
            narrow_scale = scale, narrow = static_cast<nk_u8_t>(code);
    }
    nk_u8_t *const a_scales = a.ref().scales;
    a_scales[0] = std::numeric_limits<scale_t>::denorm_min().raw_;
    a_scales[1] = wide;
    a_scales[2] = scale_t::zero().raw_;
    accumulate_pair();

    auto first = make_vector<scalar_type_>(2 * block), second = make_vector<scalar_type_>(2 * block);
    typename scalar_type_::ref_t const first_row_buffer = first.ref(), second_row_buffer = second.ref();
    set_block_scaled_code<scalar_type_>(reinterpret_cast<nk_u8_t *>(first_row_buffer.elements), 0, codes.largest);
    set_block_scaled_code<scalar_type_>(reinterpret_cast<nk_u8_t *>(second_row_buffer.elements), 0, codes.largest);
    set_block_scaled_code<scalar_type_>(reinterpret_cast<nk_u8_t *>(first_row_buffer.elements), block, codes.smallest);
    first_row_buffer.scales[0] = second_row_buffer.scales[0] = wide;
    first_row_buffer.scales[1] = second_row_buffer.scales[1] = narrow;
    cref_t const first_row = first.view().cref(), second_row = second.view().cref();
    sqeuclidean_t pair_result;
    sqeuclidean_stats.expect_status(sqeuclidean_kernel(&first_row, &second_row, 2 * block, &pair_result.raw_, nullptr));
    sqeuclidean_stats.accumulate_bounded(pair_result, smallest * narrow_scale * smallest * narrow_scale, 0.0);
    euclidean_t distance;
    euclidean_stats.expect_status(euclidean_kernel(&first_row, &second_row, 2 * block, &distance.raw_, nullptr));
    euclidean_stats.accumulate_bounded(distance, smallest * narrow_scale, 0.0);

    a_scales[0] = scale_t::quiet_nan().raw_;
    angular_t nan_result;
    angular_stats.expect_status(angular_kernel(&a_row, &b_row, n, &nan_result.raw_, nullptr));
    angular_stats.expect_true(std::isnan(nan_result.raw_), "a NaN scale gives a number for the angular");
    euclidean_stats.expect_status(euclidean_kernel(&a_row, &b_row, n, &distance.raw_, nullptr));
    euclidean_stats.expect_true(std::isnan(distance.raw_), "a NaN scale gives a number for the Euclidean");
    sqeuclidean_stats.expect_status(sqeuclidean_kernel(&a_row, &b_row, n, &pair_result.raw_, nullptr));
    sqeuclidean_stats.expect_true(std::isnan(pair_result.raw_), "a NaN scale gives a number for the squared Euclidean");
    angular_stats.merge(euclidean_stats);
    angular_stats.merge(sqeuclidean_stats);
    return angular_stats;
}

void run_spatial_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("nk_sqeuclidean_f32_serial", test_sqeuclidean<f32_t>, serial, nk_sqeuclidean_f32_serial);
    run_kernel_case("nk_sqeuclidean_f64_serial", test_sqeuclidean<f64_t>, serial, nk_sqeuclidean_f64_serial);
    run_kernel_case("nk_sqeuclidean_f16_serial", test_sqeuclidean<f16_t>, serial, nk_sqeuclidean_f16_serial);
    run_kernel_case("nk_sqeuclidean_bf16_serial", test_sqeuclidean<bf16_t>, serial, nk_sqeuclidean_bf16_serial);
    run_kernel_case("nk_sqeuclidean_e2m3_serial", test_sqeuclidean<e2m3_t>, serial, nk_sqeuclidean_e2m3_serial);
    run_kernel_case("nk_sqeuclidean_e3m2_serial", test_sqeuclidean<e3m2_t>, serial, nk_sqeuclidean_e3m2_serial);
    run_kernel_case("nk_sqeuclidean_e2m1_serial", test_sqeuclidean<e2m1x2_t>, serial, nk_sqeuclidean_e2m1_serial);
    run_kernel_case("nk_euclidean_f32_serial", test_euclidean<f32_t>, serial, nk_euclidean_f32_serial);
    run_kernel_case("nk_euclidean_f64_serial", test_euclidean<f64_t>, serial, nk_euclidean_f64_serial);
    run_kernel_case("nk_euclidean_f16_serial", test_euclidean<f16_t>, serial, nk_euclidean_f16_serial);
    run_kernel_case("nk_euclidean_bf16_serial", test_euclidean<bf16_t>, serial, nk_euclidean_bf16_serial);
    run_kernel_case("nk_euclidean_e2m3_serial", test_euclidean<e2m3_t>, serial, nk_euclidean_e2m3_serial);
    run_kernel_case("nk_euclidean_e3m2_serial", test_euclidean<e3m2_t>, serial, nk_euclidean_e3m2_serial);
    run_kernel_case("nk_angular_f32_serial", test_angular<f32_t>, serial, nk_angular_f32_serial);
    run_kernel_case("nk_angular_f64_serial", test_angular<f64_t>, serial, nk_angular_f64_serial);
    run_kernel_case("nk_angular_f16_serial", test_angular<f16_t>, serial, nk_angular_f16_serial);
    run_kernel_case("nk_angular_bf16_serial", test_angular<bf16_t>, serial, nk_angular_bf16_serial);
    run_kernel_case("nk_angular_e2m3_serial", test_angular<e2m3_t>, serial, nk_angular_e2m3_serial);
    run_kernel_case("nk_spatial_nvfp4_serial", test_spatial_block_scaled<nvfp4_t>, serial, nk_angular_nvfp4_serial,
                    nk_euclidean_nvfp4_serial, nk_sqeuclidean_nvfp4_serial);
    run_kernel_case("nk_spatial_mxfp4_serial", test_spatial_block_scaled<mxfp4_t>, serial, nk_angular_mxfp4_serial,
                    nk_euclidean_mxfp4_serial, nk_sqeuclidean_mxfp4_serial);
    run_kernel_case("nk_spatial_mxfp6e2m3_serial", test_spatial_block_scaled<mxfp6e2m3_t>, serial,
                    nk_angular_mxfp6e2m3_serial, nk_euclidean_mxfp6e2m3_serial, nk_sqeuclidean_mxfp6e2m3_serial);
    run_kernel_case("nk_spatial_mxfp6e3m2_serial", test_spatial_block_scaled<mxfp6e3m2_t>, serial,
                    nk_angular_mxfp6e3m2_serial, nk_euclidean_mxfp6e3m2_serial, nk_sqeuclidean_mxfp6e3m2_serial);
    run_kernel_case("nk_spatial_mxfp8e4m3_serial", test_spatial_block_scaled<mxfp8e4m3_t>, serial,
                    nk_angular_mxfp8e4m3_serial, nk_euclidean_mxfp8e4m3_serial, nk_sqeuclidean_mxfp8e4m3_serial);
    run_kernel_case("nk_spatial_mxfp8e5m2_serial", test_spatial_block_scaled<mxfp8e5m2_t>, serial,
                    nk_angular_mxfp8e5m2_serial, nk_euclidean_mxfp8e5m2_serial, nk_sqeuclidean_mxfp8e5m2_serial);
    run_kernel_case("nk_angular_e3m2_serial", test_angular<e3m2_t>, serial, nk_angular_e3m2_serial);
    run_kernel_case("nk_sqeuclidean_i4_serial", test_sqeuclidean<i4x2_t>, serial, nk_sqeuclidean_i4_serial);
    run_kernel_case("nk_sqeuclidean_u4_serial", test_sqeuclidean<u4x2_t>, serial, nk_sqeuclidean_u4_serial);
    run_kernel_case("nk_sqeuclidean_u1_serial", test_sqeuclidean<u1x8_t>, serial, nk_sqeuclidean_u1_serial);
    run_kernel_case("nk_euclidean_i4_serial", test_euclidean<i4x2_t>, serial, nk_euclidean_i4_serial);
    run_kernel_case("nk_euclidean_u4_serial", test_euclidean<u4x2_t>, serial, nk_euclidean_u4_serial);
    run_kernel_case("nk_angular_i4_serial", test_angular<i4x2_t>, serial, nk_angular_i4_serial);
    run_kernel_case("nk_angular_u4_serial", test_angular<u4x2_t>, serial, nk_angular_u4_serial);
    run_kernel_case("nk_angular_e4m3_serial", test_angular<e4m3_t>, serial, nk_angular_e4m3_serial);
    run_kernel_case("nk_sqeuclidean_e4m3_serial", test_sqeuclidean<e4m3_t>, serial, nk_sqeuclidean_e4m3_serial);
    run_kernel_case("nk_euclidean_e4m3_serial", test_euclidean<e4m3_t>, serial, nk_euclidean_e4m3_serial);
    run_kernel_case("nk_angular_e5m2_serial", test_angular<e5m2_t>, serial, nk_angular_e5m2_serial);
    run_kernel_case("nk_sqeuclidean_e5m2_serial", test_sqeuclidean<e5m2_t>, serial, nk_sqeuclidean_e5m2_serial);
    run_kernel_case("nk_euclidean_e5m2_serial", test_euclidean<e5m2_t>, serial, nk_euclidean_e5m2_serial);
    run_kernel_case("nk_angular_i8_serial", test_angular<i8_t>, serial, nk_angular_i8_serial);
    run_kernel_case("nk_sqeuclidean_i8_serial", test_sqeuclidean<i8_t>, serial, nk_sqeuclidean_i8_serial);
    run_kernel_case("nk_euclidean_i8_serial", test_euclidean<i8_t>, serial, nk_euclidean_i8_serial);
    run_kernel_case("nk_angular_u8_serial", test_angular<u8_t>, serial, nk_angular_u8_serial);
    run_kernel_case("nk_sqeuclidean_u8_serial", test_sqeuclidean<u8_t>, serial, nk_sqeuclidean_u8_serial);
    run_kernel_case("nk_euclidean_u8_serial", test_euclidean<u8_t>, serial, nk_euclidean_u8_serial);

    run_kernel_case("nk_sqeuclidean_f32_best", test_sqeuclidean<f32_t>, serial, cpu_best<nk_sqeuclidean_f32_best>);
    run_kernel_case("nk_sqeuclidean_f64_best", test_sqeuclidean<f64_t>, serial, cpu_best<nk_sqeuclidean_f64_best>);
    run_kernel_case("nk_sqeuclidean_f16_best", test_sqeuclidean<f16_t>, serial, cpu_best<nk_sqeuclidean_f16_best>);
    run_kernel_case("nk_sqeuclidean_bf16_best", test_sqeuclidean<bf16_t>, serial, cpu_best<nk_sqeuclidean_bf16_best>);
    run_kernel_case("nk_sqeuclidean_e2m3_best", test_sqeuclidean<e2m3_t>, serial, cpu_best<nk_sqeuclidean_e2m3_best>);
    run_kernel_case("nk_sqeuclidean_e3m2_best", test_sqeuclidean<e3m2_t>, serial, cpu_best<nk_sqeuclidean_e3m2_best>);
    run_kernel_case("nk_sqeuclidean_e2m1_best", test_sqeuclidean<e2m1x2_t>, serial, cpu_best<nk_sqeuclidean_e2m1_best>);
    run_kernel_case("nk_euclidean_f32_best", test_euclidean<f32_t>, serial, cpu_best<nk_euclidean_f32_best>);
    run_kernel_case("nk_euclidean_f64_best", test_euclidean<f64_t>, serial, cpu_best<nk_euclidean_f64_best>);
    run_kernel_case("nk_euclidean_f16_best", test_euclidean<f16_t>, serial, cpu_best<nk_euclidean_f16_best>);
    run_kernel_case("nk_euclidean_bf16_best", test_euclidean<bf16_t>, serial, cpu_best<nk_euclidean_bf16_best>);
    run_kernel_case("nk_euclidean_e2m3_best", test_euclidean<e2m3_t>, serial, cpu_best<nk_euclidean_e2m3_best>);
    run_kernel_case("nk_euclidean_e3m2_best", test_euclidean<e3m2_t>, serial, cpu_best<nk_euclidean_e3m2_best>);
    run_kernel_case("nk_angular_f32_best", test_angular<f32_t>, serial, cpu_best<nk_angular_f32_best>);
    run_kernel_case("nk_angular_f64_best", test_angular<f64_t>, serial, cpu_best<nk_angular_f64_best>);
    run_kernel_case("nk_angular_f16_best", test_angular<f16_t>, serial, cpu_best<nk_angular_f16_best>);
    run_kernel_case("nk_angular_bf16_best", test_angular<bf16_t>, serial, cpu_best<nk_angular_bf16_best>);
    run_kernel_case("nk_angular_e2m3_best", test_angular<e2m3_t>, serial, cpu_best<nk_angular_e2m3_best>);
    run_kernel_case("nk_spatial_nvfp4_best", test_spatial_block_scaled<nvfp4_t>, serial,
                    cpu_best<nk_angular_nvfp4_best>, cpu_best<nk_euclidean_nvfp4_best>,
                    cpu_best<nk_sqeuclidean_nvfp4_best>);
    run_kernel_case("nk_spatial_mxfp4_best", test_spatial_block_scaled<mxfp4_t>, serial,
                    cpu_best<nk_angular_mxfp4_best>, cpu_best<nk_euclidean_mxfp4_best>,
                    cpu_best<nk_sqeuclidean_mxfp4_best>);
    run_kernel_case("nk_spatial_mxfp6e2m3_best", test_spatial_block_scaled<mxfp6e2m3_t>, serial,
                    cpu_best<nk_angular_mxfp6e2m3_best>, cpu_best<nk_euclidean_mxfp6e2m3_best>,
                    cpu_best<nk_sqeuclidean_mxfp6e2m3_best>);
    run_kernel_case("nk_spatial_mxfp6e3m2_best", test_spatial_block_scaled<mxfp6e3m2_t>, serial,
                    cpu_best<nk_angular_mxfp6e3m2_best>, cpu_best<nk_euclidean_mxfp6e3m2_best>,
                    cpu_best<nk_sqeuclidean_mxfp6e3m2_best>);
    run_kernel_case("nk_spatial_mxfp8e4m3_best", test_spatial_block_scaled<mxfp8e4m3_t>, serial,
                    cpu_best<nk_angular_mxfp8e4m3_best>, cpu_best<nk_euclidean_mxfp8e4m3_best>,
                    cpu_best<nk_sqeuclidean_mxfp8e4m3_best>);
    run_kernel_case("nk_spatial_mxfp8e5m2_best", test_spatial_block_scaled<mxfp8e5m2_t>, serial,
                    cpu_best<nk_angular_mxfp8e5m2_best>, cpu_best<nk_euclidean_mxfp8e5m2_best>,
                    cpu_best<nk_sqeuclidean_mxfp8e5m2_best>);
    run_kernel_case("nk_angular_e3m2_best", test_angular<e3m2_t>, serial, cpu_best<nk_angular_e3m2_best>);
    run_kernel_case("nk_sqeuclidean_i4_best", test_sqeuclidean<i4x2_t>, serial, cpu_best<nk_sqeuclidean_i4_best>);
    run_kernel_case("nk_sqeuclidean_u4_best", test_sqeuclidean<u4x2_t>, serial, cpu_best<nk_sqeuclidean_u4_best>);
    run_kernel_case("nk_sqeuclidean_u1_best", test_sqeuclidean<u1x8_t>, serial, cpu_best<nk_sqeuclidean_u1_best>);
    run_kernel_case("nk_euclidean_i4_best", test_euclidean<i4x2_t>, serial, cpu_best<nk_euclidean_i4_best>);
    run_kernel_case("nk_euclidean_u4_best", test_euclidean<u4x2_t>, serial, cpu_best<nk_euclidean_u4_best>);
    run_kernel_case("nk_angular_i4_best", test_angular<i4x2_t>, serial, cpu_best<nk_angular_i4_best>);
    run_kernel_case("nk_angular_u4_best", test_angular<u4x2_t>, serial, cpu_best<nk_angular_u4_best>);
    run_kernel_case("nk_angular_e4m3_best", test_angular<e4m3_t>, serial, cpu_best<nk_angular_e4m3_best>);
    run_kernel_case("nk_sqeuclidean_e4m3_best", test_sqeuclidean<e4m3_t>, serial, cpu_best<nk_sqeuclidean_e4m3_best>);
    run_kernel_case("nk_euclidean_e4m3_best", test_euclidean<e4m3_t>, serial, cpu_best<nk_euclidean_e4m3_best>);
    run_kernel_case("nk_angular_e5m2_best", test_angular<e5m2_t>, serial, cpu_best<nk_angular_e5m2_best>);
    run_kernel_case("nk_sqeuclidean_e5m2_best", test_sqeuclidean<e5m2_t>, serial, cpu_best<nk_sqeuclidean_e5m2_best>);
    run_kernel_case("nk_euclidean_e5m2_best", test_euclidean<e5m2_t>, serial, cpu_best<nk_euclidean_e5m2_best>);
    run_kernel_case("nk_angular_i8_best", test_angular<i8_t>, serial, cpu_best<nk_angular_i8_best>);
    run_kernel_case("nk_sqeuclidean_i8_best", test_sqeuclidean<i8_t>, serial, cpu_best<nk_sqeuclidean_i8_best>);
    run_kernel_case("nk_euclidean_i8_best", test_euclidean<i8_t>, serial, cpu_best<nk_euclidean_i8_best>);
    run_kernel_case("nk_angular_u8_best", test_angular<u8_t>, serial, cpu_best<nk_angular_u8_best>);
    run_kernel_case("nk_sqeuclidean_u8_best", test_sqeuclidean<u8_t>, serial, cpu_best<nk_sqeuclidean_u8_best>);
    run_kernel_case("nk_euclidean_u8_best", test_euclidean<u8_t>, serial, cpu_best<nk_euclidean_u8_best>);

#if NUMKONG_TARGET_NEON
    run_kernel_case("nk_sqeuclidean_f64_neon", test_sqeuclidean<f64_t>, nk_cap_neon_k, nk_sqeuclidean_f64_neon);
    run_kernel_case("nk_sqeuclidean_f32_neon", test_sqeuclidean<f32_t>, nk_cap_neon_k, nk_sqeuclidean_f32_neon);
    run_kernel_case("nk_sqeuclidean_bf16_neon", test_sqeuclidean<bf16_t>, nk_cap_neon_k, nk_sqeuclidean_bf16_neon);
    run_kernel_case("nk_sqeuclidean_f16_neon", test_sqeuclidean<f16_t>, nk_cap_neon_k, nk_sqeuclidean_f16_neon);
    run_kernel_case("nk_sqeuclidean_e5m2_neon", test_sqeuclidean<e5m2_t>, nk_cap_neon_k, nk_sqeuclidean_e5m2_neon);
    run_kernel_case("nk_sqeuclidean_e4m3_neon", test_sqeuclidean<e4m3_t>, nk_cap_neon_k, nk_sqeuclidean_e4m3_neon);
    run_kernel_case("nk_sqeuclidean_e3m2_neon", test_sqeuclidean<e3m2_t>, nk_cap_neon_k, nk_sqeuclidean_e3m2_neon);
    run_kernel_case("nk_sqeuclidean_e2m3_neon", test_sqeuclidean<e2m3_t>, nk_cap_neon_k, nk_sqeuclidean_e2m3_neon);
    run_kernel_case("nk_euclidean_f64_neon", test_euclidean<f64_t>, nk_cap_neon_k, nk_euclidean_f64_neon);
    run_kernel_case("nk_euclidean_f32_neon", test_euclidean<f32_t>, nk_cap_neon_k, nk_euclidean_f32_neon);
    run_kernel_case("nk_euclidean_bf16_neon", test_euclidean<bf16_t>, nk_cap_neon_k, nk_euclidean_bf16_neon);
    run_kernel_case("nk_euclidean_f16_neon", test_euclidean<f16_t>, nk_cap_neon_k, nk_euclidean_f16_neon);
    run_kernel_case("nk_euclidean_e5m2_neon", test_euclidean<e5m2_t>, nk_cap_neon_k, nk_euclidean_e5m2_neon);
    run_kernel_case("nk_euclidean_e4m3_neon", test_euclidean<e4m3_t>, nk_cap_neon_k, nk_euclidean_e4m3_neon);
    run_kernel_case("nk_euclidean_e3m2_neon", test_euclidean<e3m2_t>, nk_cap_neon_k, nk_euclidean_e3m2_neon);
    run_kernel_case("nk_euclidean_e2m3_neon", test_euclidean<e2m3_t>, nk_cap_neon_k, nk_euclidean_e2m3_neon);
    run_kernel_case("nk_angular_f64_neon", test_angular<f64_t>, nk_cap_neon_k, nk_angular_f64_neon);
    run_kernel_case("nk_angular_f32_neon", test_angular<f32_t>, nk_cap_neon_k, nk_angular_f32_neon);
    run_kernel_case("nk_angular_bf16_neon", test_angular<bf16_t>, nk_cap_neon_k, nk_angular_bf16_neon);
    run_kernel_case("nk_angular_f16_neon", test_angular<f16_t>, nk_cap_neon_k, nk_angular_f16_neon);
    run_kernel_case("nk_angular_e5m2_neon", test_angular<e5m2_t>, nk_cap_neon_k, nk_angular_e5m2_neon);
    run_kernel_case("nk_angular_e4m3_neon", test_angular<e4m3_t>, nk_cap_neon_k, nk_angular_e4m3_neon);
    run_kernel_case("nk_angular_e3m2_neon", test_angular<e3m2_t>, nk_cap_neon_k, nk_angular_e3m2_neon);
    run_kernel_case("nk_angular_e2m3_neon", test_angular<e2m3_t>, nk_cap_neon_k, nk_angular_e2m3_neon);
    run_kernel_case("nk_sqeuclidean_u1_neon", test_sqeuclidean<u1x8_t>, nk_cap_neon_k, nk_sqeuclidean_u1_neon);
    run_kernel_case("nk_spatial_nvfp4_neon", test_spatial_block_scaled<nvfp4_t>, nk_cap_neon_k, nk_angular_nvfp4_neon,
                    nk_euclidean_nvfp4_neon, nk_sqeuclidean_nvfp4_neon);
    run_kernel_case("nk_spatial_mxfp4_neon", test_spatial_block_scaled<mxfp4_t>, nk_cap_neon_k, nk_angular_mxfp4_neon,
                    nk_euclidean_mxfp4_neon, nk_sqeuclidean_mxfp4_neon);
    run_kernel_case("nk_spatial_mxfp6e2m3_neon", test_spatial_block_scaled<mxfp6e2m3_t>, nk_cap_neon_k,
                    nk_angular_mxfp6e2m3_neon, nk_euclidean_mxfp6e2m3_neon, nk_sqeuclidean_mxfp6e2m3_neon);
    run_kernel_case("nk_spatial_mxfp6e3m2_neon", test_spatial_block_scaled<mxfp6e3m2_t>, nk_cap_neon_k,
                    nk_angular_mxfp6e3m2_neon, nk_euclidean_mxfp6e3m2_neon, nk_sqeuclidean_mxfp6e3m2_neon);
    run_kernel_case("nk_spatial_mxfp8e4m3_neon", test_spatial_block_scaled<mxfp8e4m3_t>, nk_cap_neon_k,
                    nk_angular_mxfp8e4m3_neon, nk_euclidean_mxfp8e4m3_neon, nk_sqeuclidean_mxfp8e4m3_neon);
    run_kernel_case("nk_spatial_mxfp8e5m2_neon", test_spatial_block_scaled<mxfp8e5m2_t>, nk_cap_neon_k,
                    nk_angular_mxfp8e5m2_neon, nk_euclidean_mxfp8e5m2_neon, nk_sqeuclidean_mxfp8e5m2_neon);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT
    auto const neonbfdot = nk_cap_neonbfdot_k;
    run_kernel_case("nk_sqeuclidean_bf16_neonbfdot", test_sqeuclidean<bf16_t>, neonbfdot,
                    nk_sqeuclidean_bf16_neonbfdot);
    run_kernel_case("nk_euclidean_bf16_neonbfdot", test_euclidean<bf16_t>, neonbfdot, nk_euclidean_bf16_neonbfdot);
    run_kernel_case("nk_angular_bf16_neonbfdot", test_angular<bf16_t>, neonbfdot, nk_angular_bf16_neonbfdot);
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONSDOT
    auto const neonsdot = nk_cap_neonsdot_k;
    run_kernel_case("nk_sqeuclidean_e2m1_neonsdot", test_sqeuclidean<e2m1x2_t>, neonsdot, nk_sqeuclidean_e2m1_neonsdot);
    run_kernel_case("nk_angular_i8_neonsdot", test_angular<i8_t>, neonsdot, nk_angular_i8_neonsdot);
    run_kernel_case("nk_sqeuclidean_i8_neonsdot", test_sqeuclidean<i8_t>, neonsdot, nk_sqeuclidean_i8_neonsdot);
    run_kernel_case("nk_euclidean_i8_neonsdot", test_euclidean<i8_t>, neonsdot, nk_euclidean_i8_neonsdot);
    run_kernel_case("nk_angular_u8_neonsdot", test_angular<u8_t>, neonsdot, nk_angular_u8_neonsdot);
    run_kernel_case("nk_sqeuclidean_u8_neonsdot", test_sqeuclidean<u8_t>, neonsdot, nk_sqeuclidean_u8_neonsdot);
    run_kernel_case("nk_euclidean_u8_neonsdot", test_euclidean<u8_t>, neonsdot, nk_euclidean_u8_neonsdot);
    run_kernel_case("nk_angular_i4_neonsdot", test_angular<i4x2_t>, neonsdot, nk_angular_i4_neonsdot);
    run_kernel_case("nk_sqeuclidean_i4_neonsdot", test_sqeuclidean<i4x2_t>, neonsdot, nk_sqeuclidean_i4_neonsdot);
    run_kernel_case("nk_euclidean_i4_neonsdot", test_euclidean<i4x2_t>, neonsdot, nk_euclidean_i4_neonsdot);
    run_kernel_case("nk_angular_u4_neonsdot", test_angular<u4x2_t>, neonsdot, nk_angular_u4_neonsdot);
    run_kernel_case("nk_sqeuclidean_u4_neonsdot", test_sqeuclidean<u4x2_t>, neonsdot, nk_sqeuclidean_u4_neonsdot);
    run_kernel_case("nk_euclidean_u4_neonsdot", test_euclidean<u4x2_t>, neonsdot, nk_euclidean_u4_neonsdot);
    run_kernel_case("nk_spatial_nvfp4_neonsdot", test_spatial_block_scaled<nvfp4_t>, nk_cap_neonsdot_k,
                    nk_angular_nvfp4_neonsdot, nk_euclidean_nvfp4_neonsdot, nk_sqeuclidean_nvfp4_neonsdot);
    run_kernel_case("nk_spatial_mxfp4_neonsdot", test_spatial_block_scaled<mxfp4_t>, nk_cap_neonsdot_k,
                    nk_angular_mxfp4_neonsdot, nk_euclidean_mxfp4_neonsdot, nk_sqeuclidean_mxfp4_neonsdot);
    run_kernel_case("nk_spatial_mxfp6e2m3_neonsdot", test_spatial_block_scaled<mxfp6e2m3_t>, nk_cap_neonsdot_k,
                    nk_angular_mxfp6e2m3_neonsdot, nk_euclidean_mxfp6e2m3_neonsdot, nk_sqeuclidean_mxfp6e2m3_neonsdot);
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFHM
    run_kernel_case("nk_spatial_mxfp8e4m3_neonfhm", test_spatial_block_scaled<mxfp8e4m3_t>, nk_cap_neonfhm_k,
                    nk_angular_mxfp8e4m3_neonfhm, nk_euclidean_mxfp8e4m3_neonfhm, nk_sqeuclidean_mxfp8e4m3_neonfhm);
    run_kernel_case("nk_spatial_mxfp8e5m2_neonfhm", test_spatial_block_scaled<mxfp8e5m2_t>, nk_cap_neonfhm_k,
                    nk_angular_mxfp8e5m2_neonfhm, nk_euclidean_mxfp8e5m2_neonfhm, nk_sqeuclidean_mxfp8e5m2_neonfhm);
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONFP8
    auto const neonfp8 = nk_cap_neonfp8_k;
    run_kernel_case("nk_angular_e4m3_neonfp8", test_angular<e4m3_t>, neonfp8, nk_angular_e4m3_neonfp8);
    run_kernel_case("nk_sqeuclidean_e4m3_neonfp8", test_sqeuclidean<e4m3_t>, neonfp8, nk_sqeuclidean_e4m3_neonfp8);
    run_kernel_case("nk_euclidean_e4m3_neonfp8", test_euclidean<e4m3_t>, neonfp8, nk_euclidean_e4m3_neonfp8);
    run_kernel_case("nk_angular_e5m2_neonfp8", test_angular<e5m2_t>, neonfp8, nk_angular_e5m2_neonfp8);
    run_kernel_case("nk_sqeuclidean_e5m2_neonfp8", test_sqeuclidean<e5m2_t>, neonfp8, nk_sqeuclidean_e5m2_neonfp8);
    run_kernel_case("nk_euclidean_e5m2_neonfp8", test_euclidean<e5m2_t>, neonfp8, nk_euclidean_e5m2_neonfp8);
    run_kernel_case("nk_angular_e2m3_neonfp8", test_angular<e2m3_t>, neonfp8, nk_angular_e2m3_neonfp8);
    run_kernel_case("nk_sqeuclidean_e2m3_neonfp8", test_sqeuclidean<e2m3_t>, neonfp8, nk_sqeuclidean_e2m3_neonfp8);
    run_kernel_case("nk_euclidean_e2m3_neonfp8", test_euclidean<e2m3_t>, neonfp8, nk_euclidean_e2m3_neonfp8);
    run_kernel_case("nk_angular_e3m2_neonfp8", test_angular<e3m2_t>, neonfp8, nk_angular_e3m2_neonfp8);
    run_kernel_case("nk_sqeuclidean_e3m2_neonfp8", test_sqeuclidean<e3m2_t>, neonfp8, nk_sqeuclidean_e3m2_neonfp8);
    run_kernel_case("nk_euclidean_e3m2_neonfp8", test_euclidean<e3m2_t>, neonfp8, nk_euclidean_e3m2_neonfp8);
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_SVE
    run_kernel_case("nk_angular_f64_sve", test_angular<f64_t>, nk_cap_sve_k, nk_angular_f64_sve);
    run_kernel_case("nk_sqeuclidean_f64_sve", test_sqeuclidean<f64_t>, nk_cap_sve_k, nk_sqeuclidean_f64_sve);
    run_kernel_case("nk_euclidean_f64_sve", test_euclidean<f64_t>, nk_cap_sve_k, nk_euclidean_f64_sve);
    run_kernel_case("nk_angular_f32_sve", test_angular<f32_t>, nk_cap_sve_k, nk_angular_f32_sve);
    run_kernel_case("nk_sqeuclidean_f32_sve", test_sqeuclidean<f32_t>, nk_cap_sve_k, nk_sqeuclidean_f32_sve);
    run_kernel_case("nk_euclidean_f32_sve", test_euclidean<f32_t>, nk_cap_sve_k, nk_euclidean_f32_sve);
    run_kernel_case("nk_sqeuclidean_u1_sve", test_sqeuclidean<u1x8_t>, nk_cap_sve_k, nk_sqeuclidean_u1_sve);
#endif // NUMKONG_TARGET_SVE

#if NUMKONG_TARGET_SVEHALF
    auto const svehalf = nk_cap_svehalf_k;
    run_kernel_case("nk_angular_f16_svehalf", test_angular<f16_t>, svehalf, nk_angular_f16_svehalf);
    run_kernel_case("nk_sqeuclidean_f16_svehalf", test_sqeuclidean<f16_t>, svehalf, nk_sqeuclidean_f16_svehalf);
    run_kernel_case("nk_euclidean_f16_svehalf", test_euclidean<f16_t>, svehalf, nk_euclidean_f16_svehalf);
#endif // NUMKONG_TARGET_SVEHALF

#if NUMKONG_TARGET_SVEBFDOT
    auto const svebfdot = nk_cap_svebfdot_k;
    run_kernel_case("nk_angular_bf16_svebfdot", test_angular<bf16_t>, svebfdot, nk_angular_bf16_svebfdot);
    run_kernel_case("nk_sqeuclidean_bf16_svebfdot", test_sqeuclidean<bf16_t>, svebfdot, nk_sqeuclidean_bf16_svebfdot);
    run_kernel_case("nk_euclidean_bf16_svebfdot", test_euclidean<bf16_t>, svebfdot, nk_euclidean_bf16_svebfdot);
#endif // NUMKONG_TARGET_SVEBFDOT

#if NUMKONG_TARGET_SVESDOT
    run_kernel_case("nk_angular_i8_svesdot", test_angular<i8_t>, nk_cap_svesdot_k, nk_angular_i8_svesdot);
    run_kernel_case("nk_sqeuclidean_i8_svesdot", test_sqeuclidean<i8_t>, nk_cap_svesdot_k, nk_sqeuclidean_i8_svesdot);
    run_kernel_case("nk_euclidean_i8_svesdot", test_euclidean<i8_t>, nk_cap_svesdot_k, nk_euclidean_i8_svesdot);
    run_kernel_case("nk_angular_u8_svesdot", test_angular<u8_t>, nk_cap_svesdot_k, nk_angular_u8_svesdot);
    run_kernel_case("nk_sqeuclidean_u8_svesdot", test_sqeuclidean<u8_t>, nk_cap_svesdot_k, nk_sqeuclidean_u8_svesdot);
    run_kernel_case("nk_euclidean_u8_svesdot", test_euclidean<u8_t>, nk_cap_svesdot_k, nk_euclidean_u8_svesdot);
#endif // NUMKONG_TARGET_SVESDOT

#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("nk_angular_f64_haswell", test_angular<f64_t>, haswell, nk_angular_f64_haswell);
    run_kernel_case("nk_sqeuclidean_f64_haswell", test_sqeuclidean<f64_t>, haswell, nk_sqeuclidean_f64_haswell);
    run_kernel_case("nk_euclidean_f64_haswell", test_euclidean<f64_t>, haswell, nk_euclidean_f64_haswell);
    run_kernel_case("nk_angular_f32_haswell", test_angular<f32_t>, haswell, nk_angular_f32_haswell);
    run_kernel_case("nk_sqeuclidean_f32_haswell", test_sqeuclidean<f32_t>, haswell, nk_sqeuclidean_f32_haswell);
    run_kernel_case("nk_euclidean_f32_haswell", test_euclidean<f32_t>, haswell, nk_euclidean_f32_haswell);
    run_kernel_case("nk_angular_bf16_haswell", test_angular<bf16_t>, haswell, nk_angular_bf16_haswell);
    run_kernel_case("nk_sqeuclidean_bf16_haswell", test_sqeuclidean<bf16_t>, haswell, nk_sqeuclidean_bf16_haswell);
    run_kernel_case("nk_euclidean_bf16_haswell", test_euclidean<bf16_t>, haswell, nk_euclidean_bf16_haswell);
    run_kernel_case("nk_angular_f16_haswell", test_angular<f16_t>, haswell, nk_angular_f16_haswell);
    run_kernel_case("nk_sqeuclidean_f16_haswell", test_sqeuclidean<f16_t>, haswell, nk_sqeuclidean_f16_haswell);
    run_kernel_case("nk_euclidean_f16_haswell", test_euclidean<f16_t>, haswell, nk_euclidean_f16_haswell);
    run_kernel_case("nk_angular_e5m2_haswell", test_angular<e5m2_t>, haswell, nk_angular_e5m2_haswell);
    run_kernel_case("nk_sqeuclidean_e5m2_haswell", test_sqeuclidean<e5m2_t>, haswell, nk_sqeuclidean_e5m2_haswell);
    run_kernel_case("nk_euclidean_e5m2_haswell", test_euclidean<e5m2_t>, haswell, nk_euclidean_e5m2_haswell);
    run_kernel_case("nk_angular_e4m3_haswell", test_angular<e4m3_t>, haswell, nk_angular_e4m3_haswell);
    run_kernel_case("nk_sqeuclidean_e4m3_haswell", test_sqeuclidean<e4m3_t>, haswell, nk_sqeuclidean_e4m3_haswell);
    run_kernel_case("nk_euclidean_e4m3_haswell", test_euclidean<e4m3_t>, haswell, nk_euclidean_e4m3_haswell);
    run_kernel_case("nk_angular_e3m2_haswell", test_angular<e3m2_t>, haswell, nk_angular_e3m2_haswell);
    run_kernel_case("nk_sqeuclidean_e3m2_haswell", test_sqeuclidean<e3m2_t>, haswell, nk_sqeuclidean_e3m2_haswell);
    run_kernel_case("nk_euclidean_e3m2_haswell", test_euclidean<e3m2_t>, haswell, nk_euclidean_e3m2_haswell);
    run_kernel_case("nk_angular_e2m3_haswell", test_angular<e2m3_t>, haswell, nk_angular_e2m3_haswell);
    run_kernel_case("nk_sqeuclidean_e2m3_haswell", test_sqeuclidean<e2m3_t>, haswell, nk_sqeuclidean_e2m3_haswell);
    run_kernel_case("nk_euclidean_e2m3_haswell", test_euclidean<e2m3_t>, haswell, nk_euclidean_e2m3_haswell);
    run_kernel_case("nk_sqeuclidean_e2m1_haswell", test_sqeuclidean<e2m1x2_t>, haswell, nk_sqeuclidean_e2m1_haswell);
    run_kernel_case("nk_angular_i8_haswell", test_angular<i8_t>, haswell, nk_angular_i8_haswell);
    run_kernel_case("nk_sqeuclidean_i8_haswell", test_sqeuclidean<i8_t>, haswell, nk_sqeuclidean_i8_haswell);
    run_kernel_case("nk_euclidean_i8_haswell", test_euclidean<i8_t>, haswell, nk_euclidean_i8_haswell);
    run_kernel_case("nk_angular_u8_haswell", test_angular<u8_t>, haswell, nk_angular_u8_haswell);
    run_kernel_case("nk_sqeuclidean_u8_haswell", test_sqeuclidean<u8_t>, haswell, nk_sqeuclidean_u8_haswell);
    run_kernel_case("nk_euclidean_u8_haswell", test_euclidean<u8_t>, haswell, nk_euclidean_u8_haswell);
    run_kernel_case("nk_sqeuclidean_u1_haswell", test_sqeuclidean<u1x8_t>, haswell, nk_sqeuclidean_u1_haswell);
    run_kernel_case("nk_spatial_nvfp4_haswell", test_spatial_block_scaled<nvfp4_t>, nk_cap_haswell_k,
                    nk_angular_nvfp4_haswell, nk_euclidean_nvfp4_haswell, nk_sqeuclidean_nvfp4_haswell);
    run_kernel_case("nk_spatial_mxfp4_haswell", test_spatial_block_scaled<mxfp4_t>, nk_cap_haswell_k,
                    nk_angular_mxfp4_haswell, nk_euclidean_mxfp4_haswell, nk_sqeuclidean_mxfp4_haswell);
    run_kernel_case("nk_spatial_mxfp6e2m3_haswell", test_spatial_block_scaled<mxfp6e2m3_t>, nk_cap_haswell_k,
                    nk_angular_mxfp6e2m3_haswell, nk_euclidean_mxfp6e2m3_haswell, nk_sqeuclidean_mxfp6e2m3_haswell);
    run_kernel_case("nk_spatial_mxfp6e3m2_haswell", test_spatial_block_scaled<mxfp6e3m2_t>, nk_cap_haswell_k,
                    nk_angular_mxfp6e3m2_haswell, nk_euclidean_mxfp6e3m2_haswell, nk_sqeuclidean_mxfp6e3m2_haswell);
    run_kernel_case("nk_spatial_mxfp8e4m3_haswell", test_spatial_block_scaled<mxfp8e4m3_t>, nk_cap_haswell_k,
                    nk_angular_mxfp8e4m3_haswell, nk_euclidean_mxfp8e4m3_haswell, nk_sqeuclidean_mxfp8e4m3_haswell);
    run_kernel_case("nk_spatial_mxfp8e5m2_haswell", test_spatial_block_scaled<mxfp8e5m2_t>, nk_cap_haswell_k,
                    nk_angular_mxfp8e5m2_haswell, nk_euclidean_mxfp8e5m2_haswell, nk_sqeuclidean_mxfp8e5m2_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    auto const skylake = nk_cap_skylake_k;
    run_kernel_case("nk_angular_f64_skylake", test_angular<f64_t>, skylake, nk_angular_f64_skylake);
    run_kernel_case("nk_sqeuclidean_f64_skylake", test_sqeuclidean<f64_t>, skylake, nk_sqeuclidean_f64_skylake);
    run_kernel_case("nk_euclidean_f64_skylake", test_euclidean<f64_t>, skylake, nk_euclidean_f64_skylake);
    run_kernel_case("nk_angular_f32_skylake", test_angular<f32_t>, skylake, nk_angular_f32_skylake);
    run_kernel_case("nk_sqeuclidean_f32_skylake", test_sqeuclidean<f32_t>, skylake, nk_sqeuclidean_f32_skylake);
    run_kernel_case("nk_euclidean_f32_skylake", test_euclidean<f32_t>, skylake, nk_euclidean_f32_skylake);
    run_kernel_case("nk_angular_f16_skylake", test_angular<f16_t>, skylake, nk_angular_f16_skylake);
    run_kernel_case("nk_sqeuclidean_f16_skylake", test_sqeuclidean<f16_t>, skylake, nk_sqeuclidean_f16_skylake);
    run_kernel_case("nk_euclidean_f16_skylake", test_euclidean<f16_t>, skylake, nk_euclidean_f16_skylake);
    run_kernel_case("nk_angular_e5m2_skylake", test_angular<e5m2_t>, skylake, nk_angular_e5m2_skylake);
    run_kernel_case("nk_sqeuclidean_e5m2_skylake", test_sqeuclidean<e5m2_t>, skylake, nk_sqeuclidean_e5m2_skylake);
    run_kernel_case("nk_euclidean_e5m2_skylake", test_euclidean<e5m2_t>, skylake, nk_euclidean_e5m2_skylake);
    run_kernel_case("nk_angular_e4m3_skylake", test_angular<e4m3_t>, skylake, nk_angular_e4m3_skylake);
    run_kernel_case("nk_sqeuclidean_e4m3_skylake", test_sqeuclidean<e4m3_t>, skylake, nk_sqeuclidean_e4m3_skylake);
    run_kernel_case("nk_euclidean_e4m3_skylake", test_euclidean<e4m3_t>, skylake, nk_euclidean_e4m3_skylake);
    run_kernel_case("nk_angular_e3m2_skylake", test_angular<e3m2_t>, skylake, nk_angular_e3m2_skylake);
    run_kernel_case("nk_sqeuclidean_e3m2_skylake", test_sqeuclidean<e3m2_t>, skylake, nk_sqeuclidean_e3m2_skylake);
    run_kernel_case("nk_euclidean_e3m2_skylake", test_euclidean<e3m2_t>, skylake, nk_euclidean_e3m2_skylake);
    run_kernel_case("nk_angular_e2m3_skylake", test_angular<e2m3_t>, skylake, nk_angular_e2m3_skylake);
    run_kernel_case("nk_sqeuclidean_e2m3_skylake", test_sqeuclidean<e2m3_t>, skylake, nk_sqeuclidean_e2m3_skylake);
    run_kernel_case("nk_euclidean_e2m3_skylake", test_euclidean<e2m3_t>, skylake, nk_euclidean_e2m3_skylake);
    run_kernel_case("nk_sqeuclidean_e2m1_skylake", test_sqeuclidean<e2m1x2_t>, skylake, nk_sqeuclidean_e2m1_skylake);
    run_kernel_case("nk_spatial_nvfp4_skylake", test_spatial_block_scaled<nvfp4_t>, nk_cap_skylake_k,
                    nk_angular_nvfp4_skylake, nk_euclidean_nvfp4_skylake, nk_sqeuclidean_nvfp4_skylake);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
    auto const icelake = nk_cap_icelake_k;
    run_kernel_case("nk_angular_i8_icelake", test_angular<i8_t>, icelake, nk_angular_i8_icelake);
    run_kernel_case("nk_sqeuclidean_i8_icelake", test_sqeuclidean<i8_t>, icelake, nk_sqeuclidean_i8_icelake);
    run_kernel_case("nk_euclidean_i8_icelake", test_euclidean<i8_t>, icelake, nk_euclidean_i8_icelake);
    run_kernel_case("nk_angular_u8_icelake", test_angular<u8_t>, icelake, nk_angular_u8_icelake);
    run_kernel_case("nk_sqeuclidean_u8_icelake", test_sqeuclidean<u8_t>, icelake, nk_sqeuclidean_u8_icelake);
    run_kernel_case("nk_euclidean_u8_icelake", test_euclidean<u8_t>, icelake, nk_euclidean_u8_icelake);
    run_kernel_case("nk_angular_i4_icelake", test_angular<i4x2_t>, icelake, nk_angular_i4_icelake);
    run_kernel_case("nk_sqeuclidean_i4_icelake", test_sqeuclidean<i4x2_t>, icelake, nk_sqeuclidean_i4_icelake);
    run_kernel_case("nk_euclidean_i4_icelake", test_euclidean<i4x2_t>, icelake, nk_euclidean_i4_icelake);
    run_kernel_case("nk_angular_u4_icelake", test_angular<u4x2_t>, icelake, nk_angular_u4_icelake);
    run_kernel_case("nk_sqeuclidean_u4_icelake", test_sqeuclidean<u4x2_t>, icelake, nk_sqeuclidean_u4_icelake);
    run_kernel_case("nk_euclidean_u4_icelake", test_euclidean<u4x2_t>, icelake, nk_euclidean_u4_icelake);
    run_kernel_case("nk_sqeuclidean_u1_icelake", test_sqeuclidean<u1x8_t>, icelake, nk_sqeuclidean_u1_icelake);
    run_kernel_case("nk_angular_e4m3_icelake", test_angular<e4m3_t>, icelake, nk_angular_e4m3_icelake);
    run_kernel_case("nk_sqeuclidean_e4m3_icelake", test_sqeuclidean<e4m3_t>, icelake, nk_sqeuclidean_e4m3_icelake);
    run_kernel_case("nk_euclidean_e4m3_icelake", test_euclidean<e4m3_t>, icelake, nk_euclidean_e4m3_icelake);
    run_kernel_case("nk_angular_e2m3_icelake", test_angular<e2m3_t>, icelake, nk_angular_e2m3_icelake);
    run_kernel_case("nk_sqeuclidean_e2m3_icelake", test_sqeuclidean<e2m3_t>, icelake, nk_sqeuclidean_e2m3_icelake);
    run_kernel_case("nk_euclidean_e2m3_icelake", test_euclidean<e2m3_t>, icelake, nk_euclidean_e2m3_icelake);
    run_kernel_case("nk_angular_e3m2_icelake", test_angular<e3m2_t>, icelake, nk_angular_e3m2_icelake);
    run_kernel_case("nk_sqeuclidean_e3m2_icelake", test_sqeuclidean<e3m2_t>, icelake, nk_sqeuclidean_e3m2_icelake);
    run_kernel_case("nk_euclidean_e3m2_icelake", test_euclidean<e3m2_t>, icelake, nk_euclidean_e3m2_icelake);
    run_kernel_case("nk_spatial_nvfp4_icelake", test_spatial_block_scaled<nvfp4_t>, nk_cap_icelake_k,
                    nk_angular_nvfp4_icelake, nk_euclidean_nvfp4_icelake, nk_sqeuclidean_nvfp4_icelake);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA
    run_kernel_case("nk_angular_bf16_genoa", test_angular<bf16_t>, nk_cap_genoa_k, nk_angular_bf16_genoa);
    run_kernel_case("nk_sqeuclidean_bf16_genoa", test_sqeuclidean<bf16_t>, nk_cap_genoa_k, nk_sqeuclidean_bf16_genoa);
    run_kernel_case("nk_euclidean_bf16_genoa", test_euclidean<bf16_t>, nk_cap_genoa_k, nk_euclidean_bf16_genoa);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_DIAMOND
    auto const diamond = nk_cap_diamond_k;
    run_kernel_case("nk_angular_f16_diamond", test_angular<f16_t>, diamond, nk_angular_f16_diamond);
    run_kernel_case("nk_sqeuclidean_f16_diamond", test_sqeuclidean<f16_t>, diamond, nk_sqeuclidean_f16_diamond);
    run_kernel_case("nk_euclidean_f16_diamond", test_euclidean<f16_t>, diamond, nk_euclidean_f16_diamond);
    run_kernel_case("nk_angular_e4m3_diamond", test_angular<e4m3_t>, diamond, nk_angular_e4m3_diamond);
    run_kernel_case("nk_sqeuclidean_e4m3_diamond", test_sqeuclidean<e4m3_t>, diamond, nk_sqeuclidean_e4m3_diamond);
    run_kernel_case("nk_euclidean_e4m3_diamond", test_euclidean<e4m3_t>, diamond, nk_euclidean_e4m3_diamond);
    run_kernel_case("nk_angular_e5m2_diamond", test_angular<e5m2_t>, diamond, nk_angular_e5m2_diamond);
    run_kernel_case("nk_sqeuclidean_e5m2_diamond", test_sqeuclidean<e5m2_t>, diamond, nk_sqeuclidean_e5m2_diamond);
    run_kernel_case("nk_euclidean_e5m2_diamond", test_euclidean<e5m2_t>, diamond, nk_euclidean_e5m2_diamond);
    run_kernel_case("nk_spatial_nvfp4_diamond", test_spatial_block_scaled<nvfp4_t>, nk_cap_diamond_k,
                    nk_angular_nvfp4_diamond, nk_euclidean_nvfp4_diamond, nk_sqeuclidean_nvfp4_diamond);
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_ALDER
    run_kernel_case("nk_angular_e3m2_alder", test_angular<e3m2_t>, nk_cap_alder_k, nk_angular_e3m2_alder);
    run_kernel_case("nk_sqeuclidean_e3m2_alder", test_sqeuclidean<e3m2_t>, nk_cap_alder_k, nk_sqeuclidean_e3m2_alder);
    run_kernel_case("nk_euclidean_e3m2_alder", test_euclidean<e3m2_t>, nk_cap_alder_k, nk_euclidean_e3m2_alder);
    run_kernel_case("nk_angular_e2m3_alder", test_angular<e2m3_t>, nk_cap_alder_k, nk_angular_e2m3_alder);
    run_kernel_case("nk_sqeuclidean_e2m3_alder", test_sqeuclidean<e2m3_t>, nk_cap_alder_k, nk_sqeuclidean_e2m3_alder);
    run_kernel_case("nk_euclidean_e2m3_alder", test_euclidean<e2m3_t>, nk_cap_alder_k, nk_euclidean_e2m3_alder);
    run_kernel_case("nk_sqeuclidean_e2m1_alder", test_sqeuclidean<e2m1x2_t>, nk_cap_alder_k, nk_sqeuclidean_e2m1_alder);
    run_kernel_case("nk_angular_i8_alder", test_angular<i8_t>, nk_cap_alder_k, nk_angular_i8_alder);
    run_kernel_case("nk_sqeuclidean_i8_alder", test_sqeuclidean<i8_t>, nk_cap_alder_k, nk_sqeuclidean_i8_alder);
    run_kernel_case("nk_euclidean_i8_alder", test_euclidean<i8_t>, nk_cap_alder_k, nk_euclidean_i8_alder);
    run_kernel_case("nk_angular_u8_alder", test_angular<u8_t>, nk_cap_alder_k, nk_angular_u8_alder);
    run_kernel_case("nk_sqeuclidean_u8_alder", test_sqeuclidean<u8_t>, nk_cap_alder_k, nk_sqeuclidean_u8_alder);
    run_kernel_case("nk_euclidean_u8_alder", test_euclidean<u8_t>, nk_cap_alder_k, nk_euclidean_u8_alder);
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA
    auto const sierra = nk_cap_sierra_k;
    run_kernel_case("nk_angular_e2m3_sierra", test_angular<e2m3_t>, sierra, nk_angular_e2m3_sierra);
    run_kernel_case("nk_sqeuclidean_e2m3_sierra", test_sqeuclidean<e2m3_t>, sierra, nk_sqeuclidean_e2m3_sierra);
    run_kernel_case("nk_euclidean_e2m3_sierra", test_euclidean<e2m3_t>, sierra, nk_euclidean_e2m3_sierra);
    run_kernel_case("nk_angular_e3m2_sierra", test_angular<e3m2_t>, sierra, nk_angular_e3m2_sierra);
    run_kernel_case("nk_sqeuclidean_e3m2_sierra", test_sqeuclidean<e3m2_t>, sierra, nk_sqeuclidean_e3m2_sierra);
    run_kernel_case("nk_euclidean_e3m2_sierra", test_euclidean<e3m2_t>, sierra, nk_euclidean_e3m2_sierra);
    run_kernel_case("nk_sqeuclidean_e2m1_sierra", test_sqeuclidean<e2m1x2_t>, sierra, nk_sqeuclidean_e2m1_sierra);
    run_kernel_case("nk_angular_i8_sierra", test_angular<i8_t>, sierra, nk_angular_i8_sierra);
    run_kernel_case("nk_sqeuclidean_i8_sierra", test_sqeuclidean<i8_t>, sierra, nk_sqeuclidean_i8_sierra);
    run_kernel_case("nk_euclidean_i8_sierra", test_euclidean<i8_t>, sierra, nk_euclidean_i8_sierra);
    run_kernel_case("nk_angular_u8_sierra", test_angular<u8_t>, sierra, nk_angular_u8_sierra);
    run_kernel_case("nk_sqeuclidean_u8_sierra", test_sqeuclidean<u8_t>, sierra, nk_sqeuclidean_u8_sierra);
    run_kernel_case("nk_euclidean_u8_sierra", test_euclidean<u8_t>, sierra, nk_euclidean_u8_sierra);
    run_kernel_case("nk_spatial_nvfp4_sierra", test_spatial_block_scaled<nvfp4_t>, nk_cap_sierra_k,
                    nk_angular_nvfp4_sierra, nk_euclidean_nvfp4_sierra, nk_sqeuclidean_nvfp4_sierra);
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_angular_f64_rvv", test_angular<f64_t>, nk_cap_rvv_k, nk_angular_f64_rvv);
    run_kernel_case("nk_sqeuclidean_f64_rvv", test_sqeuclidean<f64_t>, nk_cap_rvv_k, nk_sqeuclidean_f64_rvv);
    run_kernel_case("nk_euclidean_f64_rvv", test_euclidean<f64_t>, nk_cap_rvv_k, nk_euclidean_f64_rvv);
    run_kernel_case("nk_angular_f32_rvv", test_angular<f32_t>, nk_cap_rvv_k, nk_angular_f32_rvv);
    run_kernel_case("nk_sqeuclidean_f32_rvv", test_sqeuclidean<f32_t>, nk_cap_rvv_k, nk_sqeuclidean_f32_rvv);
    run_kernel_case("nk_euclidean_f32_rvv", test_euclidean<f32_t>, nk_cap_rvv_k, nk_euclidean_f32_rvv);
    run_kernel_case("nk_angular_bf16_rvv", test_angular<bf16_t>, nk_cap_rvv_k, nk_angular_bf16_rvv);
    run_kernel_case("nk_sqeuclidean_bf16_rvv", test_sqeuclidean<bf16_t>, nk_cap_rvv_k, nk_sqeuclidean_bf16_rvv);
    run_kernel_case("nk_euclidean_bf16_rvv", test_euclidean<bf16_t>, nk_cap_rvv_k, nk_euclidean_bf16_rvv);
    run_kernel_case("nk_angular_f16_rvv", test_angular<f16_t>, nk_cap_rvv_k, nk_angular_f16_rvv);
    run_kernel_case("nk_sqeuclidean_f16_rvv", test_sqeuclidean<f16_t>, nk_cap_rvv_k, nk_sqeuclidean_f16_rvv);
    run_kernel_case("nk_euclidean_f16_rvv", test_euclidean<f16_t>, nk_cap_rvv_k, nk_euclidean_f16_rvv);
    run_kernel_case("nk_angular_e5m2_rvv", test_angular<e5m2_t>, nk_cap_rvv_k, nk_angular_e5m2_rvv);
    run_kernel_case("nk_sqeuclidean_e5m2_rvv", test_sqeuclidean<e5m2_t>, nk_cap_rvv_k, nk_sqeuclidean_e5m2_rvv);
    run_kernel_case("nk_euclidean_e5m2_rvv", test_euclidean<e5m2_t>, nk_cap_rvv_k, nk_euclidean_e5m2_rvv);
    run_kernel_case("nk_angular_e4m3_rvv", test_angular<e4m3_t>, nk_cap_rvv_k, nk_angular_e4m3_rvv);
    run_kernel_case("nk_sqeuclidean_e4m3_rvv", test_sqeuclidean<e4m3_t>, nk_cap_rvv_k, nk_sqeuclidean_e4m3_rvv);
    run_kernel_case("nk_euclidean_e4m3_rvv", test_euclidean<e4m3_t>, nk_cap_rvv_k, nk_euclidean_e4m3_rvv);
    run_kernel_case("nk_sqeuclidean_e2m1_rvv", test_sqeuclidean<e2m1x2_t>, nk_cap_rvv_k, nk_sqeuclidean_e2m1_rvv);
    run_kernel_case("nk_angular_i8_rvv", test_angular<i8_t>, nk_cap_rvv_k, nk_angular_i8_rvv);
    run_kernel_case("nk_sqeuclidean_i8_rvv", test_sqeuclidean<i8_t>, nk_cap_rvv_k, nk_sqeuclidean_i8_rvv);
    run_kernel_case("nk_euclidean_i8_rvv", test_euclidean<i8_t>, nk_cap_rvv_k, nk_euclidean_i8_rvv);
    run_kernel_case("nk_angular_u8_rvv", test_angular<u8_t>, nk_cap_rvv_k, nk_angular_u8_rvv);
    run_kernel_case("nk_sqeuclidean_u8_rvv", test_sqeuclidean<u8_t>, nk_cap_rvv_k, nk_sqeuclidean_u8_rvv);
    run_kernel_case("nk_euclidean_u8_rvv", test_euclidean<u8_t>, nk_cap_rvv_k, nk_euclidean_u8_rvv);
    run_kernel_case("nk_angular_i4_rvv", test_angular<i4x2_t>, nk_cap_rvv_k, nk_angular_i4_rvv);
    run_kernel_case("nk_sqeuclidean_i4_rvv", test_sqeuclidean<i4x2_t>, nk_cap_rvv_k, nk_sqeuclidean_i4_rvv);
    run_kernel_case("nk_euclidean_i4_rvv", test_euclidean<i4x2_t>, nk_cap_rvv_k, nk_euclidean_i4_rvv);
    run_kernel_case("nk_angular_u4_rvv", test_angular<u4x2_t>, nk_cap_rvv_k, nk_angular_u4_rvv);
    run_kernel_case("nk_sqeuclidean_u4_rvv", test_sqeuclidean<u4x2_t>, nk_cap_rvv_k, nk_sqeuclidean_u4_rvv);
    run_kernel_case("nk_euclidean_u4_rvv", test_euclidean<u4x2_t>, nk_cap_rvv_k, nk_euclidean_u4_rvv);
    run_kernel_case("nk_sqeuclidean_u1_rvv", test_sqeuclidean<u1x8_t>, nk_cap_rvv_k, nk_sqeuclidean_u1_rvv);
    run_kernel_case("nk_spatial_nvfp4_rvv", test_spatial_block_scaled<nvfp4_t>, nk_cap_rvv_k, nk_angular_nvfp4_rvv,
                    nk_euclidean_nvfp4_rvv, nk_sqeuclidean_nvfp4_rvv);
    run_kernel_case("nk_spatial_mxfp4_rvv", test_spatial_block_scaled<mxfp4_t>, nk_cap_rvv_k, nk_angular_mxfp4_rvv,
                    nk_euclidean_mxfp4_rvv, nk_sqeuclidean_mxfp4_rvv);
    run_kernel_case("nk_spatial_mxfp6e2m3_rvv", test_spatial_block_scaled<mxfp6e2m3_t>, nk_cap_rvv_k,
                    nk_angular_mxfp6e2m3_rvv, nk_euclidean_mxfp6e2m3_rvv, nk_sqeuclidean_mxfp6e2m3_rvv);
    run_kernel_case("nk_spatial_mxfp6e3m2_rvv", test_spatial_block_scaled<mxfp6e3m2_t>, nk_cap_rvv_k,
                    nk_angular_mxfp6e3m2_rvv, nk_euclidean_mxfp6e3m2_rvv, nk_sqeuclidean_mxfp6e3m2_rvv);
    run_kernel_case("nk_spatial_mxfp8e4m3_rvv", test_spatial_block_scaled<mxfp8e4m3_t>, nk_cap_rvv_k,
                    nk_angular_mxfp8e4m3_rvv, nk_euclidean_mxfp8e4m3_rvv, nk_sqeuclidean_mxfp8e4m3_rvv);
    run_kernel_case("nk_spatial_mxfp8e5m2_rvv", test_spatial_block_scaled<mxfp8e5m2_t>, nk_cap_rvv_k,
                    nk_angular_mxfp8e5m2_rvv, nk_euclidean_mxfp8e5m2_rvv, nk_sqeuclidean_mxfp8e5m2_rvv);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_RVVBB
    run_kernel_case("nk_sqeuclidean_u1_rvvbb", test_sqeuclidean<u1x8_t>, nk_cap_rvvbb_k, nk_sqeuclidean_u1_rvvbb);
#endif // NUMKONG_TARGET_RVVBB

#if NUMKONG_TARGET_V128RELAXED
    auto const v128relaxed = nk_cap_v128relaxed_k;
    run_kernel_case("nk_sqeuclidean_f32_v128relaxed", test_sqeuclidean<f32_t>, v128relaxed,
                    nk_sqeuclidean_f32_v128relaxed);
    run_kernel_case("nk_sqeuclidean_f64_v128relaxed", test_sqeuclidean<f64_t>, v128relaxed,
                    nk_sqeuclidean_f64_v128relaxed);
    run_kernel_case("nk_sqeuclidean_f16_v128relaxed", test_sqeuclidean<f16_t>, v128relaxed,
                    nk_sqeuclidean_f16_v128relaxed);
    run_kernel_case("nk_sqeuclidean_bf16_v128relaxed", test_sqeuclidean<bf16_t>, v128relaxed,
                    nk_sqeuclidean_bf16_v128relaxed);
    run_kernel_case("nk_euclidean_f32_v128relaxed", test_euclidean<f32_t>, v128relaxed, nk_euclidean_f32_v128relaxed);
    run_kernel_case("nk_euclidean_f64_v128relaxed", test_euclidean<f64_t>, v128relaxed, nk_euclidean_f64_v128relaxed);
    run_kernel_case("nk_euclidean_f16_v128relaxed", test_euclidean<f16_t>, v128relaxed, nk_euclidean_f16_v128relaxed);
    run_kernel_case("nk_euclidean_bf16_v128relaxed", test_euclidean<bf16_t>, v128relaxed,
                    nk_euclidean_bf16_v128relaxed);
    run_kernel_case("nk_angular_f32_v128relaxed", test_angular<f32_t>, v128relaxed, nk_angular_f32_v128relaxed);
    run_kernel_case("nk_angular_f64_v128relaxed", test_angular<f64_t>, v128relaxed, nk_angular_f64_v128relaxed);
    run_kernel_case("nk_angular_f16_v128relaxed", test_angular<f16_t>, v128relaxed, nk_angular_f16_v128relaxed);
    run_kernel_case("nk_angular_bf16_v128relaxed", test_angular<bf16_t>, v128relaxed, nk_angular_bf16_v128relaxed);
    run_kernel_case("nk_sqeuclidean_u8_v128relaxed", test_sqeuclidean<u8_t>, v128relaxed,
                    nk_sqeuclidean_u8_v128relaxed);
    run_kernel_case("nk_euclidean_u8_v128relaxed", test_euclidean<u8_t>, v128relaxed, nk_euclidean_u8_v128relaxed);
    run_kernel_case("nk_angular_u8_v128relaxed", test_angular<u8_t>, v128relaxed, nk_angular_u8_v128relaxed);
    run_kernel_case("nk_sqeuclidean_i8_v128relaxed", test_sqeuclidean<i8_t>, v128relaxed,
                    nk_sqeuclidean_i8_v128relaxed);
    run_kernel_case("nk_euclidean_i8_v128relaxed", test_euclidean<i8_t>, v128relaxed, nk_euclidean_i8_v128relaxed);
    run_kernel_case("nk_angular_i8_v128relaxed", test_angular<i8_t>, v128relaxed, nk_angular_i8_v128relaxed);
    run_kernel_case("nk_sqeuclidean_e4m3_v128relaxed", test_sqeuclidean<e4m3_t>, v128relaxed,
                    nk_sqeuclidean_e4m3_v128relaxed);
    run_kernel_case("nk_euclidean_e4m3_v128relaxed", test_euclidean<e4m3_t>, v128relaxed,
                    nk_euclidean_e4m3_v128relaxed);
    run_kernel_case("nk_angular_e4m3_v128relaxed", test_angular<e4m3_t>, v128relaxed, nk_angular_e4m3_v128relaxed);
    run_kernel_case("nk_sqeuclidean_e5m2_v128relaxed", test_sqeuclidean<e5m2_t>, v128relaxed,
                    nk_sqeuclidean_e5m2_v128relaxed);
    run_kernel_case("nk_euclidean_e5m2_v128relaxed", test_euclidean<e5m2_t>, v128relaxed,
                    nk_euclidean_e5m2_v128relaxed);
    run_kernel_case("nk_angular_e5m2_v128relaxed", test_angular<e5m2_t>, v128relaxed, nk_angular_e5m2_v128relaxed);
    run_kernel_case("nk_sqeuclidean_e2m3_v128relaxed", test_sqeuclidean<e2m3_t>, v128relaxed,
                    nk_sqeuclidean_e2m3_v128relaxed);
    run_kernel_case("nk_euclidean_e2m3_v128relaxed", test_euclidean<e2m3_t>, v128relaxed,
                    nk_euclidean_e2m3_v128relaxed);
    run_kernel_case("nk_angular_e2m3_v128relaxed", test_angular<e2m3_t>, v128relaxed, nk_angular_e2m3_v128relaxed);
    run_kernel_case("nk_sqeuclidean_e3m2_v128relaxed", test_sqeuclidean<e3m2_t>, v128relaxed,
                    nk_sqeuclidean_e3m2_v128relaxed);
    run_kernel_case("nk_euclidean_e3m2_v128relaxed", test_euclidean<e3m2_t>, v128relaxed,
                    nk_euclidean_e3m2_v128relaxed);
    run_kernel_case("nk_angular_e3m2_v128relaxed", test_angular<e3m2_t>, v128relaxed, nk_angular_e3m2_v128relaxed);
    run_kernel_case("nk_sqeuclidean_e2m1_v128relaxed", test_sqeuclidean<e2m1x2_t>, v128relaxed,
                    nk_sqeuclidean_e2m1_v128relaxed);
    run_kernel_case("nk_spatial_nvfp4_v128relaxed", test_spatial_block_scaled<nvfp4_t>, nk_cap_v128relaxed_k,
                    nk_angular_nvfp4_v128relaxed, nk_euclidean_nvfp4_v128relaxed, nk_sqeuclidean_nvfp4_v128relaxed);
    run_kernel_case("nk_spatial_mxfp4_v128relaxed", test_spatial_block_scaled<mxfp4_t>, nk_cap_v128relaxed_k,
                    nk_angular_mxfp4_v128relaxed, nk_euclidean_mxfp4_v128relaxed, nk_sqeuclidean_mxfp4_v128relaxed);
    run_kernel_case("nk_spatial_mxfp6e2m3_v128relaxed", test_spatial_block_scaled<mxfp6e2m3_t>, nk_cap_v128relaxed_k,
                    nk_angular_mxfp6e2m3_v128relaxed, nk_euclidean_mxfp6e2m3_v128relaxed,
                    nk_sqeuclidean_mxfp6e2m3_v128relaxed);
    run_kernel_case("nk_spatial_mxfp6e3m2_v128relaxed", test_spatial_block_scaled<mxfp6e3m2_t>, nk_cap_v128relaxed_k,
                    nk_angular_mxfp6e3m2_v128relaxed, nk_euclidean_mxfp6e3m2_v128relaxed,
                    nk_sqeuclidean_mxfp6e3m2_v128relaxed);
    run_kernel_case("nk_spatial_mxfp8e4m3_v128relaxed", test_spatial_block_scaled<mxfp8e4m3_t>, nk_cap_v128relaxed_k,
                    nk_angular_mxfp8e4m3_v128relaxed, nk_euclidean_mxfp8e4m3_v128relaxed,
                    nk_sqeuclidean_mxfp8e4m3_v128relaxed);
    run_kernel_case("nk_spatial_mxfp8e5m2_v128relaxed", test_spatial_block_scaled<mxfp8e5m2_t>, nk_cap_v128relaxed_k,
                    nk_angular_mxfp8e5m2_v128relaxed, nk_euclidean_mxfp8e5m2_v128relaxed,
                    nk_sqeuclidean_mxfp8e5m2_v128relaxed);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_V128
    run_kernel_case("nk_sqeuclidean_bf16_v128", test_sqeuclidean<bf16_t>, nk_cap_v128_k, nk_sqeuclidean_bf16_v128);
    run_kernel_case("nk_euclidean_bf16_v128", test_euclidean<bf16_t>, nk_cap_v128_k, nk_euclidean_bf16_v128);
    run_kernel_case("nk_angular_bf16_v128", test_angular<bf16_t>, nk_cap_v128_k, nk_angular_bf16_v128);
    run_kernel_case("nk_sqeuclidean_u8_v128", test_sqeuclidean<u8_t>, nk_cap_v128_k, nk_sqeuclidean_u8_v128);
    run_kernel_case("nk_euclidean_u8_v128", test_euclidean<u8_t>, nk_cap_v128_k, nk_euclidean_u8_v128);
    run_kernel_case("nk_angular_u8_v128", test_angular<u8_t>, nk_cap_v128_k, nk_angular_u8_v128);
    run_kernel_case("nk_sqeuclidean_i8_v128", test_sqeuclidean<i8_t>, nk_cap_v128_k, nk_sqeuclidean_i8_v128);
    run_kernel_case("nk_euclidean_i8_v128", test_euclidean<i8_t>, nk_cap_v128_k, nk_euclidean_i8_v128);
    run_kernel_case("nk_angular_i8_v128", test_angular<i8_t>, nk_cap_v128_k, nk_angular_i8_v128);
    run_kernel_case("nk_sqeuclidean_u1_v128", test_sqeuclidean<u1x8_t>, nk_cap_v128_k, nk_sqeuclidean_u1_v128);
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_RVVHALF
    auto const rvvhalf = nk_cap_rvvhalf_k;
    run_kernel_case("nk_sqeuclidean_f16_rvvhalf", test_sqeuclidean<f16_t>, rvvhalf, nk_sqeuclidean_f16_rvvhalf);
    run_kernel_case("nk_euclidean_f16_rvvhalf", test_euclidean<f16_t>, rvvhalf, nk_euclidean_f16_rvvhalf);
    run_kernel_case("nk_angular_f16_rvvhalf", test_angular<f16_t>, rvvhalf, nk_angular_f16_rvvhalf);
#endif // NUMKONG_TARGET_RVVHALF

#if NUMKONG_TARGET_RVVBF16
    auto const rvvbf16 = nk_cap_rvvbf16_k;
    run_kernel_case("nk_sqeuclidean_bf16_rvvbf16", test_sqeuclidean<bf16_t>, rvvbf16, nk_sqeuclidean_bf16_rvvbf16);
    run_kernel_case("nk_euclidean_bf16_rvvbf16", test_euclidean<bf16_t>, rvvbf16, nk_euclidean_bf16_rvvbf16);
    run_kernel_case("nk_angular_bf16_rvvbf16", test_angular<bf16_t>, rvvbf16, nk_angular_bf16_rvvbf16);
#endif // NUMKONG_TARGET_RVVBF16

#if NUMKONG_TARGET_LOONGSONASX
    auto const loongsonasx = nk_cap_loongsonasx_k;
    run_kernel_case("nk_angular_f64_loongsonasx", test_angular<f64_t>, loongsonasx, nk_angular_f64_loongsonasx);
    run_kernel_case("nk_sqeuclidean_f64_loongsonasx", test_sqeuclidean<f64_t>, loongsonasx,
                    nk_sqeuclidean_f64_loongsonasx);
    run_kernel_case("nk_euclidean_f64_loongsonasx", test_euclidean<f64_t>, loongsonasx, nk_euclidean_f64_loongsonasx);
    run_kernel_case("nk_angular_f32_loongsonasx", test_angular<f32_t>, loongsonasx, nk_angular_f32_loongsonasx);
    run_kernel_case("nk_sqeuclidean_f32_loongsonasx", test_sqeuclidean<f32_t>, loongsonasx,
                    nk_sqeuclidean_f32_loongsonasx);
    run_kernel_case("nk_euclidean_f32_loongsonasx", test_euclidean<f32_t>, loongsonasx, nk_euclidean_f32_loongsonasx);
    run_kernel_case("nk_angular_bf16_loongsonasx", test_angular<bf16_t>, loongsonasx, nk_angular_bf16_loongsonasx);
    run_kernel_case("nk_sqeuclidean_bf16_loongsonasx", test_sqeuclidean<bf16_t>, loongsonasx,
                    nk_sqeuclidean_bf16_loongsonasx);
    run_kernel_case("nk_euclidean_bf16_loongsonasx", test_euclidean<bf16_t>, loongsonasx,
                    nk_euclidean_bf16_loongsonasx);
    run_kernel_case("nk_angular_i8_loongsonasx", test_angular<i8_t>, loongsonasx, nk_angular_i8_loongsonasx);
    run_kernel_case("nk_sqeuclidean_i8_loongsonasx", test_sqeuclidean<i8_t>, loongsonasx,
                    nk_sqeuclidean_i8_loongsonasx);
    run_kernel_case("nk_euclidean_i8_loongsonasx", test_euclidean<i8_t>, loongsonasx, nk_euclidean_i8_loongsonasx);
    run_kernel_case("nk_angular_u8_loongsonasx", test_angular<u8_t>, loongsonasx, nk_angular_u8_loongsonasx);
    run_kernel_case("nk_sqeuclidean_u8_loongsonasx", test_sqeuclidean<u8_t>, loongsonasx,
                    nk_sqeuclidean_u8_loongsonasx);
    run_kernel_case("nk_euclidean_u8_loongsonasx", test_euclidean<u8_t>, loongsonasx, nk_euclidean_u8_loongsonasx);
    run_kernel_case("nk_sqeuclidean_u1_loongsonasx", test_sqeuclidean<u1x8_t>, loongsonasx,
                    nk_sqeuclidean_u1_loongsonasx);
#endif // NUMKONG_TARGET_LOONGSONASX

#if NUMKONG_TARGET_POWERVSX
    auto const powervsx = nk_cap_powervsx_k;
    run_kernel_case("nk_sqeuclidean_f32_powervsx", test_sqeuclidean<f32_t>, powervsx, nk_sqeuclidean_f32_powervsx);
    run_kernel_case("nk_euclidean_f32_powervsx", test_euclidean<f32_t>, powervsx, nk_euclidean_f32_powervsx);
    run_kernel_case("nk_angular_f32_powervsx", test_angular<f32_t>, powervsx, nk_angular_f32_powervsx);
    run_kernel_case("nk_sqeuclidean_f64_powervsx", test_sqeuclidean<f64_t>, powervsx, nk_sqeuclidean_f64_powervsx);
    run_kernel_case("nk_euclidean_f64_powervsx", test_euclidean<f64_t>, powervsx, nk_euclidean_f64_powervsx);
    run_kernel_case("nk_angular_f64_powervsx", test_angular<f64_t>, powervsx, nk_angular_f64_powervsx);
    run_kernel_case("nk_sqeuclidean_f16_powervsx", test_sqeuclidean<f16_t>, powervsx, nk_sqeuclidean_f16_powervsx);
    run_kernel_case("nk_euclidean_f16_powervsx", test_euclidean<f16_t>, powervsx, nk_euclidean_f16_powervsx);
    run_kernel_case("nk_angular_f16_powervsx", test_angular<f16_t>, powervsx, nk_angular_f16_powervsx);
    run_kernel_case("nk_sqeuclidean_bf16_powervsx", test_sqeuclidean<bf16_t>, powervsx, nk_sqeuclidean_bf16_powervsx);
    run_kernel_case("nk_euclidean_bf16_powervsx", test_euclidean<bf16_t>, powervsx, nk_euclidean_bf16_powervsx);
    run_kernel_case("nk_angular_bf16_powervsx", test_angular<bf16_t>, powervsx, nk_angular_bf16_powervsx);
    run_kernel_case("nk_sqeuclidean_i8_powervsx", test_sqeuclidean<i8_t>, powervsx, nk_sqeuclidean_i8_powervsx);
    run_kernel_case("nk_euclidean_i8_powervsx", test_euclidean<i8_t>, powervsx, nk_euclidean_i8_powervsx);
    run_kernel_case("nk_angular_i8_powervsx", test_angular<i8_t>, powervsx, nk_angular_i8_powervsx);
    run_kernel_case("nk_sqeuclidean_u8_powervsx", test_sqeuclidean<u8_t>, powervsx, nk_sqeuclidean_u8_powervsx);
    run_kernel_case("nk_euclidean_u8_powervsx", test_euclidean<u8_t>, powervsx, nk_euclidean_u8_powervsx);
    run_kernel_case("nk_angular_u8_powervsx", test_angular<u8_t>, powervsx, nk_angular_u8_powervsx);
    run_kernel_case("nk_sqeuclidean_u1_powervsx", test_sqeuclidean<u1x8_t>, powervsx, nk_sqeuclidean_u1_powervsx);
    run_kernel_case("nk_spatial_nvfp4_powervsx", test_spatial_block_scaled<nvfp4_t>, nk_cap_powervsx_k,
                    nk_angular_nvfp4_powervsx, nk_euclidean_nvfp4_powervsx, nk_sqeuclidean_nvfp4_powervsx);
    run_kernel_case("nk_spatial_mxfp4_powervsx", test_spatial_block_scaled<mxfp4_t>, nk_cap_powervsx_k,
                    nk_angular_mxfp4_powervsx, nk_euclidean_mxfp4_powervsx, nk_sqeuclidean_mxfp4_powervsx);
    run_kernel_case("nk_spatial_mxfp6e2m3_powervsx", test_spatial_block_scaled<mxfp6e2m3_t>, nk_cap_powervsx_k,
                    nk_angular_mxfp6e2m3_powervsx, nk_euclidean_mxfp6e2m3_powervsx, nk_sqeuclidean_mxfp6e2m3_powervsx);
    run_kernel_case("nk_spatial_mxfp6e3m2_powervsx", test_spatial_block_scaled<mxfp6e3m2_t>, nk_cap_powervsx_k,
                    nk_angular_mxfp6e3m2_powervsx, nk_euclidean_mxfp6e3m2_powervsx, nk_sqeuclidean_mxfp6e3m2_powervsx);
    run_kernel_case("nk_spatial_mxfp8e4m3_powervsx", test_spatial_block_scaled<mxfp8e4m3_t>, nk_cap_powervsx_k,
                    nk_angular_mxfp8e4m3_powervsx, nk_euclidean_mxfp8e4m3_powervsx, nk_sqeuclidean_mxfp8e4m3_powervsx);
    run_kernel_case("nk_spatial_mxfp8e5m2_powervsx", test_spatial_block_scaled<mxfp8e5m2_t>, nk_cap_powervsx_k,
                    nk_angular_mxfp8e5m2_powervsx, nk_euclidean_mxfp8e5m2_powervsx, nk_sqeuclidean_mxfp8e5m2_powervsx);
#endif // NUMKONG_TARGET_POWERVSX
}

} // namespace ashvardanian::numkong::test
