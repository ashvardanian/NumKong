/**
 *  @file test/spatial.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief Spatial distance tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"
#include "numkong/spatial.hpp"

namespace ashvardanian::numkong::test {

/** √Σ(aᵢ − bᵢ)² accumulated in @p result_type_, the oracle of the Euclidean kernels. */
template <typename in_type_, typename result_type_>
void euclidean_reference(in_type_ const *a, in_type_ const *b, std::size_t d, result_type_ *r) noexcept {
    result_type_ sum {};
    for (std::size_t i = 0; i < d / nk::dimensions_per_value<in_type_>(); i++) sum = fdsa_reference(a[i], b[i], sum);
    *r = square_root_reference(sum);
}

/** Σ(aᵢ − bᵢ)² accumulated in @p result_type_, the oracle of the squared Euclidean kernels. */
template <typename in_type_, typename result_type_>
void sqeuclidean_reference(in_type_ const *a, in_type_ const *b, std::size_t d, result_type_ *r) noexcept {
    result_type_ sum {};
    for (std::size_t i = 0; i < d / nk::dimensions_per_value<in_type_>(); i++) sum = fdsa_reference(a[i], b[i], sum);
    *r = sum;
}

/** 1 − ⟨a,b⟩ / (‖a‖ × ‖b‖) accumulated in @p result_type_, the oracle of the angular kernels. */
template <typename in_type_, typename result_type_>
void angular_reference(in_type_ const *a, in_type_ const *b, std::size_t d, result_type_ *r) noexcept {
    result_type_ ab {}, aa {}, bb {};
    for (std::size_t i = 0; i < d / nk::dimensions_per_value<in_type_>(); i++) {
        ab = fma_reference(a[i], b[i], ab);
        aa = fma_reference(a[i], a[i], aa);
        bb = fma_reference(b[i], b[i], bb);
    }
    result_type_ const zero(0), one(1);
    result_type_ distance = one - ab / (square_root_reference(aa) * square_root_reference(bb));
    // Two zero norms give 0, one zero norm or a zero dot 1, and NaN stays, as in `spatial.h`
    if (aa == zero && bb == zero) distance = zero;
    else if (ab == zero || aa == zero || bb == zero) distance = one;
    *r = distance < zero ? zero : distance;
}

/** Unified squared Euclidean distance test for float types. Works with f32_t, f64_t, f16_t, bf16_t
 *  wrapper types. */
template <typename scalar_type_>
error_stats_t test_sqeuclidean(typename scalar_type_::sqeuclidean_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::sqeuclidean_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_sqeuclidean_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    if constexpr (std::is_same_v<scalar_t, f64_t> || std::is_same_v<scalar_t, bf16_t>) {
        raw_t *const a_values = a.raw_values_data(), *const b_values = b.raw_values_data();
        std::fill_n(a_values, n, narrow<scalar_t>(std::is_same_v<scalar_t, f64_t> ? 1e154 : 1e19).raw_);
        std::fill_n(b_values, n, narrow<scalar_t>(0.0).raw_);
        result_t result;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0, "overflowing squares give +inf");
        if (n >= 2) {
            // The second pair's difference cancels in a² + b² − 2ab beside the equal first pair
            std::fill_n(a_values, n, narrow<scalar_t>(0.0).raw_);
            a_values[0] = b_values[0] = narrow<scalar_t>(1.0).raw_;
            a_values[1] = narrow<scalar_t>(0x1.02p-12).raw_, b_values[1] = narrow<scalar_t>(0x1.bcp-12).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, tracked<f64_t> {f64_t(0x1.74p-13 * 0x1.74p-13), 0x1.74p-13 * 0x1.74p-13});
        }
    }

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        reference_t reference;
        sqeuclidean_reference<scalar_t, reference_t>(a.values_data(), b.values_data(), n, &reference);

        stats.accumulate(result, reference);
    }
    return stats;
}

/** Unified angular, or cosine, distance test for float types. Works with f32_t, f64_t, f16_t,
 *  bf16_t wrapper types. */
template <typename scalar_type_>
error_stats_t test_angular(typename scalar_type_::angular_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::angular_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_angular_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    if constexpr (std::is_same_v<scalar_t, f32_t> || std::is_same_v<scalar_t, f64_t>) {
        fill_random(generator, a);
        fill_random(generator, b);
        a.raw_values_data()[0] = std::numeric_limits<raw_t>::quiet_NaN();
        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));
        stats.expect_true(std::isnan(result.raw_), "a NaN input gives NaN");
    }
    if constexpr (std::is_same_v<scalar_t, bf16_t>)
        if (n >= 4) {
            raw_t *const a_values = a.raw_values_data(), *const b_values = b.raw_values_data();
            raw_t const zero = narrow<scalar_t>(0.0).raw_;
            result_t result;
            std::fill_n(a_values, n, zero), std::fill_n(b_values, n, zero);
            a_values[0] = narrow<scalar_t>(0x1p64).raw_, b_values[0] = narrow<scalar_t>(0x1p65).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, tracked<f64_t> {f64_t(0.0), 2.0});
            for (std::size_t i = 0; i != 4; ++i)
                a_values[i] = narrow<scalar_t>(0x1p-75).raw_, b_values[i] = narrow<scalar_t>(-0x1p-75).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, tracked<f64_t> {f64_t(2.0), 2.0});
            // Both norms subnormal, where the product of their reciprocal roots overflows
            for (std::size_t i = 0; i != 4; ++i)
                a_values[i] = i == 0 ? narrow<scalar_t>(-0x1p-70).raw_ : zero,
                b_values[i] = narrow<scalar_t>(0x1p-70).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.accumulate(result, tracked<f64_t> {f64_t(1.5), 1.5});
        }

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        reference_t reference;
        angular_reference<scalar_t, reference_t>(a.values_data(), b.values_data(), n, &reference);

        stats.accumulate(result, reference);
    }
    return stats;
}

/** Unified Euclidean distance test for float types. Works with f32_t, f64_t, f16_t, bf16_t, e2m3_t,
 *  e3m2_t wrapper types. */
template <typename scalar_type_>
error_stats_t test_euclidean(typename scalar_type_::euclidean_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::euclidean_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_euclidean_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    if constexpr (std::is_same_v<scalar_t, f32_t> || std::is_same_v<scalar_t, f64_t>) {
        fill_random(generator, a);
        fill_random(generator, b);
        a.raw_values_data()[0] = std::numeric_limits<raw_t>::quiet_NaN();
        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));
        stats.expect_true(std::isnan(result.raw_), "a NaN input gives NaN");
    }
    if constexpr (std::is_same_v<scalar_t, f64_t> || std::is_same_v<scalar_t, bf16_t>) {
        bool constexpr is_f64 = std::is_same_v<scalar_t, f64_t>;
        raw_t *const a_values = a.raw_values_data(), *const b_values = b.raw_values_data();
        raw_t const zero = narrow<scalar_t>(0.0).raw_;
        raw_t const infinity = narrow<scalar_t>(std::numeric_limits<double>::infinity()).raw_;
        result_t result;
        auto expect_distance = [&stats, &result](double expected) -> void {
            stats.accumulate(result, tracked<f64_t> {f64_t(expected), expected});
        };
        for (double const value : {is_f64 ? 1e-200 : 0x1p-80, is_f64 ? 1e200 : 1e20}) {
            std::fill_n(a_values, n, narrow<scalar_t>(value).raw_);
            std::fill_n(b_values, n, zero);
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            expect_distance(to_double(a[0]) * std::sqrt(static_cast<double>(n)));
        }
        if constexpr (is_f64) {
            double const expected = a_values[0] * std::sqrt(static_cast<double>(n));
            stats.expect_status(kernel(a_values, b_values, n, a_values, nullptr));
            result.raw_ = a_values[0];
            expect_distance(expected);
        }
        std::fill_n(a_values, n, scalar_t::finite_max().raw_);
        std::fill_n(b_values, n, scalar_t::finite_max().raw_);
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        stats.expect_true(result.raw_ == 0, "equal maxima give 0");
        std::fill_n(a_values, n, zero);
        std::fill_n(b_values, n, zero);
        a_values[0] = narrow<scalar_t>(is_f64 ? 0x1p-1074 : 0x1p-133).raw_;
        stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
        expect_distance(is_f64 ? 0x1p-1074 : 0x1p-133);
        if (n >= 2) {
            // The second pair's difference cancels in a² + b² − 2ab beside the equal first pair
            a_values[0] = b_values[0] = narrow<scalar_t>(1.0).raw_;
            a_values[1] = narrow<scalar_t>(0x1.02p-12).raw_, b_values[1] = narrow<scalar_t>(0x1.bcp-12).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            expect_distance(0x1.74p-13);
        }
        std::fill_n(a_values, n, zero);
        std::fill_n(b_values, n, zero);
        if constexpr (is_f64) {
            a_values[0] = 0x1.fffffffffffffp1023;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            expect_distance(0x1.fffffffffffffp1023);
            if (n >= 2) {
                // The first difference rounds up to the largest F64, the exact distance down to it
                b_values[0] = 0x1.8p969, a_values[1] = 0x1.cp997;
                stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
                expect_distance(0x1.fffffffffffffp1023);
                // The exact distance lies 2^-159 under the rounding midpoint above the largest F64
                b_values[0] = -0x1p968, a_values[1] = 0x1.3988e1409212ep997, b_values[1] = -0x1.1c7e6b68a8198p943;
                stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
                expect_distance(0x1.fffffffffffffp1023);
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
                expect_distance(0x1.fffffffffffffp1023);
            }
        }
        else if (n >= 3) {
            // The true distance rounds to the largest F32, 2^-30 under the overflow boundary
            a_values[0] = narrow<scalar_t>(0x1.fep127).raw_, b_values[0] = narrow<scalar_t>(-0x1.fep119).raw_;
            a_values[1] = narrow<scalar_t>(0x1.68p120).raw_, a_values[2] = narrow<scalar_t>(0x1.16p117).raw_;
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            expect_distance(0x1.fffffep127);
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
                expect_distance(0x1.fffffep127);
            }
        }
        if (n >= 4) {
            std::fill_n(a_values, n, zero);
            std::fill_n(b_values, n, zero);
            std::fill_n(a_values, 4, narrow<scalar_t>(is_f64 ? 0x1p1023 : 0x1p127).raw_);
            stats.expect_status(kernel(a_values, b_values, n, &result.raw_, nullptr));
            stats.expect_true(std::isinf(result.raw_) && result.raw_ > 0,
                              "finite differences past the range give +inf");
        }
        std::fill_n(a_values, n, narrow<scalar_t>(is_f64 ? 1e308 : 3e38).raw_);
        std::fill_n(b_values, n, narrow<scalar_t>(is_f64 ? -1e308 : -3e38).raw_);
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

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        reference_t reference;
        euclidean_reference<scalar_t, reference_t>(a.values_data(), b.values_data(), n, &reference);

        stats.accumulate(result, reference);
    }
    return stats;
}

/** Block-scaled angular, Euclidean and squared Euclidean distances of planar rows against an F64
 *  oracle, each within its bound, also for a row with blocks under the smallest scale, the largest
 *  whose squares stay finite and a zero scale code; equal largest values beside a smallest one kept
 *  only by subtracting first, and NaN for a NaN scale. */
template <typename scalar_type_, typename angular_kernel_type_, typename euclidean_kernel_type_,
          typename sqeuclidean_kernel_type_>
error_stats_t test_spatial_block_scaled(angular_kernel_type_ angular_kernel, euclidean_kernel_type_ euclidean_kernel,
                                        sqeuclidean_kernel_type_ sqeuclidean_kernel) {
    using cref_t = typename scalar_type_::cref_t;
    using scale_t = typename scalar_type_::scale_t;
    constexpr std::size_t block = scalar_type_::dimensions_per_value();
    std::size_t n = nk::divide_round_up(test_run.settings.dense_dimensions, block) * block;
    if (n % 128 == 0) n += block;
    error_stats_t angular_stats(nk_angular_error_bound(scalar_type_::dtype(), n));
    error_stats_t euclidean_stats(nk_euclidean_error_bound(scalar_type_::dtype(), n));
    error_stats_t sqeuclidean_stats(nk_sqeuclidean_error_bound(scalar_type_::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_type_>(n), b = make_vector<scalar_type_>(n);
    cref_t const a_row = a.view().cref(), b_row = b.view().cref();

    auto const accumulate_pair = [&] {
        tracked<f64_t> ab, aa, bb, squares;
        for (std::size_t i = 0; i != n; ++i) {
            double const x = block_scaled_value_at<scalar_type_>(a_row, i),
                         y = block_scaled_value_at<scalar_type_>(b_row, i);
            tracked<f64_t> const a_value {f64_t(x), std::fabs(x)}, b_value {f64_t(y), std::fabs(y)};
            ab = ab + a_value * b_value, aa = aa + a_value * a_value, bb = bb + b_value * b_value;
            squares = squares + (a_value - b_value) * (a_value - b_value);
        }
        tracked<f64_t> const one {f64_t(1), 1}, zero {f64_t(0), 0};
        tracked<f64_t> angular = one - ab / (aa.sqrt() * bb.sqrt());
        if (angular < zero) angular = zero;
        f32_t angular_result, euclidean_result, sqeuclidean_result;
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
    narrow_codes_t const scales = find_narrow_codes(8, [](nk_u8_t code) { return to_double(scale_t::from_raw(code)); });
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
    nk_u8_t *const a_scales = reinterpret_cast<nk_u8_t *>(a.values_data()) + block_scaled_code_bytes<scalar_type_>(n);
    a_scales[0] = scales.smallest, a_scales[1] = wide, a_scales[2] = 0;
    accumulate_pair();

    auto first = make_vector<scalar_type_>(2 * block), second = make_vector<scalar_type_>(2 * block);
    nk_u8_t *const first_bytes = reinterpret_cast<nk_u8_t *>(first.values_data());
    nk_u8_t *const second_bytes = reinterpret_cast<nk_u8_t *>(second.values_data());
    std::size_t const pair_bytes = block_scaled_code_bytes<scalar_type_>(2 * block);
    set_block_scaled_code<scalar_type_>(first_bytes, 0, codes.largest);
    set_block_scaled_code<scalar_type_>(second_bytes, 0, codes.largest);
    set_block_scaled_code<scalar_type_>(first_bytes, block, codes.smallest);
    first_bytes[pair_bytes] = second_bytes[pair_bytes] = wide;
    first_bytes[pair_bytes + 1] = second_bytes[pair_bytes + 1] = narrow;
    cref_t const first_row = first.view().cref(), second_row = second.view().cref();
    f32_t pair_result;
    sqeuclidean_stats.expect_status(sqeuclidean_kernel(&first_row, &second_row, 2 * block, &pair_result.raw_, nullptr));
    sqeuclidean_stats.accumulate_bounded(pair_result, smallest * narrow_scale * smallest * narrow_scale, 0.0);
    euclidean_stats.expect_status(euclidean_kernel(&first_row, &second_row, 2 * block, &pair_result.raw_, nullptr));
    euclidean_stats.accumulate_bounded(pair_result, smallest * narrow_scale, 0.0);

    a_scales[0] = scales.nan;
    f32_t nan_result;
    angular_stats.expect_status(angular_kernel(&a_row, &b_row, n, &nan_result.raw_, nullptr));
    angular_stats.expect_true(std::isnan(nan_result.raw_), "a NaN scale gives a number for the angular");
    euclidean_stats.expect_status(euclidean_kernel(&a_row, &b_row, n, &nan_result.raw_, nullptr));
    euclidean_stats.expect_true(std::isnan(nan_result.raw_), "a NaN scale gives a number for the Euclidean");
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
    run_kernel_case("nk_angular_i8_haswell", test_angular<i8_t>, haswell, nk_angular_i8_haswell);
    run_kernel_case("nk_sqeuclidean_i8_haswell", test_sqeuclidean<i8_t>, haswell, nk_sqeuclidean_i8_haswell);
    run_kernel_case("nk_euclidean_i8_haswell", test_euclidean<i8_t>, haswell, nk_euclidean_i8_haswell);
    run_kernel_case("nk_angular_u8_haswell", test_angular<u8_t>, haswell, nk_angular_u8_haswell);
    run_kernel_case("nk_sqeuclidean_u8_haswell", test_sqeuclidean<u8_t>, haswell, nk_sqeuclidean_u8_haswell);
    run_kernel_case("nk_euclidean_u8_haswell", test_euclidean<u8_t>, haswell, nk_euclidean_u8_haswell);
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
