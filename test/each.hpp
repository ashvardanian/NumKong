/**
 *  @file test/each.hpp
 *  @author Ash Vardanian
 *  @date September 30, 2026
 *  @brief Backend-neutral element-wise scenarios, run on the host and on devices alike.
 *
 *  Every scenario is a template over the scalar type, its kernel, and a backend owning where the
 *  operands live and when results become readable, @c host_backend_t by default.
 */
#pragma once
#ifndef NUMKONG_TEST_EACH_HPP
#define NUMKONG_TEST_EACH_HPP

#include <cmath>   // `std::sqrt`, `std::exp`, `std::fabs`, `std::isnan`
#include <cstring> // `std::memcmp`

#include <iterator> // `std::size`
#include <random>   // `std::uniform_real_distribution`

#include "numkong/each.hpp" // `nk_each_rmsnorm_error_bound`, `nk_each_swiglu_error_bound`

#include "harness.hpp"

namespace ashvardanian::numkong::test {

/** Element-wise saturating sums cᵢ = aᵢ + bᵢ, the oracle of the sum kernels. */
template <typename in_type_>
void add_reference(in_type_ const *a, in_type_ const *b, std::size_t d, in_type_ *c) noexcept {
    for (std::size_t i = 0; i < d; i++) c[i] = saturating_add_reference(a[i], b[i]);
}

/** A random α or β for @p scalar_type_, each part in [-2, 2]. */
template <typename scalar_type_, typename generator_type_>
typename scalar_type_::scale_t random_coef(generator_type_ &gen) {
    using scale_t = typename scalar_type_::scale_t;
    if constexpr (scalar_type_::is_complex()) {
        using component_raw_t = typename scalar_type_::component_t::raw_t;
        std::uniform_real_distribution<component_raw_t> dist(-2, 2);
        scale_t coef;
        coef.real = dist(gen), coef.imag = dist(gen);
        return coef;
    }
    else {
        std::uniform_real_distribution<scale_t> dist(scale_t(-2), scale_t(2));
        return dist(gen);
    }
}

/** Unified test for scale: result[i] = alpha * x[i] + beta, with α and β where the kernel reads. */
template <typename scalar_type_, typename backend_type_ = host_backend_t>
error_stats_t test_scale(typename scalar_type_::scale_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using scale_t = typename scalar_t::scale_t;
    using value_t = tracked<reference_for<scalar_t>>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto input = make_vector<scalar_t>(backend, count), result = make_vector<scalar_t>(backend, count);
    auto coefficients = make_vector<std::byte>(backend, 2 * sizeof(scale_t));
    scale_t *alpha = reinterpret_cast<scale_t *>(coefficients.raw_values_data()), *beta = alpha + 1;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, input);
        *alpha = random_coef<scalar_t>(generator), *beta = random_coef<scalar_t>(generator);

        auto const score = [&](std::size_t length) {
            backend.call(kernel, input.raw_values_data(), length, alpha, beta, result.raw_values_data());
            if (!stats.expect_status(backend.synchronize())) return;
            for (std::size_t i = 0; i < length; i++)
                stats.accumulate(result[i], value_t(input[i]) * value_t(*alpha) + value_t(*beta));
        };
        score(count);
        // A short prefix too, so the partial loads and stores run
        score(nk::min_of<std::size_t>(1 + generator() % 31, count));
    }
    return stats;
}

/** Unified test for blend: result[i] = alpha * a[i] + beta * b[i], with α and β where the kernel
 *  reads. */
template <typename scalar_type_, typename backend_type_ = host_backend_t>
error_stats_t test_blend(typename scalar_type_::blend_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using scale_t = typename scalar_t::scale_t;
    using value_t = tracked<reference_for<scalar_t>>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto a = make_vector<scalar_t>(backend, count), b = make_vector<scalar_t>(backend, count);
    auto result = make_vector<scalar_t>(backend, count);
    auto coefficients = make_vector<std::byte>(backend, 2 * sizeof(scale_t));
    scale_t *alpha = reinterpret_cast<scale_t *>(coefficients.raw_values_data()), *beta = alpha + 1;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);
        *alpha = random_coef<scalar_t>(generator), *beta = random_coef<scalar_t>(generator);

        auto const score = [&](std::size_t length) {
            backend.call(kernel, a.raw_values_data(), b.raw_values_data(), length, alpha, beta,
                         result.raw_values_data());
            if (!stats.expect_status(backend.synchronize())) return;
            for (std::size_t i = 0; i < length; i++)
                stats.accumulate(result[i], value_t(a[i]) * value_t(*alpha) + value_t(b[i]) * value_t(*beta));
        };
        score(count);
        // A short prefix too, so the partial loads and stores run
        score(nk::min_of<std::size_t>(1 + generator() % 31, count));
    }
    return stats;
}

/** Unified test for FMA: result[i] = alpha * a[i] * b[i] + beta * c[i], with α and β where the
 *  kernel reads. */
template <typename scalar_type_, typename backend_type_ = host_backend_t>
error_stats_t test_fma(typename scalar_type_::fma_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using scale_t = typename scalar_t::scale_t;
    using value_t = tracked<reference_for<scalar_t>>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto a = make_vector<scalar_t>(backend, count), b = make_vector<scalar_t>(backend, count);
    auto c = make_vector<scalar_t>(backend, count), result = make_vector<scalar_t>(backend, count);
    auto coefficients = make_vector<std::byte>(backend, 2 * sizeof(scale_t));
    scale_t *alpha = reinterpret_cast<scale_t *>(coefficients.raw_values_data()), *beta = alpha + 1;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);
        fill_random(generator, c);
        *alpha = random_coef<scalar_t>(generator), *beta = random_coef<scalar_t>(generator);

        auto const score = [&](std::size_t length) {
            backend.call(kernel, a.raw_values_data(), b.raw_values_data(), c.raw_values_data(), length, alpha, beta,
                         result.raw_values_data());
            if (!stats.expect_status(backend.synchronize())) return;
            for (std::size_t i = 0; i < length; i++)
                stats.accumulate(result[i],
                                 value_t(a[i]) * value_t(b[i]) * value_t(*alpha) + value_t(c[i]) * value_t(*beta));
        };
        score(count);
        // A short prefix too, so the partial loads and stores run
        score(nk::min_of<std::size_t>(1 + generator() % 31, count));
    }
    return stats;
}

/** Element-wise sums against the C++ reference, exact for integers, as a residual add. */
template <typename scalar_type_, typename backend_type_ = host_backend_t>
error_stats_t test_sum(typename scalar_type_::sum_kernel_t kernel) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk::is_integral_dtype<scalar_t>() ? comparison_family_t::exact_k
                                                          : comparison_family_t::approximate_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto a = make_vector<scalar_t>(backend, count), b = make_vector<scalar_t>(backend, count);
    auto result = make_vector<scalar_t>(backend, count);
    auto reference = make_vector<scalar_t>(count);

    auto const score = [&](std::size_t length) {
        backend.call(kernel, a.raw_values_data(), b.raw_values_data(), length, result.raw_values_data());
        if (!stats.expect_status(backend.synchronize())) return;
        add_reference<scalar_t>(a.values_data(), b.values_data(), length, reference.values_data());
        for (std::size_t i = 0; i < length; i++) stats.accumulate(result[i], reference[i]);
    };
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);
        score(count);
        // A short prefix too, so the partial loads and stores run
        score(nk::min_of<std::size_t>(1 + generator() % 31, count));
    }
    // Subnormal operands, sums that fall below the normals and sums that climb into them, held to
    // the same bound as every other sum
    if constexpr (requires { scalar_t::subnormal_min(); }) {
        nk_f64_t const smallest = to_double(scalar_t::subnormal_min()), normal = to_double(scalar_t::positive_min());
        for (std::size_t i = 0; i < count; i++) {
            nk_f64_t const step = smallest * nk_f64_t(1 + i % 7);
            a[i] = narrow<scalar_t>(i % 3 ? step : normal - step);
            b[i] = narrow<scalar_t>(i % 2 ? step : -smallest * nk_f64_t(i % 5));
        }
        score(count);
    }
    return stats;
}

/** Grouped RMSNorm of @p input_type_ rows into @p scalar_type_ ones, padded, against an F64
 *  reference within the bound of the input's tier: ragged vectors with a learned γ as a pre-norm
 *  and without one as a QK-norm over heads, then whole 16-byte chunks as a QK-norm, as a pre-norm,
 *  and past what registers keep, and rows whose squares leave the tier below the reduction's. A
 *  downcast also meets rows whose exact results pin its rounding, saturation and non-finites. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename input_type_ = scalar_type_,
          typename rmsnorm_kernel_type_>
error_stats_t test_rmsnorm(rmsnorm_kernel_type_ rmsnorm_fn) {
    using scalar_t = scalar_type_;
    using input_t = input_type_;
    struct layout {
        std::size_t groups, columns;
    };

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<float> gain_distribution(0.5f, 1.5f);
    nk_f32_t const epsilon = 1e-6f;
    std::size_t const rows = 33;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (layout const vectors :
             {layout {1, 99}, layout {3, 16385}, layout {8, 128}, layout {1, 2048}, layout {1, 36864}}) {
            std::size_t const groups = vectors.groups, columns = vectors.columns;
            std::size_t const row_values = groups * columns + 16;
            nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
            auto x = make_vector<input_t>(backend, rows * row_values);
            auto y = make_vector<scalar_t>(backend, rows * row_values);
            auto gamma = make_vector<f32_t>(backend, columns);
            fill_random(generator, x);
            for (std::size_t col = 0; col < columns; col++) gamma[col] = gain_distribution(generator);
            nk_f32_t const *gains = groups == 1 ? gamma.raw_values_data() : nullptr;

            backend.call(rmsnorm_fn, x.raw_values_data(), gains, y.raw_values_data(), rows, groups, columns,
                         row_values * sizeof(input_t), row_values * sizeof(scalar_t), epsilon);
            if (!stats.expect_status(backend.synchronize())) return stats;

            for (std::size_t row = 0; row < rows; row++)
                for (std::size_t group = 0; group < groups; group++) {
                    std::size_t const first = row * row_values + group * columns;
                    double sum_squares = 0;
                    for (std::size_t col = 0; col < columns; col++) {
                        double const value = to_double(x[first + col]);
                        sum_squares += value * value;
                    }
                    double const inverse_rms = 1 / std::sqrt(sum_squares / columns + epsilon);
                    for (std::size_t col = 0; col < columns; col++) {
                        double const expected = to_double(x[first + col]) * inverse_rms * (gains ? gains[col] : 1.0f);
                        stats.accumulate_bounded(y[first + col], expected, bound * std::fabs(expected));
                    }
                }
        }

    // Values of ±8 give an inverse RMS within the tier bound of 1/8, so outputs are casts of ±γ or,
    // at a tie, of its neighbour: saturation, overflow, a zero row, and rows a NaN or ∞ poisons
    if constexpr (!std::is_same_v<input_t, scalar_t>) {
        constexpr float edge_gains[] = {0.5f,        1.5f,        2.5f,           -2.5f,    3.5f,   126.5f,
                                        127.5f,      -128.5f,     254.5f,         255.5f,   300.0f, -300.0f,
                                        1.00390625f, 1.01171875f, 1.00048828125f, 1.0625f,  1.125f, 7.25f,
                                        26.0f,       57344.0f,    61440.0f,       65520.0f, 3.0e5f, -0.0f};
        constexpr bool non_finite = input_t::has_infinity() && scalar_t::has_nan();
        std::size_t const columns = 32, edge_rows = 4;
        nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
        auto x = make_vector<input_t>(backend, edge_rows * columns);
        auto y = make_vector<scalar_t>(backend, edge_rows * columns);
        auto gamma = make_vector<f32_t>(backend, columns);
        for (std::size_t col = 0; col < columns; col++) {
            gamma[col] = edge_gains[col % std::size(edge_gains)];
            x[col] = narrow<input_t>(input_t::is_signed() && col % 2 ? -8 : 8);
            x[2 * columns + col] = narrow<input_t>(8), x[3 * columns + col] = narrow<input_t>(8);
        }
        if constexpr (non_finite) x[2 * columns] = input_t::quiet_nan(), x[3 * columns] = input_t::positive_infinity();
        backend.call(rmsnorm_fn, x.raw_values_data(), gamma.raw_values_data(), y.raw_values_data(), edge_rows, 1,
                     columns, columns * sizeof(input_t), columns * sizeof(scalar_t), epsilon);
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t col = 0; col < columns; col++) {
            nk_f32_t const gain = edge_gains[col % std::size(edge_gains)];
            nk_f64_t const signed_gain = input_t::is_signed() && col % 2 ? -gain : gain;
            nk_f32_t const products[3] = {(nk_f32_t)(signed_gain * (1 - bound)), (nk_f32_t)(signed_gain * (1 + bound)),
                                          0.0f * gain};
            scalar_t expected[3], normalized = y[col], zero = y[columns + col];
            stats.expect_status(nk_cast_serial(products, nk_f32_k, expected, scalar_t::dtype(), 3, nullptr));
            stats.expect_true(std::memcmp(&expected[0], &normalized, sizeof(scalar_t)) == 0 ||
                                  std::memcmp(&expected[1], &normalized, sizeof(scalar_t)) == 0,
                              "±γ rounds like the serial cast of either bound around it");
            stats.expect_true(std::memcmp(&expected[2], &zero, sizeof(scalar_t)) == 0,
                              "a zero row stays a signed zero");
            if constexpr (non_finite)
                stats.expect_true(std::isnan(to_double(y[2 * columns + col])), "a NaN poisons its vector");
        }
        if constexpr (non_finite)
            stats.expect_true(std::isnan(to_double(y[3 * columns])), "an infinity normalizes to NaN");
    }

    // Rows whose squares leave the tier below the reduction's: F32 RMSNorm and F64 RMSCast
    // normalize them like rows near one; F32-tier kernels overflow 2⁷⁰ squares into signed zeros
    constexpr nk_dtype_t reduction_dtype = nk_each_rmsnorm_reduction_dtype(input_t::dtype(), scalar_t::dtype());
    constexpr bool wide_tier = reduction_dtype == nk_f64_k;
    constexpr bool narrow_tier = reduction_dtype == nk_f32_k &&
                                 (std::is_same_v<input_t, bf16_t> || std::is_same_v<input_t, f32_t>);
    if constexpr (wide_tier || narrow_tier) {
        std::vector<double> const magnitudes = std::is_same_v<input_t, f64_t> ? std::vector {1e-160, 1e-170, 1e200}
                                               : wide_tier                    ? std::vector {1e-25, 1e-40, 1e30}
                                                                              : std::vector {0x1p70};
        std::size_t const columns = 77, rows = magnitudes.size();
        nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
        auto x = make_vector<input_t>(backend, rows * columns);
        auto y = make_vector<scalar_t>(backend, rows * columns);
        std::uniform_real_distribution<double> unit_distribution(0.5, 1.5);
        for (std::size_t row = 0; row < rows; row++)
            for (std::size_t col = 0; col < columns; col++)
                x[row * columns + col] = narrow<input_t>((col % 3 ? 1 : -1) * unit_distribution(generator) *
                                                         magnitudes[row]);
        backend.call(rmsnorm_fn, x.raw_values_data(), nullptr, y.raw_values_data(), rows, 1, columns,
                     columns * sizeof(input_t), columns * sizeof(scalar_t), 0.0f);
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t row = 0; row < rows; row++) {
            double sum_squares = 0;
            for (std::size_t col = 0; col < columns; col++)
                sum_squares += std::pow(to_double(x[row * columns + col]) / magnitudes[row], 2);
            double const inverse_rms = 1 / std::sqrt(sum_squares / columns);
            for (std::size_t col = 0; col < columns; col++) {
                double const output = to_double(y[row * columns + col]);
                if constexpr (narrow_tier)
                    stats.expect_true(output == 0 && std::signbit(output) == (col % 3 == 0),
                                      "F32 squares overflow to zero");
                else {
                    double const expected = to_double(x[row * columns + col]) / magnitudes[row] * inverse_rms;
                    stats.accumulate_bounded(y[row * columns + col], expected, bound * std::fabs(expected));
                }
            }
        }
    }
    return stats;
}

/** SwiGLU over a fused @b [rows,2×columns] buffer of gate and up rows against an F64 reference,
 *  then plain SiLU with a NULL @c up. Both carry a non-unit gate and output scale. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename swiglu_kernel_type_>
error_stats_t test_swiglu(swiglu_kernel_type_ swiglu_fn) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_swiglu_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    nk_f32_t const gate_scale = 0.25f, output_scale = 2.0f;
    std::size_t const rows = 37;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (bool const gated : {true, false}) {
            std::size_t const columns = gated ? 129 : 130;
            std::size_t const fused_values = 2 * columns + 3, output_values = columns + 5;
            auto fused = make_vector<scalar_t>(backend, rows * fused_values);
            auto y = make_vector<scalar_t>(backend, rows * output_values);
            fill_random(generator, fused);
            auto const *gate = fused.raw_values_data();
            auto const *up = gated ? gate + columns : nullptr;

            backend.call(swiglu_fn, gate, up, y.raw_values_data(), rows, columns, fused_values * sizeof(scalar_t),
                         fused_values * sizeof(scalar_t), output_values * sizeof(scalar_t), gate_scale, output_scale);
            if (!stats.expect_status(backend.synchronize())) return stats;

            for (std::size_t row = 0; row < rows; row++)
                for (std::size_t col = 0; col < columns; col++) {
                    double const gate_value = to_double(fused[row * fused_values + col]) * gate_scale;
                    double expected = gate_value / (1 + std::exp(-gate_value));
                    if (gated) expected *= to_double(fused[row * fused_values + columns + col]);
                    expected *= output_scale;
                    stats.accumulate_bounded(y[row * output_values + col], expected,
                                             stats.error_bound.relative * std::fabs(expected));
                }
        }

    // SiLU's IEEE edges, through every tier's exp2, on full vectors and tails of every width: NaN
    // stays NaN, E4M3's included, −∞ gives −0 and +∞ itself, where the type holds them
    if constexpr (scalar_t::has_nan()) {
        constexpr std::size_t widest = 67;
        double const infinity = std::numeric_limits<double>::infinity();
        std::vector<double> edges {std::numeric_limits<double>::quiet_NaN()};
        if constexpr (scalar_t::has_infinity()) edges.push_back(-infinity), edges.push_back(infinity);
        auto inputs = make_vector<scalar_t>(backend, widest), silu = make_vector<scalar_t>(backend, widest);
        for (std::size_t width = 1; width <= widest; width++) {
            for (std::size_t index = 0; index < width; index++)
                inputs[index] = narrow<scalar_t>(edges[(index + width) % edges.size()]);
            backend.call(swiglu_fn, inputs.raw_values_data(), nullptr, silu.raw_values_data(), std::size_t(1), width,
                         width * sizeof(scalar_t), width * sizeof(scalar_t), width * sizeof(scalar_t), 1.0f, 1.0f);
            if (!stats.expect_status(backend.synchronize())) return stats;
            bool held = true;
            for (std::size_t index = 0; index < width; index++) {
                double const edge = edges[(index + width) % edges.size()], result = to_double(silu[index]);
                held = held && (std::isnan(edge) ? std::isnan(result)
                                : edge < 0       ? result == 0 && std::signbit(result)
                                                 : result == infinity);
            }
            stats.expect_true(held, "SiLU misses an IEEE edge");
        }
    }
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_EACH_HPP
