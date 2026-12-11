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

/** Whether the sweep holds forward RMSNorm and RMScast to its oracle: off until their sums of
 *  squares stop overflowing the F32 reduction, which a follow-up commit brings with the cases. */
constexpr bool each_sweep_holds_forward_norms_k = false;

/** SiLU, z · σ(z), in F64 at its IEEE limits: +∞ itself, −∞ a negative zero, NaN NaN. */
inline double silu_reference(double z) noexcept {
    if (std::isinf(z)) return z > 0 ? z : -0.0;
    return z / (1 + std::exp(-z));
}

/** SiLU's slope, σ(z) · (1 + z · σ(−z)), in F64 at its limits: 1 at +∞, a negative zero at −∞. */
inline double silu_slope_reference(double z) noexcept {
    if (std::isinf(z)) return z > 0 ? 1.0 : -0.0;
    return (1 / (1 + std::exp(-z))) * (1 + z * (1 / (1 + std::exp(z))));
}

/** The magnitude SiLU's slope rounds by, σ(z) · (1 + |z| · σ(−z)), zero past either infinity. */
inline double silu_slope_magnitude(double z) noexcept {
    if (std::isinf(z)) return z > 0 ? 1.0 : 0.0;
    return (1 / (1 + std::exp(-z))) * (1 + std::fabs(z) * (1 / (1 + std::exp(z))));
}

/** One cross-entropy row's F64 loss and natural log-sum-exp. */
struct crossentropy_reference_t {
    double loss, log_sum_exp;
};

/** The F64 cross-entropy of the row of @p classes logits at @p first, its gradient under @p scale
 *  written into @p gradient. A NaN logit makes all three NaN; a +∞ one gives a +∞ log-sum-exp and
 *  loss, NaN when the target is +∞ too, and NaN gradients; a row of −∞ gives a −∞ log-sum-exp, a
 *  +∞ loss and the negated @p scale at the target alone. A @p target past the classes is ignored:
 *  its row keeps its log-sum-exp but has no loss and no gradient. */
template <typename logits_vector_type_>
crossentropy_reference_t crossentropy_reference(logits_vector_type_ const &logits, std::size_t first,
                                                std::size_t classes, std::size_t target, double scale,
                                                std::vector<double> &gradient) {
    bool const ignored = target >= classes;
    double const nan = std::numeric_limits<double>::quiet_NaN(), infinity = std::numeric_limits<double>::infinity();
    double maximum = -infinity;
    bool poisoned = false;
    for (std::size_t col = 0; col < classes; col++) {
        double const logit = to_double(logits[first + col]);
        poisoned = poisoned || std::isnan(logit);
        maximum = nk::max_of(maximum, logit);
    }
    gradient.assign(classes, 0.0);
    if (poisoned || maximum == infinity) {
        if (!ignored) gradient.assign(classes, nan);
        double const target_logit = ignored ? 0 : to_double(logits[first + target]);
        return {ignored ? 0 : poisoned || target_logit == infinity ? nan : infinity, poisoned ? nan : infinity};
    }
    if (maximum == -infinity) {
        if (!ignored) gradient[target] = -scale;
        return {ignored ? 0 : infinity, -infinity};
    }
    double sum = 0;
    for (std::size_t col = 0; col < classes; col++) sum += std::exp(to_double(logits[first + col]) - maximum);
    for (std::size_t col = 0; col < classes && !ignored; col++)
        gradient[col] = (std::exp(to_double(logits[first + col]) - maximum) / sum - (col == target)) * scale;
    double const loss = ignored ? 0 : (maximum - to_double(logits[first + target])) + std::log(sum);
    return {loss, maximum + std::log(sum)};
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
 *  downcast also meets rows whose exact results pin its rounding, saturation and non-finites. A
 *  block-scaled output takes the layouts of whole blocks, each value within two top-binade steps of
 *  its block's scale, as decoded through the serial cast. */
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
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_t::dtype());
    constexpr bool block_scaled = format.block_size != 0;
    constexpr std::size_t block_size = block_scaled ? format.block_size : 1;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (layout const vectors :
             {layout {1, 99}, layout {3, 16385}, layout {8, 128}, layout {1, 2048}, layout {1, 36864}}) {
            std::size_t const groups = vectors.groups, columns = vectors.columns;
            if (columns % block_size != 0) continue;
            std::size_t const row_values = groups * columns + (block_scaled ? format.block_size : 16);
            nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
            auto x = make_vector<input_t>(backend, rows * row_values);
            auto y = make_vector<scalar_t>(backend, rows * row_values);
            auto decoded = make_vector<f32_t>(block_scaled ? rows * row_values : 1);
            auto gamma = make_vector<f32_t>(backend, columns);
            fill_random(generator, x);
            for (std::size_t col = 0; col < columns; col++) gamma[col] = gain_distribution(generator);
            nk_f32_t const *gains = groups == 1 ? gamma.raw_values_data() : nullptr;

            if constexpr (block_scaled) {
                typename scalar_t::ref_t const y_ref = y.ref();
                backend.call(rmsnorm_fn, x.raw_values_data(), gains, &y_ref, rows, groups, columns,
                             row_values * sizeof(input_t),
                             row_values * nk_dtype_bits(format.element_dtype) / NUMKONG_BITS_PER_BYTE, epsilon);
            }
            else
                backend.call(rmsnorm_fn, x.raw_values_data(), gains, y.raw_values_data(), rows, groups, columns,
                             row_values * sizeof(input_t), row_values * sizeof(scalar_t), epsilon);
            if (!stats.expect_status(backend.synchronize())) return stats;
            if constexpr (block_scaled) {
                typename scalar_t::cref_t const y_cref = y.view().cref();
                stats.expect_status(nk_cast_best(&y_cref, scalar_t::dtype(), decoded.raw_values_data(), nk_f32_k,
                                                 rows * row_values, nk::default_capabilities(), nullptr));
            }

            for (std::size_t row = 0; row < rows; row++)
                for (std::size_t group = 0; group < groups; group++) {
                    std::size_t const first = row * row_values + group * columns;
                    double sum_squares = 0;
                    for (std::size_t column = 0; column < columns; ++column) {
                        double const value = to_double(x[first + column]);
                        sum_squares += value * value;
                    }
                    double const inverse_rms = 1 / std::sqrt(sum_squares / columns + epsilon);
                    auto const normalized = [&](std::size_t column) -> double {
                        return to_double(x[first + column]) * inverse_rms * (gains ? gains[column] : 1.0f);
                    };
                    if constexpr (block_scaled) {
                        using element_t = typename scalar_t::element_t;
                        // Rounding and clipping each take up to a top-binade step
                        constexpr double block_step = 2.0 / (1u << (nk::numeric_limits_of<element_t>::digits - 1));
                        for (std::size_t start = 0; start < columns; start += block_size) {
                            double expected[block_size];
                            double largest = 0;
                            for (std::size_t index = 0; index < block_size; ++index) {
                                expected[index] = normalized(start + index);
                                largest = nk::max_of(largest, std::fabs(expected[index]));
                            }
                            for (std::size_t index = 0; index < block_size; ++index)
                                stats.accumulate_bounded(decoded[first + start + index], expected[index],
                                                         bound * std::fabs(expected[index]) + block_step * largest);
                        }
                    }
                    else
                        for (std::size_t column = 0; column < columns; ++column) {
                            double const expected = normalized(column);
                            stats.accumulate_bounded(y[first + column], expected, bound * std::fabs(expected));
                        }
                }
        }

    // Values of ±8 give an inverse RMS within the tier bound of 1/8, so outputs are casts of ±γ or,
    // at a tie, of its neighbour: saturation, overflow, a zero row, and rows a NaN or ∞ poisons
    if constexpr (!std::is_same_v<input_t, scalar_t> && !block_scaled) {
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
    if constexpr ((wide_tier || narrow_tier) && !block_scaled) {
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

    // The special-values sweep in the inputs or the gains
    if constexpr (each_sweep_holds_forward_norms_k)
        for (special_case_t const &sweep : special_cases()) {
            std::size_t const sweep_rows = 2, columns = special_width(sweep), stride = columns + 3;
            nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns);
            auto x = make_vector<input_t>(backend, (sweep_rows + 1) * stride);
            auto y = make_vector<scalar_t>(backend, sweep_rows * columns);
            auto gamma = make_vector<f32_t>(backend, 2 * stride);
            fill_random(generator, x);
            for (std::size_t col = 0; col < 2 * stride; col++) gamma[col] = gain_distribution(generator);
            if (!(sweep.index % 2 ? place_special(sweep, gamma, 1, columns, stride)
                                  : place_special(sweep, x, sweep_rows, columns, stride)))
                continue;
            backend.call(rmsnorm_fn, x.raw_values_data(), gamma.raw_values_data(), y.raw_values_data(), sweep_rows,
                         std::size_t(1), columns, stride * sizeof(input_t), columns * sizeof(scalar_t), epsilon);
            if (!stats.expect_status(backend.synchronize())) return stats;
            // Squares sum under the row's largest finite power of two, which F64 inputs need
            double inverse_rms[2] = {0, 0};
            for (std::size_t row = 0; row < sweep_rows; row++) {
                double largest = 0, sum_squares = 0;
                for (std::size_t col = 0; col < columns; col++)
                    if (std::isfinite(to_double(x[row * stride + col])))
                        largest = nk::max_of(largest, std::fabs(to_double(x[row * stride + col])));
                int const exponent = largest > 0 ? std::ilogb(largest) : 0;
                for (std::size_t col = 0; col < columns; col++)
                    sum_squares += std::pow(std::ldexp(to_double(x[row * stride + col]), -exponent), 2);
                inverse_rms[row] = std::ldexp(1 / std::sqrt(sum_squares / columns + std::ldexp(epsilon, -2 * exponent)),
                                              -exponent);
            }
            for (std::size_t index = 0; index < sweep_rows * columns; index++) {
                std::size_t const row = index / columns, col = index % columns;
                double const expected = to_double(x[row * stride + col]) * inverse_rms[row] * to_double(gamma[col]);
                if (special_value_holds(y[index], expected, bound * std::fabs(expected))) continue;
                report_special_failure("RMSNorm", sweep, index, to_double(y[index]), expected);
                break;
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

    // The special-values sweep in SiLU's gate, and in SwiGLU's gate or up rows
    for (special_case_t const &sweep : special_cases()) {
        std::size_t const sweep_rows = 2, columns = special_width(sweep), stride = columns + 3;
        bool const gated = sweep.index % 3 != 0, in_up = sweep.index % 3 == 2;
        auto gate = make_vector<scalar_t>(backend, (sweep_rows + 1) * stride),
             up = make_vector<scalar_t>(backend, (sweep_rows + 1) * stride);
        auto y = make_vector<scalar_t>(backend, sweep_rows * columns);
        fill_random(generator, gate), fill_random(generator, up);
        if (!place_special(sweep, in_up ? up : gate, sweep_rows, columns, stride)) continue;
        backend.call(swiglu_fn, gate.raw_values_data(), gated ? up.raw_values_data() : nullptr, y.raw_values_data(),
                     sweep_rows, columns, stride * sizeof(scalar_t), stride * sizeof(scalar_t),
                     columns * sizeof(scalar_t), gate_scale, output_scale);
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t index = 0; index < sweep_rows * columns; index++) {
            std::size_t const row = index / columns, col = index % columns;
            double const up_value = gated ? to_double(up[row * stride + col]) : 1;
            double const expected = silu_reference(to_double(gate[row * stride + col]) * gate_scale) * up_value *
                                    output_scale;
            if (special_value_holds(y[index], expected, stats.error_bound.relative * std::fabs(expected))) continue;
            report_special_failure(gated ? "SwiGLU" : "SiLU", sweep, index, to_double(y[index]), expected);
            break;
        }
    }

    // SiLU's tail, where eˣ leaves F32 before the product does, and SwiGLU's extreme factors and
    // its classification at FLT_MAX: a result past F32 is +∞, and one inside it never is; on the
    // host, finite factors never raise FE_INVALID. A finite @p exact replaces the F64 reference
    // where F64 itself rounds the deciding term away
    if constexpr (std::is_same_v<scalar_t, f32_t>) {
        double const largest = (std::numeric_limits<nk_f32_t>::max)();
        auto expect_swiglu = [&](double gate_value, double up_value, nk_f32_t case_gate_scale,
                                 nk_f32_t case_output_scale, std::size_t width,
                                 double exact = std::numeric_limits<double>::quiet_NaN()) {
            auto gate = make_vector<scalar_t>(backend, width), up = make_vector<scalar_t>(backend, width),
                 y = make_vector<scalar_t>(backend, width);
            for (std::size_t index = 0; index < width; index++)
                gate[index] = narrow<scalar_t>(gate_value), up[index] = narrow<scalar_t>(up_value);
            clear_invalid_flag();
            backend.call(swiglu_fn, gate.raw_values_data(), up.raw_values_data(), y.raw_values_data(), std::size_t(1),
                         width, width * sizeof(scalar_t), width * sizeof(scalar_t), width * sizeof(scalar_t),
                         case_gate_scale, case_output_scale);
            if (!stats.expect_status(backend.synchronize())) return false;
            if constexpr (std::is_same_v<backend_type_, host_backend_t>)
                if (std::isfinite(gate_value * up_value * case_gate_scale * case_output_scale) &&
                    !stats.expect_true(!raised_invalid_flag(), "SwiGLU raises FE_INVALID on finite factors"))
                    return false;
            double const expected = !std::isnan(exact) ? exact
                                                       : silu_reference(to_double(gate[0]) * case_gate_scale) *
                                                             to_double(up[0]) * case_output_scale;
            bool held = true;
            for (std::size_t index = 0; index < width; index++) {
                double const result = to_double(y[index]);
                if (std::isinf(static_cast<nk_f32_t>(expected)))
                    held = held && result == std::copysign(HUGE_VAL, expected);
                else
                    held = held && std::isfinite(result) && (static_cast<nk_f32_t>(expected) == 0 || result != 0) &&
                           std::signbit(result) == std::signbit(expected) &&
                           std::fabs(result - expected) <= stats.error_bound.relative * std::fabs(expected) + 0x1p-149;
            }
            return stats.expect_true(held, "SwiGLU misses its tail or its F32 boundary");
        };
        std::vector<double> tail {-89, -90, -104, -108, -87.33654, -103.97208, -149.999};
        for (double x = -160; x <= -80; x += 0.75) tail.push_back(x);
        for (std::size_t width = 1; width <= 67; width++)
            for (double const up_value : {1.0, 0x1p120})
                expect_swiglu(tail[width % tail.size()], up_value, 1, 1, width);
        for (double const x : tail)
            for (double const up_value : {1.0, 0x1p120}) expect_swiglu(x, up_value, 1, 1, 17);
        expect_swiglu(-100, largest, 1, 1, 17);
        expect_swiglu(largest, 0.25, 2, 1, 17);
        expect_swiglu(largest, 0, 2, 1, 17);
        expect_swiglu(-largest, 0, 2, 1, 17);
        expect_swiglu(-0x1p-127, 1, 0x1p127f, 1, 17);
        // The numerator is the overflow midpoint 2¹²⁸ − 2¹⁰³, which 1 + e⁻⁶⁴ pulls under; F64
        // rounds that denominator to 1
        expect_swiglu(64, 0x1.fp52, 1, 0x1.08421p69f, 17, largest);
        expect_swiglu(128, 0x1.fp51, 1, 0x1.08421p69f, 17, largest);
        expect_swiglu(-0x1p-127, 1, std::numeric_limits<nk_f32_t>::infinity(), 1, 17);
        expect_swiglu(0x1.06p127, 0x1.333334p0, 1, 0x1.a0e548p0f, 17);
        expect_swiglu(0x1.000cp127, 1, 1, 0x1.ffe8p0f, 17);
        expect_swiglu(2, largest / 2, 1, 0x1.22a556p0f, 17);
        expect_swiglu(0x1.000002p-126, 1, 1, 0x1p-23f, 17);
        expect_swiglu(-20, 0x1p125, 1, 194066064.0f, 17);
        for (double const gate_value : {-0x1p30, -1e8, -0.0}) expect_swiglu(gate_value, 1, 1, 1, 17);
        expect_swiglu(-0.0, 0x1p127, 1, 1, 17);
        expect_swiglu(-0.0, 0x1p127, 1, 1.5f, 17);
        expect_swiglu(0x1p-30, 1, 1, 0x1p-119f, 17);
        expect_swiglu(1, 1, 1, 0x1p-128f, 17);
        expect_swiglu(-largest, 1, 2, 1, 17);
        expect_swiglu(-largest, 1, 1, 1, 17);
        expect_swiglu(largest, 0.5, 1, 1, 17);
        expect_swiglu(0x1p-100, 0x1p127, 0x1p-100f, 0x1p127f, 17);
        for (double const gate_value : {1.0, -1.0})
            expect_swiglu(gate_value, 1, std::numeric_limits<nk_f32_t>::infinity(), 1, 17);
        expect_swiglu(-0x1.06p127, 0x1.333334p0, 1, 0x1.a0e548p0f, 17);
        expect_swiglu(0x1p-149, 0x1p127, 1, 1, 17);
        expect_swiglu(0x1.8p-148, 0x1p127, 0.5f, 1, 17);
        expect_swiglu(0x1.1p-100, 0x1p120, 0x1.1p-50f, 1, 17);
        expect_swiglu(largest, 0x1.6p0, 1, 0x1.745d18p-1f, 17);
    }
    return stats;
}

/** SwiGLU gradients over a fused @b [rows,2×columns] buffer of gate and up rows against an F64
 *  reference, then plain SiLU's with a NULL @c up, at widths with and without a vector tail. Gates
 *  span z from −10 to 10, through the root of 1 + z × (1 − σ) near z ≈ −1.28, where the bound
 *  scales with the magnitudes of the gate gradient's terms rather than with the gradient. Extreme
 *  inputs with finite gradients must give them, and a NaN must reach every gradient it feeds. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename kernel_type_>
error_stats_t test_swiglu_gradients(kernel_type_ kernel) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<double> gate_distribution(-40, 40), up_distribution(-2, 2);
    std::uniform_real_distribution<float> gradient_distribution(-1, 1);
    nk_f64_t const bound = nk_each_swiglu_gradients_error_bound(scalar_t::dtype());
    nk_f32_t const gate_scale = 0.25f, output_scale = 2.0f;
    std::size_t const rows = 37;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (std::size_t const columns : {1, 7, 129, 1030})
            for (bool const gated : {true, false}) {
                std::size_t const fused_values = 2 * columns + 3, gradient_values = columns + 5;
                auto fused = make_vector<scalar_t>(backend, rows * fused_values);
                auto y_gradient = make_vector<f32_t>(backend, rows * gradient_values);
                auto gate_gradient = make_vector<f32_t>(backend, rows * gradient_values);
                auto up_gradient = make_vector<f32_t>(backend, rows * gradient_values);
                for (std::size_t row = 0; row < rows; row++)
                    for (std::size_t col = 0; col < columns; col++) {
                        fused[row * fused_values + col] = narrow<scalar_t>(gate_distribution(generator));
                        fused[row * fused_values + columns + col] = narrow<scalar_t>(up_distribution(generator));
                        y_gradient[row * gradient_values + col] = gradient_distribution(generator);
                    }
                auto const *gate = fused.raw_values_data();
                auto const *up = gated ? gate + columns : nullptr;
                std::size_t const fused_stride = fused_values * sizeof(scalar_t);
                std::size_t const gradient_stride = gradient_values * sizeof(nk_f32_t);

                backend.call(kernel, gate, up, y_gradient.raw_values_data(), gate_gradient.raw_values_data(),
                             gated ? up_gradient.raw_values_data() : nullptr, rows, columns, fused_stride, fused_stride,
                             gradient_stride, gradient_stride, gradient_stride, gate_scale, output_scale);
                if (!stats.expect_status(backend.synchronize())) return stats;

                for (std::size_t row = 0; row < rows; row++)
                    for (std::size_t col = 0; col < columns; col++) {
                        double const z = to_double(fused[row * fused_values + col]) * gate_scale;
                        double const up_value = gated ? to_double(fused[row * fused_values + columns + col]) : 1;
                        double const exponential = std::exp(-z), sigmoid = 1 / (1 + exponential);
                        double const sigmoid_gradient = to_double(y_gradient[row * gradient_values + col]) *
                                                        output_scale * sigmoid;
                        double const slope_term = z * exponential * sigmoid;
                        double const gate_term = sigmoid_gradient * up_value * gate_scale;
                        stats.accumulate_bounded(gate_gradient[row * gradient_values + col],
                                                 gate_term * (1 + slope_term),
                                                 bound * std::fabs(gate_term) * (1 + std::fabs(slope_term)));
                        if (gated)
                            stats.accumulate_bounded(up_gradient[row * gradient_values + col], sigmoid_gradient * z,
                                                     bound * std::fabs(sigmoid_gradient * z));
                    }
            }

    // Finite gradients of extreme inputs: z past where σ leaves F32, beside y and up whose products
    // overflow F32 when σ multiplies last, then a NaN in each input of the last three elements
    std::size_t const columns = 37, poisoned = columns - 3;
    double const up_magnitude = nk::min_of(0x1p120, to_double(nk::finite_max<scalar_t>()) / 2);
    auto gate = make_vector<scalar_t>(backend, columns), up = make_vector<scalar_t>(backend, columns);
    auto y_gradient = make_vector<f32_t>(backend, columns), gate_gradient = make_vector<f32_t>(backend, columns);
    auto up_gradient = make_vector<f32_t>(backend, columns);
    for (std::size_t col = 0; col < columns; col++) {
        bool const falling = col % 2 == 0;
        double const z = (falling ? -1 : 1) * (100 + 100.0 * col / columns);
        gate[col] = narrow<scalar_t>(z / gate_scale);
        up[col] = narrow<scalar_t>(falling ? up_magnitude : 1);
        y_gradient[col] = 0x1p100f;
    }
    gate[poisoned] = scalar_t::quiet_nan(), up[poisoned + 1] = scalar_t::quiet_nan();
    y_gradient[poisoned + 2] = std::numeric_limits<float>::quiet_NaN();
    backend.call(kernel, gate.raw_values_data(), up.raw_values_data(), y_gradient.raw_values_data(),
                 gate_gradient.raw_values_data(), up_gradient.raw_values_data(), std::size_t(1), columns,
                 columns * sizeof(scalar_t), columns * sizeof(scalar_t), columns * sizeof(nk_f32_t),
                 columns * sizeof(nk_f32_t), columns * sizeof(nk_f32_t), gate_scale, output_scale);
    if (!stats.expect_status(backend.synchronize())) return stats;
    for (std::size_t col = 0; col < poisoned; col++) {
        double const z = to_double(gate[col]) * gate_scale;
        double const sigmoid = 1 / (1 + std::exp(-z)), slope_term = z * std::exp(-z) * sigmoid;
        double const sigmoid_gradient = to_double(y_gradient[col]) * output_scale * sigmoid;
        double const gate_term = sigmoid_gradient * to_double(up[col]) * gate_scale;
        // Results below F32's normal range only have to round there
        stats.accumulate_bounded(gate_gradient[col], gate_term * (1 + slope_term),
                                 bound * std::fabs(gate_term) * (1 + std::fabs(slope_term)) + 0x1p-126);
        stats.accumulate_bounded(up_gradient[col], sigmoid_gradient * z,
                                 bound * std::fabs(sigmoid_gradient * z) + 0x1p-126);
    }
    stats.expect_true(std::isnan(to_double(gate_gradient[poisoned])) && std::isnan(to_double(up_gradient[poisoned])) &&
                          std::isnan(to_double(gate_gradient[poisoned + 1])) &&
                          std::isnan(to_double(gate_gradient[poisoned + 2])) &&
                          std::isnan(to_double(up_gradient[poisoned + 2])),
                      "a NaN input leaves a number in a gradient it reaches");

    // A zero gate whose gradient only underflows if t is formed first, then the two infinite gates,
    // whose silu′ tends to 1 and to −0, and a finite gate beside them
    nk_f32_t const tiny_output_scale = 0x1p-80f;
    gate[0] = narrow<scalar_t>(0.0), gate[1] = scalar_t::positive_infinity(), gate[2] = scalar_t::negative_infinity();
    gate[3] = narrow<scalar_t>(1.5), up[0] = narrow<scalar_t>(up_magnitude),
    up[1] = up[2] = up[3] = narrow<scalar_t>(1);
    y_gradient[0] = 0x1p-50f, y_gradient[1] = y_gradient[2] = y_gradient[3] = 1;
    backend.call(kernel, gate.raw_values_data(), up.raw_values_data(), y_gradient.raw_values_data(),
                 gate_gradient.raw_values_data(), up_gradient.raw_values_data(), std::size_t(1), std::size_t(4),
                 columns * sizeof(scalar_t), columns * sizeof(scalar_t), columns * sizeof(nk_f32_t),
                 columns * sizeof(nk_f32_t), columns * sizeof(nk_f32_t), 1.0f, tiny_output_scale);
    if (!stats.expect_status(backend.synchronize())) return stats;
    double const zero_gate_gradient = 0x1p-50 * 0x1p-80 * up_magnitude * 0.5;
    stats.accumulate_bounded(gate_gradient[0], zero_gate_gradient, bound * zero_gate_gradient);
    stats.expect_true(to_double(up_gradient[0]) == 0 && to_double(gate_gradient[1]) == 0x1p-80 &&
                          to_double(up_gradient[1]) == std::numeric_limits<double>::infinity() &&
                          to_double(gate_gradient[2]) == 0 && to_double(up_gradient[2]) == 0 &&
                          std::signbit(to_double(gate_gradient[2])) && std::signbit(to_double(up_gradient[2])),
                      "an infinite gate misses silu's limits");
    double const finite_z = to_double(gate[3]), finite_sigmoid = 1 / (1 + std::exp(-finite_z));
    double const finite_slope = finite_sigmoid * (1 + finite_z * (1 - finite_sigmoid));
    stats.accumulate_bounded(gate_gradient[3], 0x1p-80 * finite_slope, bound * 0x1p-80 * (1 + std::fabs(finite_z)));

    // The special-values sweep in SiLU's gate, and in SwiGLU's gate, up or output gradient rows
    for (special_case_t const &sweep : special_cases()) {
        std::size_t const sweep_rows = 2, sweep_columns = special_width(sweep), stride = sweep_columns + 3;
        bool const gated = sweep.index % 4 != 0;
        auto sweep_gate = make_vector<scalar_t>(backend, (sweep_rows + 1) * stride),
             sweep_up = make_vector<scalar_t>(backend, (sweep_rows + 1) * stride);
        auto sweep_y_gradient = make_vector<f32_t>(backend, (sweep_rows + 1) * stride);
        auto sweep_gate_gradient = make_vector<f32_t>(backend, sweep_rows * sweep_columns),
             sweep_up_gradient = make_vector<f32_t>(backend, sweep_rows * sweep_columns);
        for (std::size_t index = 0; index < (sweep_rows + 1) * stride; index++) {
            sweep_gate[index] = narrow<scalar_t>(gate_distribution(generator));
            sweep_up[index] = narrow<scalar_t>(up_distribution(generator));
            sweep_y_gradient[index] = gradient_distribution(generator);
        }
        bool const placed = sweep.index % 4 == 2 ? place_special(sweep, sweep_up, sweep_rows, sweep_columns, stride)
                            : sweep.index % 4 == 3
                                ? place_special(sweep, sweep_y_gradient, sweep_rows, sweep_columns, stride)
                                : place_special(sweep, sweep_gate, sweep_rows, sweep_columns, stride);
        if (!placed) continue;
        backend.call(kernel, sweep_gate.raw_values_data(), gated ? sweep_up.raw_values_data() : nullptr,
                     sweep_y_gradient.raw_values_data(), sweep_gate_gradient.raw_values_data(),
                     gated ? sweep_up_gradient.raw_values_data() : nullptr, sweep_rows, sweep_columns,
                     stride * sizeof(scalar_t), stride * sizeof(scalar_t), stride * sizeof(nk_f32_t),
                     sweep_columns * sizeof(nk_f32_t), sweep_columns * sizeof(nk_f32_t), gate_scale, output_scale);
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t index = 0; index < sweep_rows * sweep_columns; index++) {
            std::size_t const offset = index / sweep_columns * stride + index % sweep_columns;
            double const z = to_double(sweep_gate[offset]) * gate_scale;
            double const up_value = gated ? to_double(sweep_up[offset]) : 1;
            double const scaled_gradient = to_double(sweep_y_gradient[offset]) * output_scale;
            double const gate_factor = scaled_gradient * up_value * gate_scale;
            double const expected_gate = gate_factor * silu_slope_reference(z),
                         expected_up = scaled_gradient * silu_reference(z);
            bool const gate_held = special_value_holds(
                sweep_gate_gradient[index], expected_gate,
                bound * std::fabs(gate_factor) * silu_slope_magnitude(z) + 0x1p-126);
            bool const up_held = !gated || special_value_holds(sweep_up_gradient[index], expected_up,
                                                               bound * std::fabs(expected_up) + 0x1p-126);
            if (gate_held && up_held) continue;
            report_special_failure(gate_held ? "SwiGLU up gradient"
                                   : gated   ? "SwiGLU gate gradient"
                                             : "SiLU gradient",
                                   sweep, index,
                                   to_double(gate_held ? sweep_up_gradient[index] : sweep_gate_gradient[index]),
                                   gate_held ? expected_up : expected_gate);
            break;
        }
    }
    return stats;
}

/** RMSNorm gradients of @p scalar_type_ rows against an F64 reference: 33 rows, so blocks of
 *  vectors end on a partial one, as a pre-norm with a learned γ and as a QK-norm over heads with a
 *  unit one, at widths with and without a vector tail. The input gradient is bounded by the
 *  magnitudes of its two terms, and the gain's gradient, which must overwrite what its buffer held,
 *  by those of its summands, one F32 rounding per vector of the call more. A vector whose sums
 *  overflow F32 must still get its finite gradient, and a NaN must reach all it feeds. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename kernel_type_>
error_stats_t test_rmsnorm_gradients(kernel_type_ kernel) {
    using scalar_t = scalar_type_;
    struct layout {
        std::size_t groups, columns;
    };

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<double> input_distribution(-3, 3);
    std::uniform_real_distribution<float> gradient_distribution(-1, 1), gain_distribution(0.5f, 1.5f);
    nk_f32_t const epsilon = 1e-6f;
    std::size_t const rows = 33;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (layout const vectors :
             {layout {1, 99}, layout {3, 257}, layout {8, 128}, layout {1, 2048}, layout {2, 5}}) {
            std::size_t const groups = vectors.groups, columns = vectors.columns;
            std::size_t const row_values = groups * columns + 16, gradient_values = groups * columns + 8;
            nk_f64_t const bound = nk_each_rmsnorm_gradients_error_bound(scalar_t::dtype(), columns);
            nk_f64_t const gain_bound = bound + rows * groups * nk_accumulation_error_bound(nk_f32_k);
            bool const learned = groups == 1, summed = columns != 128;
            auto x = make_vector<scalar_t>(backend, rows * row_values);
            auto y_gradient = make_vector<f32_t>(backend, rows * gradient_values);
            auto x_gradient = make_vector<f32_t>(backend, rows * gradient_values);
            auto gamma = make_vector<f32_t>(backend, columns), gamma_gradient = make_vector<f32_t>(backend, columns);
            for (std::size_t index = 0; index < rows * row_values; index++)
                x[index] = narrow<scalar_t>(input_distribution(generator));
            for (std::size_t index = 0; index < rows * gradient_values; index++)
                y_gradient[index] = gradient_distribution(generator);
            for (std::size_t col = 0; col < columns; col++)
                gamma[col] = gain_distribution(generator), gamma_gradient[col] = 1e30f;

            backend.call(kernel, x.raw_values_data(), learned ? gamma.raw_values_data() : nullptr,
                         y_gradient.raw_values_data(), x_gradient.raw_values_data(),
                         summed ? gamma_gradient.raw_values_data() : nullptr, rows, groups, columns,
                         row_values * sizeof(scalar_t), gradient_values * sizeof(nk_f32_t),
                         gradient_values * sizeof(nk_f32_t), epsilon);
            if (!stats.expect_status(backend.synchronize())) return stats;

            std::vector<double> expected_gains(columns, 0.0), gain_magnitudes(columns, 0.0);
            for (std::size_t row = 0; row < rows; row++)
                for (std::size_t group = 0; group < groups; group++) {
                    std::size_t const first = row * row_values + group * columns;
                    std::size_t const first_gradient = row * gradient_values + group * columns;
                    double sum_squares = 0, sum_products = 0, product_magnitudes = 0;
                    for (std::size_t col = 0; col < columns; col++) {
                        double const value = to_double(x[first + col]);
                        double const gained = to_double(y_gradient[first_gradient + col]) *
                                              (learned ? to_double(gamma[col]) : 1.0);
                        sum_squares += value * value, sum_products += gained * value;
                        product_magnitudes += std::fabs(gained * value);
                    }
                    double const inverse_rms = 1 / std::sqrt(sum_squares / columns + epsilon);
                    double const correction = inverse_rms * inverse_rms * inverse_rms / columns;
                    for (std::size_t col = 0; col < columns; col++) {
                        double const value = to_double(x[first + col]);
                        double const output_gradient = to_double(y_gradient[first_gradient + col]);
                        double const gained = output_gradient * (learned ? to_double(gamma[col]) : 1.0);
                        stats.accumulate_bounded(
                            x_gradient[first_gradient + col], inverse_rms * gained - value * correction * sum_products,
                            bound *
                                (inverse_rms * std::fabs(gained) + std::fabs(value) * correction * product_magnitudes));
                        expected_gains[col] += output_gradient * value * inverse_rms;
                        gain_magnitudes[col] += std::fabs(output_gradient * value * inverse_rms);
                    }
                }
            for (std::size_t col = 0; col < columns && summed; col++)
                stats.accumulate_bounded(gamma_gradient[col], expected_gains[col], gain_bound * gain_magnitudes[col]);
        }

    // Finite gradients of a vector whose sums and products overflow F32, and a vector with a NaN,
    // which turns its own gradient and every gain's gradient into NaN
    std::size_t const columns = 99;
    double const x_magnitude = nk::min_of(0x1p100, to_double(nk::finite_max<scalar_t>()) / 4);
    nk_f64_t const bound = nk_each_rmsnorm_gradients_error_bound(scalar_t::dtype(), columns);
    auto x = make_vector<scalar_t>(backend, 2 * columns);
    auto y_gradient = make_vector<f32_t>(backend, 2 * columns), x_gradient = make_vector<f32_t>(backend, 2 * columns);
    auto gamma = make_vector<f32_t>(backend, columns), gamma_gradient = make_vector<f32_t>(backend, columns);
    for (std::size_t index = 0; index < 2 * columns; index++)
        x[index] = narrow<scalar_t>(x_magnitude * input_distribution(generator)),
        y_gradient[index] = 0x1p120f * gradient_distribution(generator);
    for (std::size_t col = 0; col < columns; col++) gamma[col] = gain_distribution(generator);
    x[columns + 7] = scalar_t::quiet_nan();
    backend.call(kernel, x.raw_values_data(), gamma.raw_values_data(), y_gradient.raw_values_data(),
                 x_gradient.raw_values_data(), gamma_gradient.raw_values_data(), std::size_t(2), std::size_t(1),
                 columns, columns * sizeof(scalar_t), columns * sizeof(nk_f32_t), columns * sizeof(nk_f32_t), epsilon);
    if (!stats.expect_status(backend.synchronize())) return stats;
    double sum_squares = 0, sum_products = 0, product_magnitudes = 0;
    for (std::size_t col = 0; col < columns; col++) {
        double const value = to_double(x[col]), gained = to_double(y_gradient[col]) * to_double(gamma[col]);
        sum_squares += value * value, sum_products += gained * value, product_magnitudes += std::fabs(gained * value);
    }
    double const inverse_rms = 1 / std::sqrt(sum_squares / columns + epsilon);
    double const correction = inverse_rms * inverse_rms * inverse_rms / columns;
    bool poisoned = true;
    for (std::size_t col = 0; col < columns; col++) {
        double const value = to_double(x[col]), gained = to_double(y_gradient[col]) * to_double(gamma[col]);
        stats.accumulate_bounded(
            x_gradient[col], inverse_rms * gained - value * correction * sum_products,
            bound * (inverse_rms * std::fabs(gained) + std::fabs(value) * correction * product_magnitudes));
        poisoned = poisoned && std::isnan(to_double(x_gradient[columns + col])) &&
                   std::isnan(to_double(gamma_gradient[col]));
    }
    stats.expect_true(poisoned, "a NaN input leaves a number in a gradient it reaches");

    // Single vectors at ε = 0 against the F64 reference: γ × dy past F32 under a finite result, and
    // squares that F32 rounds away, then four rows whose gain gradients cancel past F32's range
    auto expect_vector = [&](std::vector<double> const &values, std::vector<float> const &gains,
                             std::vector<float> const &gradients) {
        std::size_t const width = values.size();
        auto vector_x = make_vector<scalar_t>(backend, width);
        auto vector_gamma = make_vector<f32_t>(backend, width), vector_y_gradient = make_vector<f32_t>(backend, width);
        auto vector_x_gradient = make_vector<f32_t>(backend, width);
        auto vector_gamma_gradient = make_vector<f32_t>(backend, width);
        for (std::size_t col = 0; col < width; col++)
            vector_x[col] = narrow<scalar_t>(values[col]), vector_gamma[col] = gains[col],
            vector_y_gradient[col] = gradients[col];
        backend.call(kernel, vector_x.raw_values_data(), vector_gamma.raw_values_data(),
                     vector_y_gradient.raw_values_data(), vector_x_gradient.raw_values_data(),
                     vector_gamma_gradient.raw_values_data(), std::size_t(1), std::size_t(1), width,
                     width * sizeof(scalar_t), width * sizeof(nk_f32_t), width * sizeof(nk_f32_t), 0.0f);
        if (!stats.expect_status(backend.synchronize())) return;
        double squares = 0, products = 0, magnitudes = 0;
        for (std::size_t col = 0; col < width; col++) {
            double const value = to_double(vector_x[col]), gained = double(gradients[col]) * gains[col];
            squares += value * value, products += gained * value, magnitudes += std::fabs(gained * value);
        }
        double const scale = 1 / std::sqrt(squares / width), cubed = scale * scale * scale / width;
        for (std::size_t col = 0; col < width; col++) {
            double const value = to_double(vector_x[col]), gained = double(gradients[col]) * gains[col];
            stats.accumulate_bounded(vector_x_gradient[col], scale * gained - value * cubed * products,
                                     bound * (scale * std::fabs(gained) + std::fabs(value) * cubed * magnitudes));
        }
    };
    double const large_input = nk::min_of(0x1p50, to_double(nk::finite_max<scalar_t>()) / 4);
    double const tiny_input = to_double(narrow<scalar_t>(0x1p-75)) ? 0x1p-74 : 0x1p-14;
    expect_vector({0.0, large_input}, {0x1p80f, 1.0f}, {0x1p60f, 0.0f});
    expect_vector({tiny_input, tiny_input / 2}, {1.0f, 1.0f}, {1.0f, 1.0f});
    // A product that only F64 keeps finite through its own cancellation, and a γ × dy that F32
    // flushes before a large s scales it back up; F16 can't hold either input
    if (to_double(narrow<scalar_t>(41 * 0x1p-85))) {
        expect_vector({41 * 0x1p-85}, {1.0f}, {1.125f * 0x1p89f});
        expect_vector({0x1p-70, 0.0}, {1.0f, 0x1p-80f}, {0.0f, 0x1p-70f});
    }

    std::size_t const cancelling_rows = 4;
    auto ones = make_vector<scalar_t>(backend, cancelling_rows);
    auto unit_gamma = make_vector<f32_t>(backend, 1);
    auto cancelling_gradient = make_vector<f32_t>(backend, cancelling_rows);
    auto cancelling_x_gradient = make_vector<f32_t>(backend, cancelling_rows);
    auto cancelling_gamma_gradient = make_vector<f32_t>(backend, 1);
    for (std::size_t row = 0; row < cancelling_rows; row++)
        ones[row] = narrow<scalar_t>(1.0), cancelling_gradient[row] = row < 2 ? 0x1p127f : -0x1p127f;
    unit_gamma[0] = 1.0f;
    backend.call(kernel, ones.raw_values_data(), unit_gamma.raw_values_data(), cancelling_gradient.raw_values_data(),
                 cancelling_x_gradient.raw_values_data(), cancelling_gamma_gradient.raw_values_data(), cancelling_rows,
                 std::size_t(1), std::size_t(1), sizeof(scalar_t), sizeof(nk_f32_t), sizeof(nk_f32_t), 0.0f);
    if (!stats.expect_status(backend.synchronize())) return stats;
    stats.expect_true(std::isfinite(to_double(cancelling_gamma_gradient[0])),
                      "gain gradients that cancel overflow instead");

    // A NaN in one column must not hide the rebase another column's cancelling gradients need
    auto pair_x = make_vector<scalar_t>(backend, 2 * cancelling_rows);
    auto pair_gamma = make_vector<f32_t>(backend, 2);
    auto pair_gradient = make_vector<f32_t>(backend, 2 * cancelling_rows);
    auto pair_x_gradient = make_vector<f32_t>(backend, 2 * cancelling_rows);
    auto pair_gamma_gradient = make_vector<f32_t>(backend, 2);
    for (std::size_t row = 0; row < cancelling_rows; row++) {
        pair_x[2 * row] = pair_x[2 * row + 1] = narrow<scalar_t>(1.0);
        pair_gradient[2 * row] = std::numeric_limits<float>::quiet_NaN();
        pair_gradient[2 * row + 1] = row < 2 ? 0x1p127f : -0x1p127f;
    }
    pair_gamma[0] = pair_gamma[1] = 1.0f;
    backend.call(kernel, pair_x.raw_values_data(), pair_gamma.raw_values_data(), pair_gradient.raw_values_data(),
                 pair_x_gradient.raw_values_data(), pair_gamma_gradient.raw_values_data(), cancelling_rows,
                 std::size_t(1), std::size_t(2), 2 * sizeof(scalar_t), 2 * sizeof(nk_f32_t), 2 * sizeof(nk_f32_t),
                 0.0f);
    if (!stats.expect_status(backend.synchronize())) return stats;
    stats.expect_true(std::isnan(to_double(pair_gamma_gradient[0])) && std::isfinite(to_double(pair_gamma_gradient[1])),
                      "a NaN column hides the rebase of a cancelling one");
    stats.accumulate_bounded(
        cancelling_gamma_gradient[0], 0.0,
        (bound + cancelling_rows * nk_accumulation_error_bound(nk_f32_k)) * cancelling_rows * 0x1p127);

    // The special-values sweep in the inputs, the gains or the output gradients
    for (special_case_t const &sweep : special_cases()) {
        std::size_t const sweep_rows = 2, sweep_columns = special_width(sweep), stride = sweep_columns + 3;
        nk_f64_t const sweep_bound = nk_each_rmsnorm_gradients_error_bound(scalar_t::dtype(), sweep_columns);
        nk_f64_t const gain_bound = sweep_bound + sweep_rows * nk_accumulation_error_bound(nk_f32_k);
        auto sweep_x = make_vector<scalar_t>(backend, (sweep_rows + 1) * stride);
        auto sweep_y_gradient = make_vector<f32_t>(backend, (sweep_rows + 1) * stride);
        auto sweep_x_gradient = make_vector<f32_t>(backend, sweep_rows * sweep_columns);
        auto sweep_gamma = make_vector<f32_t>(backend, 2 * stride);
        auto sweep_gamma_gradient = make_vector<f32_t>(backend, sweep_columns);
        for (std::size_t index = 0; index < (sweep_rows + 1) * stride; index++)
            sweep_x[index] = narrow<scalar_t>(input_distribution(generator)),
            sweep_y_gradient[index] = gradient_distribution(generator);
        for (std::size_t col = 0; col < 2 * stride; col++) sweep_gamma[col] = gain_distribution(generator);
        bool const placed = sweep.index % 3 == 1 ? place_special(sweep, sweep_gamma, 1, sweep_columns, stride)
                            : sweep.index % 3 == 2
                                ? place_special(sweep, sweep_y_gradient, sweep_rows, sweep_columns, stride)
                                : place_special(sweep, sweep_x, sweep_rows, sweep_columns, stride);
        if (!placed) continue;
        backend.call(kernel, sweep_x.raw_values_data(), sweep_gamma.raw_values_data(),
                     sweep_y_gradient.raw_values_data(), sweep_x_gradient.raw_values_data(),
                     sweep_gamma_gradient.raw_values_data(), sweep_rows, std::size_t(1), sweep_columns,
                     stride * sizeof(scalar_t), stride * sizeof(nk_f32_t), sweep_columns * sizeof(nk_f32_t), epsilon);
        if (!stats.expect_status(backend.synchronize())) return stats;
        std::vector<double> expected_gains(sweep_columns, 0.0), gain_magnitudes(sweep_columns, 0.0);
        bool reported = false;
        for (std::size_t row = 0; row < sweep_rows; row++) {
            double sum_squares = 0, sum_products = 0, product_magnitudes = 0;
            for (std::size_t col = 0; col < sweep_columns; col++) {
                double const value = to_double(sweep_x[row * stride + col]);
                double const gained = to_double(sweep_y_gradient[row * stride + col]) * to_double(sweep_gamma[col]);
                sum_squares += value * value, sum_products += gained * value;
                product_magnitudes += std::fabs(gained * value);
            }
            double const inverse_rms = 1 / std::sqrt(sum_squares / sweep_columns + epsilon);
            double const correction = inverse_rms * inverse_rms * inverse_rms / sweep_columns;
            for (std::size_t col = 0; col < sweep_columns; col++) {
                double const value = to_double(sweep_x[row * stride + col]);
                double const output_gradient = to_double(sweep_y_gradient[row * stride + col]);
                double const gained = output_gradient * to_double(sweep_gamma[col]);
                double const expected = inverse_rms * gained - value * correction * sum_products;
                expected_gains[col] += output_gradient * value * inverse_rms;
                gain_magnitudes[col] += std::fabs(output_gradient * value * inverse_rms);
                f32_t const result = sweep_x_gradient[row * sweep_columns + col];
                if (reported || special_value_holds(result, expected,
                                                    sweep_bound * (inverse_rms * std::fabs(gained) +
                                                                   std::fabs(value) * correction * product_magnitudes)))
                    continue;
                report_special_failure("RMSNorm input gradient", sweep, row * sweep_columns + col, to_double(result),
                                       expected);
                reported = true;
            }
        }
        for (std::size_t col = 0; col < sweep_columns && !reported; col++) {
            if (special_value_holds(sweep_gamma_gradient[col], expected_gains[col], gain_bound * gain_magnitudes[col]))
                continue;
            report_special_failure("RMSNorm gain gradient", sweep, col, to_double(sweep_gamma_gradient[col]),
                                   expected_gains[col]);
            reported = true;
        }
    }
    return stats;
}

/** Cross-entropy of @p scalar_type_ logits against an F64 reference, over class counts with and
 *  without a vector tail, a chunk tail, and several chunks. Beside ordinary rows, one row's target
 *  is ignored, one row is all −∞, one row holds a NaN, one row masks half its logits to −∞, one row
 *  spans logits up to 2¹⁰³ apart, whose loss is still finite, one row ties every logit at 2¹⁰⁰, one
 *  ignored row holds a NaN, and one row holds a +∞ beside a finite target. The loss is formed as
 *  (maximum − target) + log Σ, as it must be for the tied row. A second call without the gradient
 *  and the log-sum-exp must give the same losses. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename kernel_type_>
error_stats_t test_crossentropy(kernel_type_ kernel) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<double> logit_distribution(-8, 8);
    std::size_t const rows = 12, ignored_row = 1, empty_row = 2, poisoned_row = 3, masked_row = 4, extreme_row = 5;
    std::size_t const tied_row = 9, ignored_poisoned_row = 10, infinite_row = 11;
    double const extreme_scale = nk::min_of(0x1p100, to_double(nk::finite_max<scalar_t>()) / 16);
    nk_f32_t const gradient_scale = 1.0f / rows;
    double const negligible = 0x1p-100 * gradient_scale;

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (std::size_t const classes : {1, 10, 257, 4099}) {
            std::size_t const logits_values = classes + 3, gradient_values = classes + 5;
            nk_f64_t const bound = nk_each_crossentropy_error_bound(classes);
            auto logits = make_vector<scalar_t>(backend, rows * logits_values);
            auto gradient = make_vector<f32_t>(backend, rows * gradient_values);
            auto targets = make_vector<u32_t>(backend, rows);
            auto losses = make_vector<f32_t>(backend, rows), losses_alone = make_vector<f32_t>(backend, rows);
            auto log_sum_exp = make_vector<f32_t>(backend, rows);
            nk_u32_t *target_values = targets.raw_values_data();
            for (std::size_t row = 0; row < rows; row++) {
                bool const ignored = row == ignored_row || row == ignored_poisoned_row;
                target_values[row] = static_cast<nk_u32_t>(ignored ? classes : generator() % classes);
                for (std::size_t col = 0; col < classes; col++) {
                    bool const masked = row == empty_row || (row == masked_row && col % 2 && col != target_values[row]);
                    double const scale = row == extreme_row ? extreme_scale : 1;
                    logits[row * logits_values + col] = masked ? scalar_t::negative_infinity()
                                                        : row == tied_row
                                                            ? narrow<scalar_t>(0x1p100)
                                                            : narrow<scalar_t>(scale * logit_distribution(generator));
                }
            }
            logits[poisoned_row * logits_values + classes / 2] = scalar_t::quiet_nan();
            logits[ignored_poisoned_row * logits_values + classes / 2] = scalar_t::quiet_nan();
            // A single class has no logit beside the target, so that row stays ordinary
            if (classes > 1)
                logits[infinite_row * logits_values + (target_values[infinite_row] + 1) % classes] =
                    scalar_t::positive_infinity();

            backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses.raw_values_data(),
                         log_sum_exp.raw_values_data(), gradient.raw_values_data(), rows, classes,
                         logits_values * sizeof(scalar_t), gradient_values * sizeof(nk_f32_t), gradient_scale);
            backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses_alone.raw_values_data(),
                         nullptr, nullptr, rows, classes, logits_values * sizeof(scalar_t), std::size_t(0),
                         gradient_scale);
            if (!stats.expect_status(backend.synchronize())) return stats;

            for (std::size_t row = 0; row < rows; row++) {
                std::size_t const first = row * logits_values, first_gradient = row * gradient_values;
                std::size_t const target = target_values[row];
                stats.expect_true(std::memcmp(losses.raw_values_data() + row, losses_alone.raw_values_data() + row,
                                              sizeof(nk_f32_t)) == 0,
                                  "a loss depends on whether the gradient is written");
                if (row == ignored_row || row == ignored_poisoned_row) {
                    bool all_zero = to_double(losses[row]) == 0;
                    for (std::size_t col = 0; col < classes; col++)
                        all_zero = all_zero && to_double(gradient[first_gradient + col]) == 0;
                    stats.expect_true(all_zero, "an ignored target leaves a loss or a gradient");
                    if (row == ignored_poisoned_row)
                        stats.expect_true(std::isnan(to_double(log_sum_exp[row])),
                                          "an ignored row's NaN leaves its log-sum-exp a number");
                    if (row == ignored_poisoned_row) continue;
                }
                if (row == infinite_row && classes > 1) {
                    bool all_nan = true;
                    for (std::size_t col = 0; col < classes; col++)
                        all_nan = all_nan && std::isnan(to_double(gradient[first_gradient + col]));
                    stats.expect_true(to_double(losses[row]) == std::numeric_limits<double>::infinity() &&
                                          to_double(log_sum_exp[row]) == std::numeric_limits<double>::infinity() &&
                                          all_nan,
                                      "a +∞ logit leaves a finite loss, log-sum-exp or gradient");
                    continue;
                }
                if (row == poisoned_row) {
                    bool all_nan = std::isnan(to_double(losses[row])) && std::isnan(to_double(log_sum_exp[row]));
                    for (std::size_t col = 0; col < classes; col++)
                        all_nan = all_nan && std::isnan(to_double(gradient[first_gradient + col]));
                    stats.expect_true(all_nan, "a NaN logit leaves a number in its row");
                    continue;
                }
                if (row == empty_row) {
                    stats.expect_true(to_double(losses[row]) == std::numeric_limits<double>::infinity() &&
                                          to_double(log_sum_exp[row]) == -std::numeric_limits<double>::infinity(),
                                      "a row of −∞ logits has a finite loss or log-sum-exp");
                    for (std::size_t col = 0; col < classes; col++) {
                        double const value = to_double(gradient[first_gradient + col]);
                        // exp2(−∞) is exactly 0 on every tier
                        stats.expect_true(
                            col == target ? std::fabs(value + gradient_scale) <= bound * gradient_scale : value == 0,
                            "a row of −∞ logits moves more than its target");
                    }
                    continue;
                }
                double maximum = -std::numeric_limits<double>::infinity(), sum = 0;
                for (std::size_t col = 0; col < classes; col++)
                    maximum = nk::max_of(maximum, to_double(logits[first + col]));
                for (std::size_t col = 0; col < classes; col++)
                    sum += std::exp(to_double(logits[first + col]) - maximum);
                double const expected_log_sum_exp = maximum + std::log(sum);
                stats.accumulate_bounded(log_sum_exp[row], expected_log_sum_exp,
                                         bound * (1 + std::fabs(expected_log_sum_exp)));
                if (row == ignored_row) continue;
                double const target_logit = to_double(logits[first + target]);
                // Rounding the log-sum-exp first would lose log Σ beside a large maximum
                double const expected_loss = (maximum - target_logit) + std::log(sum);
                stats.accumulate_bounded(losses[row], expected_loss,
                                         bound * (1 + std::fabs(maximum - target_logit) + std::log(sum)));
                for (std::size_t col = 0; col < classes; col++) {
                    double const logit = to_double(logits[first + col]),
                                 actual = to_double(gradient[first_gradient + col]);
                    if (std::isinf(logit)) {
                        stats.expect_true(actual == 0, "a −∞ logit has a gradient");
                        continue;
                    }
                    double const probability = std::exp(logit - maximum) / sum, hit = col == target;
                    // The target's gradient is −(1 − p), bounded by that complement, not by 1
                    double const magnitude = hit ? (sum - std::exp(logit - maximum)) / sum : probability;
                    if (probability < 0x1p-100 && !hit) {
                        stats.expect_true(std::fabs(actual) <= negligible, "a vanishing probability has a gradient");
                        continue;
                    }
                    stats.accumulate_bounded(
                        gradient[first_gradient + col], (probability - hit) * gradient_scale,
                        bound * (1 + std::fabs(logit - maximum) + std::log(sum)) * magnitude * gradient_scale +
                            hit * negligible);
                }
            }
        }

    // A target with a 2⁻²⁹ complement, tied logits at an infinite scale, and +∞ at the target
    auto edge_logits = make_vector<scalar_t>(backend, 6);
    auto edge_gradient = make_vector<f32_t>(backend, 6);
    auto edge_targets = make_vector<u32_t>(backend, 3);
    auto edge_losses = make_vector<f32_t>(backend, 3), edge_log_sum_exp = make_vector<f32_t>(backend, 3);
    edge_logits[0] = narrow<scalar_t>(0.0), edge_logits[1] = narrow<scalar_t>(-20.0);
    edge_logits[2] = edge_logits[3] = narrow<scalar_t>(1.0);
    edge_logits[4] = scalar_t::positive_infinity(), edge_logits[5] = narrow<scalar_t>(0.0);
    nk_u32_t *edge_target_values = edge_targets.raw_values_data();
    for (std::size_t row = 0; row < 3; row++) edge_target_values[row] = 0;
    for (float const scale : {1.0f, std::numeric_limits<float>::infinity()}) {
        backend.call(kernel, edge_logits.raw_values_data(), edge_targets.raw_values_data(),
                     edge_losses.raw_values_data(), edge_log_sum_exp.raw_values_data(), edge_gradient.raw_values_data(),
                     std::size_t(3), std::size_t(2), 2 * sizeof(scalar_t), 2 * sizeof(nk_f32_t), scale);
        if (!stats.expect_status(backend.synchronize())) return stats;
        if (scale == 1.0f) {
            double const complement = std::exp(-20.0) / (1 + std::exp(-20.0));
            stats.accumulate_bounded(edge_gradient[0], -complement,
                                     nk_each_crossentropy_error_bound(2) * 2 * complement);
            stats.expect_true(to_double(edge_log_sum_exp[2]) == std::numeric_limits<double>::infinity() &&
                                  std::isnan(to_double(edge_losses[2])),
                              "a +∞ target logit leaves a finite log-sum-exp or a number for its loss");
        }
        else
            stats.expect_true(to_double(edge_gradient[2]) == -std::numeric_limits<double>::infinity() &&
                                  to_double(edge_gradient[3]) == std::numeric_limits<double>::infinity(),
                              "tied logits at an infinite scale miss their infinite gradients");
    }

    // The special-values sweep in the logits of a row and of an ignored one, which is masked
    std::vector<double> expected_gradient;
    for (special_case_t const &sweep : special_cases()) {
        std::size_t const sweep_rows = 2, classes = special_width(sweep), stride = classes + 3;
        nk_f64_t const bound = nk_each_crossentropy_error_bound(classes);
        auto logits = make_vector<scalar_t>(backend, sweep_rows * stride);
        auto gradient = make_vector<f32_t>(backend, sweep_rows * classes);
        auto targets = make_vector<u32_t>(backend, sweep_rows);
        auto losses = make_vector<f32_t>(backend, sweep_rows), log_sum_exp = make_vector<f32_t>(backend, sweep_rows);
        for (std::size_t index = 0; index < sweep_rows * stride; index++)
            logits[index] = narrow<scalar_t>(logit_distribution(generator));
        nk_u32_t *target_values = targets.raw_values_data();
        target_values[0] = static_cast<nk_u32_t>(sweep.index / 2 % classes);
        target_values[1] = static_cast<nk_u32_t>(classes);
        if (!place_special(sweep, logits, 1, classes, stride)) continue;
        backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses.raw_values_data(),
                     log_sum_exp.raw_values_data(), gradient.raw_values_data(), sweep_rows, classes,
                     stride * sizeof(scalar_t), classes * sizeof(nk_f32_t), gradient_scale);
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t row = 0; row < sweep_rows; row++) {
            crossentropy_reference_t const expected = crossentropy_reference(
                logits, row * stride, classes, target_values[row], gradient_scale, expected_gradient);
            if (!special_value_holds(log_sum_exp[row], expected.log_sum_exp,
                                     bound * (1 + std::fabs(expected.log_sum_exp)))) {
                report_special_failure("cross-entropy log-sum-exp", sweep, row, to_double(log_sum_exp[row]),
                                       expected.log_sum_exp);
                break;
            }
            if (!special_value_holds(losses[row], expected.loss, bound * (1 + std::fabs(expected.loss)))) {
                report_special_failure("cross-entropy loss", sweep, row, to_double(losses[row]), expected.loss);
                break;
            }
            std::size_t col = 0;
            for (; col < classes; col++) {
                double const logit_gap = std::fabs(to_double(logits[row * stride + col]) - expected.log_sum_exp);
                double const tolerance = bound * (1 + (std::isfinite(logit_gap) ? logit_gap : 0)) * gradient_scale +
                                         negligible;
                if (!special_value_holds(gradient[row * classes + col], expected_gradient[col], tolerance)) break;
            }
            if (col == classes) continue;
            report_special_failure("cross-entropy gradient", sweep, row * classes + col,
                                   to_double(gradient[row * classes + col]), expected_gradient[col]);
            break;
        }
    }

    // Weights below F32's range still reach their scale and the target's complement, over a width
    // spanning every tier's main loop and tail, also in place over F32 logits and under a subnormal
    // scale, and a zero scale raises no FE_INVALID on the host; an infinite scale saturates every
    // present class, even one whose exponent overflows, and gives NaN for the absent ones
    {
        constexpr std::size_t wide = 19;
        double const infinity = std::numeric_limits<double>::infinity(), largest = to_double(nk::finite_max<scalar_t>());
        auto logits = make_vector<scalar_t>(backend, wide);
        auto gradient = make_vector<f32_t>(backend, wide), losses = make_vector<f32_t>(backend, 1);
        auto targets = make_vector<u32_t>(backend, 1);
        targets[0] = u32_t(0);
        auto expect_row = [&](double first, double second, double rest, nk_f32_t row_scale, bool in_place = false) {
            double inputs[wide];
            for (std::size_t col = 0; col < wide; col++) {
                logits[col] = narrow<scalar_t>(col == 0 ? first : col == 1 ? second : rest);
                inputs[col] = to_double(logits[col]);
            }
            auto outputs = gradient.raw_values_data();
            if constexpr (std::is_same_v<scalar_t, f32_t>)
                if (in_place) outputs = logits.raw_values_data();
            clear_invalid_flag();
            backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses.raw_values_data(), nullptr,
                         outputs, std::size_t(1), wide, wide * sizeof(scalar_t), wide * sizeof(nk_f32_t), row_scale);
            if (!stats.expect_status(backend.synchronize())) return;
            if constexpr (std::is_same_v<backend_type_, host_backend_t>)
                if (std::isfinite(row_scale) &&
                    !stats.expect_true(!raised_invalid_flag(), "cross-entropy raises FE_INVALID"))
                    return;
            double maximum = -infinity, sum = 0, others = 0, gap = 0;
            for (std::size_t col = 0; col < wide; col++) maximum = nk::max_of(maximum, inputs[col]);
            for (std::size_t col = 0; col < wide; col++) {
                double const weight = std::exp(inputs[col] - maximum);
                sum += weight, others += col ? weight : 0;
                if (std::isfinite(inputs[col])) gap = nk::max_of(gap, maximum - inputs[col]);
            }
            bool present = false;
            for (std::size_t col = 1; col < wide; col++) present = present || inputs[col] != -infinity;
            // Each argument rounds in proportion to its logit gap, as the main sweep allows
            double const bound = nk_each_crossentropy_error_bound(wide) * (1 + nk::min_of(gap, 160.0));
            bool held = true;
            for (std::size_t col = 0; col < wide; col++) {
                double const logit = inputs[col];
                double const result = in_place ? to_double(logits[col]) : to_double(gradient[col]);
                double const reference =
                    std::isinf(row_scale) ? (col ? (logit != -infinity ? row_scale : std::nan(""))
                                                 : (present ? -row_scale : std::nan("")))
                                          : (col ? std::exp(logit - maximum) / sum : -others / sum) * row_scale;
                held = held && (std::isnan(reference)               ? std::isnan(result)
                                : std::isinf(reference)             ? result == reference
                                : static_cast<nk_f32_t>(reference) == 0 ? std::fabs(result) <= 0x1p-149
                                                                       : result != 0 && std::fabs(result - reference) <=
                                                                                            bound * std::fabs(reference) +
                                                                                                0x1p-149);
            }
            stats.expect_true(held, "a weight below F32's range vanished before its scale");
        };
        for (nk_f32_t const huge_scale : {0x1p120f, std::numeric_limits<nk_f32_t>::infinity()})
            expect_row(0, -110, -110, huge_scale);
        expect_row(0, -largest, -infinity, std::numeric_limits<nk_f32_t>::infinity());
        expect_row(largest * 0.5, -largest * 0.5, -infinity, std::numeric_limits<nk_f32_t>::infinity());
        expect_row(0, -104, -104, 1);
        expect_row(0, -103, -103, 0.5f);
        expect_row(0, -1, -infinity, 0x1p-148f);
        expect_row(0, 0x1p-30, -infinity, 0x1p-149f);
        expect_row(-largest, -largest, -largest, 0);
        if constexpr (std::is_same_v<scalar_t, f32_t>) {
            expect_row(0, -100, -infinity, 1, true);
            expect_row(0, -104, -104, 1, true);
        }
    }
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_EACH_HPP
