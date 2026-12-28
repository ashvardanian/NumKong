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

#include <array>    // `std::array`
#include <iterator> // `std::size`
#include <random>   // `std::uniform_real_distribution`

#include "numkong/each.hpp" // `nk_each_rmsnorm_error_bound`, `nk_each_swiglu_error_bound`

#include "harness.hpp" // `error_stats_t`

namespace ashvardanian::numkong::test {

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

/** The logistic σ(z) in @p reference_type_, through the exponential of −|z| alone, so no quotient
 *  meets an overflowed exponential: 0 at −∞, 1 at +∞, NaN for NaN. */
template <typename reference_type_>
reference_type_ sigmoid_reference(reference_type_ z) noexcept {
    reference_type_ const one(1), negative = z < reference_type_(0) ? z : reference_type_(-z);
    reference_type_ const exponential = negative.exp();
    return z < reference_type_(0) ? reference_type_(exponential / (one + exponential))
                                  : reference_type_(one / (one + exponential));
}

/** SiLU, z · σ(z), in @p reference_type_ at its IEEE limits: +∞ itself, −∞ a negative zero, NaN
 *  NaN. */
template <typename reference_type_>
reference_type_ silu_reference(reference_type_ z) noexcept {
    if (z.is_infinite() && z < reference_type_(0)) return reference_type_(-0.0);
    return z * sigmoid_reference(z);
}

/** SiLU's slope, σ(z) · (1 + z · σ(−z)), in @p reference_type_ at its limits: 1 at +∞, a negative
 *  zero at −∞, NaN for NaN. */
template <typename reference_type_>
reference_type_ silu_slope_reference(reference_type_ z) noexcept {
    if (z.is_infinite()) return z < reference_type_(0) ? reference_type_(-0.0) : reference_type_(1);
    reference_type_ const one(1), negated = -z;
    return sigmoid_reference(z) * reference_type_(one + z * sigmoid_reference(negated));
}

/** The magnitude SiLU's slope rounds by, σ(z) · (1 + |z| · σ(−z)), zero past either infinity. */
inline double silu_slope_magnitude(double z) noexcept {
    if (std::isinf(z)) return z > 0 ? 1.0 : 0.0;
    return (1 / (1 + std::exp(-z))) * (1 + std::fabs(z) * (1 / (1 + std::exp(z))));
}

/** One cross-entropy row's loss and natural log-sum-exp in @p reference_type_. */
template <typename reference_type_>
struct crossentropy_results {
    reference_type_ loss, log_sum_exp;
};

/** The cross-entropy of one row of @p logits against @p target in @p reference_type_, writing its
 *  gradient under @p scale into @p gradient. A NaN logit makes all three results NaN. A +∞ logit
 *  gives a +∞ log-sum-exp and loss, NaN when the target is +∞ too, and NaN gradients. A row of −∞
 *  gives a −∞ log-sum-exp, a +∞ loss and the negated @p scale at the target alone. A @p target past
 *  the classes is ignored, keeping the row's log-sum-exp but zeroing its loss and gradient. */
template <typename reference_type_, typename scalar_type_>
crossentropy_results<reference_type_> crossentropy_reference(nk::vector_view<scalar_type_> logits, std::size_t target,
                                                             std::span<reference_type_> gradient, double scale) {
    using reference_t = reference_type_;
    std::size_t const classes = logits.size();
    bool const ignored = target >= classes;
    reference_t const nan(std::numeric_limits<double>::quiet_NaN()), infinity(std::numeric_limits<double>::infinity());
    reference_t const zero(0);
    reference_t maximum = -infinity;
    bool poisoned = false;
    for (std::size_t col = 0; col < classes; col++) {
        reference_t const logit = widen<reference_t>(logits[col]);
        poisoned = poisoned || logit.is_nan();
        if (maximum < logit) maximum = logit;
    }
    std::fill_n(gradient.data(), classes, zero);
    if (poisoned || maximum == infinity) {
        if (!ignored) std::fill_n(gradient.data(), classes, nan);
        bool const target_infinite = !ignored && widen<reference_t>(logits[target]) == infinity;
        return {ignored ? zero : poisoned || target_infinite ? nan : infinity, poisoned ? nan : infinity};
    }
    if (maximum == -infinity) {
        if (!ignored) gradient[target] = reference_t(-scale);
        return {ignored ? zero : infinity, -infinity};
    }
    reference_t sum = zero;
    for (std::size_t col = 0; col < classes; col++) {
        reference_t const shifted = widen<reference_t>(logits[col]) - maximum;
        sum = sum + shifted.exp();
    }
    reference_t const log_sum = sum.log();
    for (std::size_t col = 0; col < classes && !ignored; col++) {
        reference_t const shifted = widen<reference_t>(logits[col]) - maximum;
        reference_t const probability = shifted.exp() / sum;
        gradient[col] = reference_t(probability - reference_t(col == target ? 1 : 0)) * reference_t(scale);
    }
    reference_t const loss = ignored ? zero : reference_t(maximum - widen<reference_t>(logits[target])) + log_sum;
    return {loss, maximum + log_sum};
}

/** The inverse RMS, 1 / √(Σ x² / n + ε), of one vector @p x in @p reference_type_. Dividing x by
 *  the largest finite input's power of two and ε by its square keeps the leading squares in range.
 *  Scaling back in two halves never forms the square of that power, nor the power alone. */
template <typename reference_type_, typename scalar_type_>
reference_type_ rmsnorm_inverse_reference(nk::vector_view<scalar_type_> x, double epsilon) {
    using reference_t = reference_type_;
    std::size_t const columns = x.size();
    double largest = 0;
    for (std::size_t col = 0; col < columns; col++)
        if (std::isfinite(to_double(x[col]))) largest = nk::max_of(largest, std::fabs(to_double(x[col])));
    int const exponent = largest > 0 ? std::ilogb(largest) : 0;
    reference_t sum_squares(0);
    for (std::size_t col = 0; col < columns; col++) {
        reference_t const scaled(std::ldexp(to_double(x[col]), -exponent));
        sum_squares = sum_squares + reference_t(scaled * scaled);
    }
    reference_t const mean = reference_t(sum_squares / reference_t(columns)) +
                             reference_t(std::ldexp(epsilon, -2 * exponent));
    int const half = -exponent / 2;
    return reference_t(reciprocal_square_root_reference(mean) * reference_t(std::ldexp(1.0, half))) *
           reference_t(std::ldexp(1.0, -exponent - half));
}

/** One RMSNorm vector's input gradient s · g − x · s³ / n · Σ g · x for the inverse RMS s and
 *  gained output gradients g = γ · dy, with unit gains when @p gamma is empty. The two terms and
 *  their magnitudes accumulate in @c reference_for<scalar_type_> so cancellation does not erase the
 *  scale of the rounding error. Each vector adds dy · x · s to @p gain_gradients when requested. */
template <typename scalar_type_>
void rmsnorm_gradients_reference(nk::vector_view<scalar_type_> x,
                                 nk::vector_view<typename scalar_type_::gradient_t> gamma,
                                 nk::vector_view<typename scalar_type_::gradient_t> y_gradient,
                                 std::span<tracked<reference_for<scalar_type_>>> input_gradients,
                                 std::span<tracked<reference_for<scalar_type_>>> gain_gradients, double epsilon) {
    using reference_t = reference_for<scalar_type_>;
    using value_t = tracked<reference_t>;
    reference_t const inverse_rms = rmsnorm_inverse_reference<reference_t>(x, epsilon);
    reference_t const cubed = reference_t(inverse_rms * inverse_rms * inverse_rms) / reference_t(x.size());
    value_t const scale(inverse_rms, to_double(inverse_rms)), correction(cubed, to_double(cubed));
    value_t sum_products;
    for (std::size_t col = 0; col < x.size(); col++) {
        value_t const dy(y_gradient[col]), value(x[col]);
        value_t const gained = gamma ? dy * value_t(gamma[col]) : dy;
        input_gradients[col] = scale * gained;
        sum_products = sum_products + gained * value;
        if (!gain_gradients.empty()) gain_gradients[col] = gain_gradients[col] + dy * value * scale;
    }
    for (std::size_t col = 0; col < x.size(); col++)
        input_gradients[col] = input_gradients[col] - value_t(x[col]) * correction * sum_products;
}

/** Unified test for scale: result[i] = alpha * x[i] + beta, with α and β where the kernel reads. */
template <typename scalar_type_, typename backend_type_ = host_backend_t>
error_stats_t test_scale(typename scalar_type_::scale_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using scale_t = typename scalar_t::scale_t;
    using reference_t = reference_for<scalar_t>;
    using value_t = tracked<reference_t>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto input = make_vector<scalar_t>(backend, count), result = make_vector<scalar_t>(backend, count);
    auto coefficients = make_vector<nk::byte_t>(backend, 2 * sizeof(scale_t));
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
    using reference_t = reference_for<scalar_t>;
    using value_t = tracked<reference_t>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto a = make_vector<scalar_t>(backend, count), b = make_vector<scalar_t>(backend, count);
    auto result = make_vector<scalar_t>(backend, count);
    auto coefficients = make_vector<nk::byte_t>(backend, 2 * sizeof(scale_t));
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
    using reference_t = reference_for<scalar_t>;
    using value_t = tracked<reference_t>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto a = make_vector<scalar_t>(backend, count), b = make_vector<scalar_t>(backend, count);
    auto c = make_vector<scalar_t>(backend, count), result = make_vector<scalar_t>(backend, count);
    auto coefficients = make_vector<nk::byte_t>(backend, 2 * sizeof(scale_t));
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

/** Element-wise sums as a residual add: integers exactly against the saturating reference, floats
 *  against the unrounded sum, saturated for narrow floats, within the elementwise bound. */
template <typename scalar_type_, typename backend_type_ = host_backend_t>
error_stats_t test_sum(typename scalar_type_::sum_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using reference_t = reference_for<scalar_t>;
    using value_t = tracked<reference_t>;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_error_bound(scalar_t::dtype()));
    split_mix_generator_t generator(case_stream_key());
    std::size_t const count = test_run.settings.dense_dimensions;
    auto a = make_vector<scalar_t>(backend, count), b = make_vector<scalar_t>(backend, count);
    auto result = make_vector<scalar_t>(backend, count);

    auto const score = [&](std::size_t length) {
        backend.call(kernel, a.raw_values_data(), b.raw_values_data(), length, result.raw_values_data());
        if (!stats.expect_status(backend.synchronize())) return;
        if constexpr (nk::is_integral_dtype<scalar_t>()) {
            for (std::size_t i = 0; i < length; i++) stats.accumulate(result[i], saturating_add_reference(a[i], b[i]));
        }
        else {
            for (std::size_t i = 0; i < length; i++) {
                value_t sum = value_t(a[i]) + value_t(b[i]);
                if constexpr (is_narrow_float<scalar_t>()) {
                    nk_f64_t const limit = to_double(scalar_t::finite_max());
                    sum.value = reference_t(nk::max_of(-limit, nk::min_of(limit, to_double(sum.value))));
                }
                stats.accumulate(result[i], sum);
            }
        }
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

template <typename scalar_type_, typename normalized_type_>
void check_rmsnorm_group(error_stats_t &stats, nk::matrix_view<scalar_type_> y, std::size_t row, std::size_t first,
                         std::size_t columns, normalized_type_ normalized, double bound) {
    for (std::size_t col = 0; col < columns; ++col) {
        double const expected = normalized(col);
        stats.accumulate_bounded(y.operator[](row, first + col), expected, bound * std::fabs(expected));
    }
}

template <typename block_type_, typename normalized_type_>
void check_rmsnorm_group(error_stats_t &stats, nk::block_scaled_matrix_view<block_type_> y, std::size_t row,
                         std::size_t first, std::size_t columns, normalized_type_ normalized, double bound) {
    using element_t = typename block_type_::element_t;
    constexpr std::size_t block_size = block_type_::dimensions_per_value();
    // Rounding and clipping each take up to a top-binade step.
    constexpr double block_step = 2.0 / (1u << (nk::numeric_limits_of<element_t>::digits - 1));
    auto const codes = y.row(row, first);
    for (std::size_t start = 0; start < columns; start += block_size) {
        double expected[block_size], largest = 0;
        for (std::size_t index = 0; index < block_size; ++index) {
            expected[index] = normalized(start + index);
            largest = nk::max_of(largest, std::fabs(expected[index]));
        }
        for (std::size_t index = 0; index < block_size; ++index) {
            auto const actual = narrow<f32_t>(block_scaled_value_at<block_type_>(codes, start + index));
            stats.accumulate_bounded(actual, expected[index],
                                     bound * std::fabs(expected[index]) + block_step * largest);
        }
    }
}

template <typename input_type_, typename output_type_>
void check_rmsnorm_rows(error_stats_t &stats, nk::matrix_view<input_type_> x, nk::vector_view<f32_t> gains,
                        output_type_ y, std::size_t columns, double epsilon, double bound) {
    using reference_t = reference_for<input_type_>;
    for (std::size_t row = 0; row < x.extent(0); ++row)
        for (std::size_t first = 0; first < x.extent(1); first += columns) {
            nk::range_t const channels(first, first + columns);
            auto const input = x.operator[](row, channels, nk::slice).as_vector();
            reference_t const inverse_rms = rmsnorm_inverse_reference<reference_t>(input, epsilon);
            auto const normalized = [&](std::size_t col) {
                reference_t const gain = gains ? widen<reference_t>(gains[col]) : reference_t(1);
                reference_t const value = widen<reference_t>(input[col]) * inverse_rms;
                return to_double(reference_t(value * gain));
            };
            check_rmsnorm_group(stats, y, row, first, columns, normalized, bound);
        }
}

/** The operand an RMSNorm sweep case places its special value in. */
enum class rmsnorm_operand_t { input_k, gain_k, output_gradient_k };

inline std::string_view format_as(rmsnorm_operand_t operand) noexcept {
    constexpr std::string_view names[] = {"input", "gain", "output gradient"};
    return names[static_cast<std::size_t>(operand)];
}

/** One RMSNorm case over @b [rows,groups×columns] inputs: a pre-norm with learned γ when there is
 *  one group, a QK-norm over heads with unit gains when there are several. */
struct rmsnorm_case_t {

    /** Rows of the input and the output. */
    std::size_t rows;

    /** Vectors per row. */
    std::size_t groups;

    /** Values per vector. */
    std::size_t columns;

    /** The operand the sweep case is placed in. */
    rmsnorm_operand_t operand = rmsnorm_operand_t::input_k;

    /** The special-values sweep case, if any. */
    std::optional<special_case_t> special {};
};

/** The row a failed RMSNorm case prints, like "33×3×16385" or "2×1×64, gain, sweep +inf ...". */
inline std::string format_as(rmsnorm_case_t const &test_case) {
    std::string row = fmt::format("{}×{}×{}", test_case.rows, test_case.groups, test_case.columns);
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}, {}", test_case.operand, *test_case.special);
    return row;
}

/** Ragged vectors, whole 16-byte chunks for both layouts and rows longer than the registers hold,
 *  each of whole blocks for block-scaled outputs; then for plain outputs the special-values sweep
 *  over two rows, placed in the inputs or the shared gains in turn. */
template <typename scalar_type_>
std::vector<rmsnorm_case_t> rmsnorm_cases() {
    constexpr std::size_t block_size = nk::dimensions_per_value<scalar_type_>();
    rmsnorm_case_t const layouts[] = {{33, 1, 99}, {33, 3, 16385}, {33, 8, 128}, {33, 1, 2048}, {33, 1, 36864}};
    std::vector<rmsnorm_case_t> cases;
    for (rmsnorm_case_t const &layout : layouts)
        if (layout.columns % block_size == 0) cases.push_back(layout);
    if constexpr (!nk_dtype_is_block_scaled(scalar_type_::dtype()))
        for (special_case_t const &sweep : special_cases())
            cases.push_back({2, 1, special_width(sweep),
                             sweep.index % 2 ? rmsnorm_operand_t::gain_k : rmsnorm_operand_t::input_k, sweep});
    return cases;
}

/** One @c test_rmsnorm case: grouped RMSNorm of padded rows within the bound of the reduction tier,
 *  allowing block-scaled outputs two top-binade steps of each block. A sweep case holds the
 *  special-values contract instead, where a value in a row's tail contributes and one in stride
 *  padding or past the last row leaves every result unchanged. */
template <typename input_type_, typename scalar_type_, typename backend_type_, typename rmsnorm_kernel_type_>
void check_rmsnorm_case(error_stats_t &stats, backend_type_ &backend, rmsnorm_kernel_type_ kernel,
                        split_mix_generator_t &generator, rmsnorm_case_t const &test_case) {
    using input_t = input_type_;
    using scalar_t = scalar_type_;
    using reference_t = reference_for<input_t>;
    constexpr nk_f32_t epsilon = 1e-6f;
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_t::dtype());
    std::optional<special_case_t> const &special = test_case.special;
    std::size_t const rows = test_case.rows, groups = test_case.groups, columns = test_case.columns;
    std::size_t const width = groups * columns, stride = width + (format.block_size ? format.block_size : 16);
    double const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
    auto x = make_vector<input_t>(backend, (rows + 1) * stride);
    auto y = make_vector<scalar_t>(backend, rows * stride);
    auto gamma = make_vector<f32_t>(backend, 2 * stride);
    std::uniform_real_distribution<nk_f32_t> gain_distribution(0.5f, 1.5f);
    fill_random(generator, x);
    for (auto &gain : gamma) gain = gain_distribution(generator);
    if (special &&
        !(test_case.operand == rmsnorm_operand_t::gain_k ? place_special(*special, gamma, 1, columns, stride)
                                                         : place_special(*special, x, rows, columns, stride)))
        return;
    nk::vector_view<f32_t> const gains = groups == 1 ? nk::vector_view<f32_t> {gamma.data(), columns}
                                                     : nk::vector_view<f32_t> {};
    nk::matrix_view<input_t> const inputs = strided_matrix(x.data(), rows, width, stride);
    if constexpr (format.block_size != 0) {
        std::size_t const pitch = stride / format.block_size * format.block_bytes;
        auto const destination = y.ref();
        backend.call(kernel, x.raw_values_data(), gains.raw_values_data(), &destination, rows, groups, columns,
                     stride * sizeof(input_t), pitch, epsilon);
        if (!stats.expect_status(backend.synchronize())) return;
        nk::block_scaled_matrix_view<scalar_t> const outputs {y.cref(), rows, width, pitch};
        check_rmsnorm_rows(stats, inputs, gains, outputs, columns, epsilon, bound);
    }
    else {
        nk::matrix_view<scalar_t> const outputs = strided_matrix(y.data(), rows, width, stride);
        backend.call(kernel, x.raw_values_data(), gains.raw_values_data(), y.raw_values_data(), rows, groups, columns,
                     stride * sizeof(input_t), stride * sizeof(scalar_t), epsilon);
        if (!stats.expect_status(backend.synchronize())) return;
        if (!special) check_rmsnorm_rows(stats, inputs, gains, outputs, columns, epsilon, bound);
        else
            for (std::size_t row = 0; row < rows; ++row) {
                nk::vector_view<input_t> const input = inputs.row(row).as_vector();
                reference_t const inverse_rms = rmsnorm_inverse_reference<reference_t>(input, epsilon);
                for (std::size_t col = 0; col < columns; ++col) {
                    reference_t const value = widen<reference_t>(input[col]) * inverse_rms;
                    double const expected = to_double(reference_t(value * widen<reference_t>(gains[col])));
                    scalar_t const actual = outputs.operator[](row, col);
                    if (special_value_holds(actual, expected, bound * std::fabs(expected))) continue;
                    // ∞ × 0 produces a NaN of unspecified sign, which finite-only casts preserve.
                    if constexpr (!scalar_t::has_nan())
                        if (std::isinf(to_double(input[col])) && std::isnan(expected) &&
                            to_double(actual) == to_double(narrow<scalar_t>(-expected)))
                            continue;
                    report_special_failure("RMSNorm", *special, row * columns + col, to_double(actual), expected);
                    return;
                }
            }
    }
}

/** Values of ±8 give an inverse RMS within the tier bound of 1/8, so outputs are casts of ±γ or, at
 *  a tie, of a neighbour. The gains straddle rounding, saturation and overflow thresholds. A zero
 *  row keeps the sign of each gain, a NaN poisons its row and an infinity normalizes to NaN. */
template <typename input_type_, typename scalar_type_>
void check_rmscast_rounding(error_stats_t &stats, auto &backend, auto rmsnorm_fn) {
    using input_t = input_type_;
    using scalar_t = scalar_type_;
    constexpr nk_f32_t epsilon = 1e-6f;
    constexpr float edge_gains[] = {0.5f,   1.5f,   2.5f,   -2.5f,    3.5f,        126.5f,      127.5f,         -128.5f,
                                    254.5f, 255.5f, 300.0f, -300.0f,  1.00390625f, 1.01171875f, 1.00048828125f, 1.0625f,
                                    1.125f, 7.25f,  26.0f,  57344.0f, 61440.0f,    65520.0f,    3.0e5f,         -0.0f};
    constexpr bool non_finite = input_t::has_infinity() && scalar_t::has_nan();
    std::size_t const columns = 32, edge_rows = 4;
    nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
    auto x_storage = make_vector<input_t>(backend, edge_rows * columns);
    nk::matrix_span<input_t> const x {x_storage.data(), edge_rows, columns};
    auto y_storage = make_vector<scalar_t>(backend, edge_rows * columns);
    nk::matrix_span<scalar_t> const y {y_storage.data(), edge_rows, columns};
    auto gamma = make_vector<f32_t>(backend, columns);
    for (std::size_t col = 0; col < columns; col++) {
        gamma[col] = edge_gains[col % std::size(edge_gains)];
        x.operator[](0, col) = narrow<input_t>(input_t::is_signed() && col % 2 ? -8 : 8);
        x.operator[](2, col) = narrow<input_t>(8), x.operator[](3, col) = narrow<input_t>(8);
    }
    if constexpr (non_finite)
        x.operator[](2, 0) = input_t::quiet_nan(), x.operator[](3, 0) = input_t::positive_infinity();
    backend.call(rmsnorm_fn, x.raw_values_data(), gamma.raw_values_data(), y.raw_values_data(), edge_rows, 1, columns,
                 columns * sizeof(input_t), columns * sizeof(scalar_t), epsilon);
    if (!stats.expect_status(backend.synchronize())) return;
    for (std::size_t col = 0; col < columns; col++) {
        nk_f32_t const gain = edge_gains[col % std::size(edge_gains)];
        nk_f64_t const signed_gain = input_t::is_signed() && col % 2 ? -gain : gain;
        nk_f32_t const products[2] = {(nk_f32_t)(signed_gain * (1 - bound)), (nk_f32_t)(signed_gain * (1 + bound))};
        scalar_t expected[2], normalized = y.operator[](0, col);
        for (std::size_t i = 0; i != 2; ++i) expected[i] = narrow<scalar_t>(products[i]);
        stats.expect_true(std::memcmp(&expected[0], &normalized, sizeof(scalar_t)) == 0 ||
                              std::memcmp(&expected[1], &normalized, sizeof(scalar_t)) == 0,
                          "±γ rounds like either bound around it");
        stats.expect_signed_zero(y.operator[](1, col), to_double(narrow<scalar_t>(0.0f * gain)),
                                 "a zero row stays a signed zero");
        if constexpr (non_finite)
            stats.expect_true(std::isnan(to_double(y.operator[](2, col))), "a NaN poisons its vector");
    }
    if constexpr (non_finite)
        stats.expect_true(std::isnan(to_double(y.operator[](3, 0))), "an infinity normalizes to NaN");
}

/** Rows whose squares underflow or overflow in the reduction type still normalize as rows near one
 *  when ε = 0. The 77 columns leave a vector tail, with both signs and unequal magnitudes so
 *  returning signed zeros or signs alone cannot satisfy the reference. */
template <typename input_type_, typename scalar_type_>
void check_rmsnorm_range(error_stats_t &stats, auto &backend, auto rmsnorm_fn, split_mix_generator_t &generator) {
    using input_t = input_type_;
    using scalar_t = scalar_type_;
    constexpr auto magnitudes = [] {
        if constexpr (nk::numeric_limits_of<input_t>::max_exponent > f32_t::max_exponent())
            return std::array {1e-160, 1e-170, 1e200};
        else return std::array {1e-25, 1e-40, 0x1p70};
    }();
    std::uniform_real_distribution<double> unit_distribution(0.5, 1.5);
    if ((unit_distribution.max)() * magnitudes.back() > to_double(nk::finite_max<input_t>())) return;
    std::size_t const columns = 77, rows = magnitudes.size();
    nk_f64_t const bound = nk_each_rmsnorm_error_bound(input_t::dtype(), scalar_t::dtype(), columns).relative;
    auto x_storage = make_vector<input_t>(backend, rows * columns);
    nk::matrix_span<input_t> const x {x_storage.data(), rows, columns};
    auto y_storage = make_vector<scalar_t>(backend, rows * columns);
    nk::matrix_span<scalar_t> const y {y_storage.data(), rows, columns};
    for (std::size_t row = 0; row < rows; row++)
        for (std::size_t col = 0; col < columns; col++)
            x.operator[](row,
                         col) = narrow<input_t>((col % 3 ? 1 : -1) * unit_distribution(generator) * magnitudes[row]);
    backend.call(rmsnorm_fn, x.raw_values_data(), nullptr, y.raw_values_data(), rows, 1, columns,
                 columns * sizeof(input_t), columns * sizeof(scalar_t), 0.0f);
    if (!stats.expect_status(backend.synchronize())) return;
    check_rmsnorm_rows<input_t, nk::matrix_view<scalar_t>>(stats, x, {}, y, columns, 0, bound);
}

/** Grouped RMSNorm of padded @p input_type_ rows into @p scalar_type_ over @c rmsnorm_cases through
 *  @c check_rmsnorm_case. Plain outputs first meet extreme input ranges, and RMSCast's outputs its
 *  rounding thresholds too. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename input_type_ = scalar_type_,
          typename rmsnorm_kernel_type_>
error_stats_t test_rmsnorm(rmsnorm_kernel_type_ kernel) {
    using input_t = input_type_;
    using scalar_t = scalar_type_;
    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    constexpr bool plain = !nk_dtype_is_block_scaled(scalar_t::dtype());
    if constexpr (plain && !std::is_same_v<input_t, scalar_t>)
        check_rmscast_rounding<input_t, scalar_t>(stats, backend, kernel);
    if constexpr (plain && !nk::numeric_limits_of<input_t>::is_integer)
        check_rmsnorm_range<input_t, scalar_t>(stats, backend, kernel, generator);
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<rmsnorm_case_t> const cases = rmsnorm_cases<scalar_t>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        rmsnorm_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_rmsnorm_case<input_t, scalar_t>(stats, backend, kernel, generator, test_case);
    }
    return stats;
}

/** Whether a SwiGLU case multiplies SiLU of the gate by the up rows or runs plain SiLU. */
enum class swiglu_activation_t { swiglu_k, silu_k };

/** The operand a SwiGLU sweep case places its special value in. */
enum class swiglu_operand_t { gate_k, up_k, output_gradient_k };

/** The values a SwiGLU case reads. */
enum class swiglu_values_t {

    /** Random gates and up rows, or the sweep case's special value among them. */
    random_k,

    /** Gates at the limits of the type: NaN and both infinities, and for the gradients also
     *  magnitudes past where σ leaves F32, beside up rows and output gradients near overflow. */
    limits_k,
};

inline std::string_view format_as(swiglu_activation_t activation) noexcept {
    return activation == swiglu_activation_t::swiglu_k ? "SwiGLU" : "SiLU";
}

inline std::string_view format_as(swiglu_operand_t operand) noexcept {
    constexpr std::string_view names[] = {"gate", "up", "output gradient"};
    return names[static_cast<std::size_t>(operand)];
}

inline std::string_view format_as(swiglu_values_t values) noexcept {
    return values == swiglu_values_t::random_k ? "random" : "limits";
}

/** One SwiGLU case, forward or backward, over @b [rows,columns] gate and up rows. */
struct swiglu_case_t {

    /** SwiGLU, or plain SiLU with a NULL @c up. */
    swiglu_activation_t activation;

    /** Rows of every operand. */
    std::size_t rows;

    /** Values per row. */
    std::size_t columns;

    /** The operand the sweep case is placed in. */
    swiglu_operand_t operand = swiglu_operand_t::gate_k;

    /** The special-values sweep case, if any. */
    std::optional<special_case_t> special {};

    /** The values of the gates, up rows and output gradients. */
    swiglu_values_t values = swiglu_values_t::random_k;
};

/** The row a failed SwiGLU case prints, like "SwiGLU, 37×129", "SiLU, 1×67, limits" or "SiLU,
 *  2×64, gate, sweep ...". */
inline std::string format_as(swiglu_case_t const &test_case) {
    std::string row = fmt::format("{}, {}×{}", test_case.activation, test_case.rows, test_case.columns);
    if (test_case.values == swiglu_values_t::limits_k)
        fmt::format_to(std::back_inserter(row), ", {}", test_case.values);
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}, {}", test_case.operand, *test_case.special);
    return row;
}

/** Fused rows with and without a vector tail as SwiGLU and as SiLU, SiLU's IEEE limits at every
 *  width up to 67 where the type holds NaN, then the special-values sweep over two rows, placed in
 *  SiLU's gate, or in SwiGLU's gate or up rows, in turn. */
template <typename scalar_type_>
std::vector<swiglu_case_t> swiglu_cases() {
    std::vector<swiglu_case_t> cases {{swiglu_activation_t::swiglu_k, 37, 129}, {swiglu_activation_t::silu_k, 37, 130}};
    if constexpr (scalar_type_::has_nan())
        cases.push_back({swiglu_activation_t::silu_k, 1, 67, swiglu_operand_t::gate_k, {}, swiglu_values_t::limits_k});
    if constexpr (holds_special_values<scalar_type_>())
        for (special_case_t const &sweep : special_cases())
            cases.push_back({sweep.index % 3 ? swiglu_activation_t::swiglu_k : swiglu_activation_t::silu_k, 2,
                             special_width(sweep),
                             sweep.index % 3 == 2 ? swiglu_operand_t::up_k : swiglu_operand_t::gate_k, sweep});
    return cases;
}

/** SiLU's IEEE limits, through every tier's exp2, on full vectors and tails of every width up to
 *  @p widest: NaN stays NaN, E4M3's included, and wherever the type holds infinities, −∞ gives
 *  −0 while +∞ gives itself. */
template <typename scalar_type_, typename backend_type_, typename swiglu_kernel_type_>
void check_silu_limits(error_stats_t &stats, backend_type_ &backend, swiglu_kernel_type_ swiglu_fn,
                       std::size_t widest) {
    using scalar_t = scalar_type_;
    using reference_t = reference_for<scalar_t>;
    if constexpr (scalar_t::has_nan()) {
        double const infinity = std::numeric_limits<double>::infinity();
        std::vector<double> edges {std::numeric_limits<double>::quiet_NaN()};
        if constexpr (scalar_t::has_infinity()) edges.push_back(-infinity), edges.push_back(infinity);
        auto inputs = make_vector<scalar_t>(backend, widest), silu = make_vector<scalar_t>(backend, widest);
        for (std::size_t width = 1; width <= widest; width++) {
            for (std::size_t index = 0; index < width; index++)
                inputs[index] = narrow<scalar_t>(edges[(index + width) % edges.size()]);
            backend.call(swiglu_fn, inputs.raw_values_data(), nullptr, silu.raw_values_data(), std::size_t(1), width,
                         width * sizeof(scalar_t), width * sizeof(scalar_t), width * sizeof(scalar_t), 1.0f, 1.0f);
            if (!stats.expect_status(backend.synchronize())) return;
            for (std::size_t index = 0; index < width; index++) {
                double const expected = to_double(
                    silu_reference<reference_t>(reference_t(edges[(index + width) % edges.size()])));
                if (expected == 0) stats.expect_signed_zero(silu[index], expected, "SiLU of −∞ is not −0");
                else stats.accumulate_bounded(silu[index], expected, 0);
            }
        }
    }
}

/** One @c test_swiglu case against @c silu_reference under a non-unit gate and output scale: gate
 *  and up rows fused into one @b [rows,2×columns] buffer, or apart under a sweep case, so a value
 *  in a gate row's padding is never an up value. */
template <typename scalar_type_, typename backend_type_, typename swiglu_kernel_type_>
void check_swiglu_case(error_stats_t &stats, backend_type_ &backend, swiglu_kernel_type_ swiglu_fn,
                       split_mix_generator_t &generator, swiglu_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using reference_t = reference_for<scalar_t>;
    if (test_case.values == swiglu_values_t::limits_k)
        return check_silu_limits<scalar_t>(stats, backend, swiglu_fn, test_case.columns);
    nk_f32_t const gate_scale = 0.25f, output_scale = 2.0f;
    std::optional<special_case_t> const &special = test_case.special;
    bool const gated = test_case.activation == swiglu_activation_t::swiglu_k;
    std::size_t const rows = test_case.rows, columns = test_case.columns, stride = 2 * columns + 3;
    auto gate_storage = make_vector<scalar_t>(backend, (rows + 1) * stride),
         up_storage = make_vector<scalar_t>(backend, (rows + 1) * stride);
    auto y = make_vector<scalar_t>(backend, rows * (columns + 5));
    fill_random(generator, gate_storage), fill_random(generator, up_storage);
    if (special && !place_special(*special, test_case.operand == swiglu_operand_t::up_k ? up_storage : gate_storage,
                                  rows, columns, stride))
        return;
    auto const gate = strided_matrix(gate_storage.data(), rows, columns, stride);
    auto const up = strided_matrix(special ? up_storage.data() : gate_storage.data() + columns, rows, columns, stride);
    auto const output = strided_matrix(y.data(), rows, columns, columns + 5);
    backend.call(swiglu_fn, gate.raw_values_data(), gated ? up.raw_values_data() : nullptr, output.raw_values_data(),
                 rows, columns, gate.stride_bytes(0), up.stride_bytes(0), output.stride_bytes(0), gate_scale,
                 output_scale);
    if (!stats.expect_status(backend.synchronize())) return;
    for (std::size_t index = 0; index < gate.size(); index++) {
        reference_t const z = widen<reference_t>(gate[index]) * reference_t(gate_scale);
        reference_t const up_value = gated ? widen<reference_t>(up[index]) : reference_t(1);
        reference_t const product = silu_reference<reference_t>(z) * up_value;
        double const expected = to_double(reference_t(product * reference_t(output_scale)));
        if (!special) stats.accumulate(output[index], expected);
        else if (!special_value_holds(output[index], expected, stats.error_bound.relative * std::fabs(expected))) {
            report_special_failure(gated ? "SwiGLU" : "SiLU", *special, index, to_double(output[index]), expected);
            return;
        }
    }
}

/** SwiGLU and plain SiLU over @c swiglu_cases through @c check_swiglu_case, after the type's own
 *  @p extra_cases. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename swiglu_kernel_type_,
          typename... case_types_>
error_stats_t test_swiglu(swiglu_kernel_type_ swiglu_fn, case_types_... extra_cases) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(nk_each_swiglu_error_bound(scalar_t::dtype()));

    (extra_cases(backend, swiglu_fn, stats), ...);

    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<swiglu_case_t> const cases = swiglu_cases<scalar_t>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        swiglu_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_swiglu_case<scalar_t>(stats, backend, swiglu_fn, generator, test_case);
    }
    return stats;
}

/** SiLU's tail, where eˣ leaves F32 before the product does, at widths 1 through 67 and with the up
 *  factor as large as 2¹²⁰. SwiGLU must distinguish values just inside the F32 range from those
 *  rounding to infinity, and finite factors on the host must never raise FE_INVALID. A finite @c
 *  exact replaces the reference where F64 itself rounds the deciding term away. */
inline constexpr auto swiglu_f32_extremes = [](auto &backend, auto swiglu_fn, error_stats_t &stats) {
    double const largest = (std::numeric_limits<nk_f32_t>::max)();
    auto check_swiglu = [&](double gate_value, double up_value, nk_f32_t case_gate_scale, nk_f32_t case_output_scale,
                            std::size_t width, double exact = std::numeric_limits<double>::quiet_NaN()) {
        auto gate = make_vector<f32_t>(backend, width), up = make_vector<f32_t>(backend, width),
             y = make_vector<f32_t>(backend, width);
        for (std::size_t index = 0; index < width; index++)
            gate[index] = narrow<f32_t>(gate_value), up[index] = narrow<f32_t>(up_value);
        check_host_contract(backend, clear_invalid_flag);
        backend.call(swiglu_fn, gate.raw_values_data(), up.raw_values_data(), y.raw_values_data(), std::size_t(1),
                     width, width * sizeof(f32_t), width * sizeof(f32_t), width * sizeof(f32_t), case_gate_scale,
                     case_output_scale);
        if (!stats.expect_status(backend.synchronize())) return;
        check_host_contract(backend, [&] {
            if (std::isfinite(gate_value * up_value * case_gate_scale * case_output_scale))
                stats.expect_true(!raised_invalid_flag(), "SwiGLU raises FE_INVALID on finite factors");
        });
        using reference_t = reference_for<f32_t>;
        reference_t const z = reference_t(to_double(gate[0])) * reference_t(case_gate_scale);
        reference_t const product = silu_reference<reference_t>(z) * reference_t(to_double(up[0]));
        double const expected = !std::isnan(exact) ? exact
                                                   : to_double(reference_t(product * reference_t(case_output_scale)));
        bool held = true;
        for (std::size_t index = 0; index < width; index++)
            if (static_cast<nk_f32_t>(expected) == 0)
                held = held && to_double(y[index]) == 0 && std::signbit(to_double(y[index])) == std::signbit(expected);
            else
                held = held && to_double(y[index]) != 0 &&
                       bound_ratio(y[index], expected,
                                   stats.error_bound.relative * std::fabs(expected) +
                                       std::numeric_limits<nk_f32_t>::denorm_min()) <= 1;
        stats.expect_true(held, "SwiGLU misses its tail or its F32 boundary");
    };
    std::vector<double> tail {-89, -90, -104, -108, -87.33654, -103.97208, -149.999};
    for (double x = -160; x <= -80; x += 0.75) tail.push_back(x);
    for (std::size_t width = 1; width <= 67; width++)
        for (double const up_value : {1.0, 0x1p120}) check_swiglu(tail[width % tail.size()], up_value, 1, 1, width);
    for (double const x : tail)
        for (double const up_value : {1.0, 0x1p120}) check_swiglu(x, up_value, 1, 1, 17);
    check_swiglu(-100, largest, 1, 1, 17);
    check_swiglu(largest, 0.25, 2, 1, 17);
    check_swiglu(largest, 0, 2, 1, 17);
    check_swiglu(-largest, 0, 2, 1, 17);
    check_swiglu(-0x1p-127, 1, 0x1p127f, 1, 17);
    // The numerator is the overflow midpoint 2¹²⁸ − 2¹⁰³, which 1 + e⁻⁶⁴ pulls under; F64
    // rounds that denominator to 1
    check_swiglu(64, 0x1.fp52, 1, 0x1.08421p69f, 17, largest);
    check_swiglu(128, 0x1.fp51, 1, 0x1.08421p69f, 17, largest);
    check_swiglu(-0x1p-127, 1, std::numeric_limits<nk_f32_t>::infinity(), 1, 17);
    check_swiglu(0x1.06p127, 0x1.333334p0, 1, 0x1.a0e548p0f, 17);
    check_swiglu(0x1.000cp127, 1, 1, 0x1.ffe8p0f, 17);
    check_swiglu(2, largest / 2, 1, 0x1.22a556p0f, 17);
    check_swiglu(0x1.000002p-126, 1, 1, 0x1p-23f, 17);
    check_swiglu(-20, 0x1p125, 1, 194066064.0f, 17);
    for (double const gate_value : {-0x1p30, -1e8, -0.0}) check_swiglu(gate_value, 1, 1, 1, 17);
    check_swiglu(-0.0, 0x1p127, 1, 1, 17);
    check_swiglu(-0.0, 0x1p127, 1, 1.5f, 17);
    check_swiglu(0x1p-30, 1, 1, 0x1p-119f, 17);
    check_swiglu(1, 1, 1, 0x1p-128f, 17);
    check_swiglu(-largest, 1, 2, 1, 17);
    check_swiglu(-largest, 1, 1, 1, 17);
    check_swiglu(largest, 0.5, 1, 1, 17);
    check_swiglu(0x1p-100, 0x1p127, 0x1p-100f, 0x1p127f, 17);
    for (double const gate_value : {1.0, -1.0})
        check_swiglu(gate_value, 1, std::numeric_limits<nk_f32_t>::infinity(), 1, 17);
    check_swiglu(-0x1.06p127, 0x1.333334p0, 1, 0x1.a0e548p0f, 17);
    check_swiglu(0x1p-149, 0x1p127, 1, 1, 17);
    check_swiglu(0x1.8p-148, 0x1p127, 0.5f, 1, 17);
    check_swiglu(0x1.1p-100, 0x1p120, 0x1.1p-50f, 1, 17);
    check_swiglu(largest, 0x1.6p0, 1, 0x1.745d18p-1f, 17);
};

/** Gate and up rows of widths with and without a vector tail, as SwiGLU and as SiLU, a row at the
 *  limits of the type, then the special-values sweep over two rows, placed in SiLU's gate, or in
 *  SwiGLU's gate, up or output gradient rows, in turn. */
template <typename scalar_type_>
std::vector<swiglu_case_t> swiglu_gradients_cases() {
    std::vector<swiglu_case_t> cases;
    for (std::size_t const columns : {1, 7, 129, 1030})
        cases.push_back({swiglu_activation_t::swiglu_k, 37, columns}),
            cases.push_back({swiglu_activation_t::silu_k, 37, columns});
    cases.push_back({swiglu_activation_t::swiglu_k, 1, 37, swiglu_operand_t::gate_k, {}, swiglu_values_t::limits_k});
    constexpr swiglu_operand_t operands[] = {swiglu_operand_t::gate_k, swiglu_operand_t::gate_k, swiglu_operand_t::up_k,
                                             swiglu_operand_t::output_gradient_k};
    if constexpr (holds_special_values<scalar_type_>())
        for (special_case_t const &sweep : special_cases())
            cases.push_back({sweep.index % 4 ? swiglu_activation_t::swiglu_k : swiglu_activation_t::silu_k, 2,
                             special_width(sweep), operands[sweep.index % 4], sweep});
    return cases;
}

/** SwiGLU gradients over @p columns at extreme inputs, whose finite gradients must be given, beside
 *  NaNs, which must reach every gradient they feed, then zero and infinite gates. */
template <typename scalar_type_, typename backend_type_, typename kernel_type_>
void check_swiglu_gradients_limits(error_stats_t &stats, backend_type_ &backend, kernel_type_ kernel,
                                   std::size_t columns) {
    using scalar_t = scalar_type_;
    using reference_t = reference_for<scalar_t>;
    using gradient_t = typename scalar_t::gradient_t;
    using raw_t = typename gradient_t::raw_t;
    nk_f64_t const bound = nk_each_swiglu_gradients_error_bound(scalar_t::dtype());
    raw_t const gate_scale = 0.25f, output_scale = 2.0f;

    // Finite gradients of extreme inputs: z past where σ leaves F32, beside y and up whose products
    // overflow F32 when σ multiplies last, then a NaN in each input of the last three elements
    std::size_t const poisoned = columns - 3;
    double const up_magnitude = nk::min_of(0x1p120, to_double(nk::finite_max<scalar_t>()) / 2);
    auto gate = make_vector<scalar_t>(backend, columns), up = make_vector<scalar_t>(backend, columns);
    auto y_gradient = make_vector<gradient_t>(backend, columns),
         gate_gradient = make_vector<gradient_t>(backend, columns);
    auto up_gradient = make_vector<gradient_t>(backend, columns);
    for (std::size_t col = 0; col < columns; col++) {
        bool const falling = col % 2 == 0;
        double const z = (falling ? -1 : 1) * (100 + 100.0 * col / columns);
        gate[col] = narrow<scalar_t>(z / gate_scale);
        up[col] = narrow<scalar_t>(falling ? up_magnitude : 1);
        y_gradient[col] = 0x1p100f;
    }
    gate[poisoned] = scalar_t::quiet_nan(), up[poisoned + 1] = scalar_t::quiet_nan();
    y_gradient[poisoned + 2] = gradient_t::quiet_nan();
    backend.call(kernel, gate.raw_values_data(), up.raw_values_data(), y_gradient.raw_values_data(),
                 gate_gradient.raw_values_data(), up_gradient.raw_values_data(), std::size_t(1), columns,
                 columns * sizeof(scalar_t), columns * sizeof(scalar_t), columns * sizeof(gradient_t),
                 columns * sizeof(gradient_t), columns * sizeof(gradient_t), gate_scale, output_scale);
    if (!stats.expect_status(backend.synchronize())) return;
    for (std::size_t col = 0; col < poisoned; col++) {
        double const z = to_double(gate[col]) * gate_scale;
        double const scaled_gradient = to_double(y_gradient[col]) * output_scale;
        double const gate_factor = scaled_gradient * to_double(up[col]) * gate_scale;
        double const expected_gate = to_double(
            reference_t(reference_t(gate_factor) * silu_slope_reference(reference_t(z))));
        double const expected_up = to_double(
            reference_t(reference_t(scaled_gradient) * silu_reference(reference_t(z))));
        // Results below F32's normal range only have to round there
        stats.accumulate_bounded(
            gate_gradient[col], expected_gate,
            bound * std::fabs(gate_factor) * silu_slope_magnitude(z) + (std::numeric_limits<nk_f32_t>::min)());
        stats.accumulate_bounded(up_gradient[col], expected_up,
                                 bound * std::fabs(expected_up) + (std::numeric_limits<nk_f32_t>::min)());
    }
    stats.expect_true(std::isnan(to_double(gate_gradient[poisoned])) && std::isnan(to_double(up_gradient[poisoned])) &&
                          std::isnan(to_double(gate_gradient[poisoned + 1])) &&
                          std::isnan(to_double(gate_gradient[poisoned + 2])) &&
                          std::isnan(to_double(up_gradient[poisoned + 2])),
                      "a NaN input leaves a number in a gradient it reaches");

    // A zero gate whose gradient only underflows if t is formed first, then the two infinite gates,
    // whose silu′ tends to 1 and to −0, and a finite gate beside them
    raw_t const tiny_output_scale = 0x1p-80f;
    gate[0] = narrow<scalar_t>(0.0), gate[1] = scalar_t::positive_infinity(), gate[2] = scalar_t::negative_infinity();
    gate[3] = narrow<scalar_t>(1.5), up[0] = narrow<scalar_t>(up_magnitude),
    up[1] = up[2] = up[3] = narrow<scalar_t>(1);
    y_gradient[0] = 0x1p-50f, y_gradient[1] = y_gradient[2] = y_gradient[3] = 1;
    backend.call(kernel, gate.raw_values_data(), up.raw_values_data(), y_gradient.raw_values_data(),
                 gate_gradient.raw_values_data(), up_gradient.raw_values_data(), std::size_t(1), std::size_t(4),
                 columns * sizeof(scalar_t), columns * sizeof(scalar_t), columns * sizeof(gradient_t),
                 columns * sizeof(gradient_t), columns * sizeof(gradient_t), 1.0f, tiny_output_scale);
    if (!stats.expect_status(backend.synchronize())) return;
    double const zero_gate_gradient = 0x1p-50 * 0x1p-80 * up_magnitude * 0.5;
    stats.accumulate_bounded(gate_gradient[0], zero_gate_gradient, bound * zero_gate_gradient);
    double const infinity = std::numeric_limits<double>::infinity();
    stats.accumulate_bounded(up_gradient[0], 0.0, 0);
    stats.accumulate_bounded(gate_gradient[1], 0x1p-80, 0);
    stats.accumulate_bounded(up_gradient[1], infinity, 0);
    reference_t const negative_infinity(-infinity);
    stats.expect_signed_zero(gate_gradient[2], to_double(silu_slope_reference(negative_infinity)),
                             "a −∞ gate's gradient is not −0");
    stats.expect_signed_zero(up_gradient[2], to_double(silu_reference(negative_infinity)),
                             "a −∞ gate's up gradient is not −0");
    double const finite_z = to_double(gate[3]);
    stats.accumulate_bounded(gate_gradient[3], 0x1p-80 * to_double(silu_slope_reference(reference_t(finite_z))),
                             bound * 0x1p-80 * (1 + std::fabs(finite_z)));
}

/** One @c test_swiglu_gradients case against @c silu_slope_reference and @c silu_reference, with
 *  gate and up rows fused as in @c check_swiglu_case. Gates span z from −10 to 10, through the
 *  root of 1 + z × (1 − σ) near z ≈ −1.28, where the bound follows the magnitudes of the gate
 *  gradient's terms rather than the gradient itself. */
template <typename scalar_type_, typename backend_type_, typename kernel_type_>
void check_swiglu_gradients_case(error_stats_t &stats, backend_type_ &backend, kernel_type_ kernel,
                                 split_mix_generator_t &generator, swiglu_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using reference_t = reference_for<scalar_t>;
    if (test_case.values == swiglu_values_t::limits_k)
        return check_swiglu_gradients_limits<scalar_t>(stats, backend, kernel, test_case.columns);
    using gradient_t = typename scalar_t::gradient_t;
    using raw_t = typename gradient_t::raw_t;
    std::uniform_real_distribution<double> gate_distribution(-40, 40), up_distribution(-2, 2);
    std::uniform_real_distribution<raw_t> gradient_distribution(-1, 1);
    nk_f64_t const bound = nk_each_swiglu_gradients_error_bound(scalar_t::dtype());
    raw_t const gate_scale = 0.25f, output_scale = 2.0f;
    std::optional<special_case_t> const &special = test_case.special;
    bool const gated = test_case.activation == swiglu_activation_t::swiglu_k;
    std::size_t const rows = test_case.rows, columns = test_case.columns;
    std::size_t const stride = 2 * columns + 3, gradient_stride = columns + 5;
    auto gate_storage = make_vector<scalar_t>(backend, (rows + 1) * stride),
         up_storage = make_vector<scalar_t>(backend, (rows + 1) * stride);
    auto y_gradient_storage = make_vector<gradient_t>(backend, (rows + 1) * gradient_stride);
    auto gate_gradient_storage = make_vector<gradient_t>(backend, rows * gradient_stride),
         up_gradient_storage = make_vector<gradient_t>(backend, rows * gradient_stride);
    auto const gate = strided_matrix(gate_storage.data(), rows, columns, stride);
    auto const up = strided_matrix(special ? up_storage.data() : gate_storage.data() + columns, rows, columns, stride);
    auto const y_gradient = strided_matrix(y_gradient_storage.data(), rows, columns, gradient_stride);
    auto const gate_gradient = strided_matrix(gate_gradient_storage.data(), rows, columns, gradient_stride),
               up_gradient = strided_matrix(up_gradient_storage.data(), rows, columns, gradient_stride);
    for (std::size_t index = 0; index < gate.size(); ++index) {
        gate[index] = narrow<scalar_t>(gate_distribution(generator));
        up[index] = narrow<scalar_t>(up_distribution(generator));
        y_gradient[index] = gradient_distribution(generator);
    }
    if (special &&
        !(test_case.operand == swiglu_operand_t::output_gradient_k
              ? place_special(*special, y_gradient_storage, rows, columns, gradient_stride)
              : place_special(*special, test_case.operand == swiglu_operand_t::up_k ? up_storage : gate_storage, rows,
                              columns, stride)))
        return;
    nk::matrix_span<scalar_t> const operand = gated ? up : nk::matrix_span<scalar_t> {};
    backend.call(kernel, gate.raw_values_data(), operand.raw_values_data(), y_gradient.raw_values_data(),
                 gate_gradient.raw_values_data(), gated ? up_gradient.raw_values_data() : nullptr, rows, columns,
                 gate.stride_bytes(0), operand.stride_bytes(0), y_gradient.stride_bytes(0),
                 gate_gradient.stride_bytes(0), up_gradient.stride_bytes(0), gate_scale, output_scale);
    if (!stats.expect_status(backend.synchronize())) return;
    for (std::size_t index = 0; index < gate.size(); ++index) {
        double const z = to_double(gate[index]) * gate_scale;
        double const scaled_gradient = to_double(y_gradient[index]) * output_scale;
        double const gate_factor = scaled_gradient * (gated ? to_double(up[index]) : 1) * gate_scale;
        double const expected_gate = to_double(
            reference_t(reference_t(gate_factor) * silu_slope_reference(reference_t(z))));
        double const expected_up = to_double(
            reference_t(reference_t(scaled_gradient) * silu_reference(reference_t(z))));
        double const gate_bound = bound * std::fabs(gate_factor) * silu_slope_magnitude(z);
        double const up_bound = bound * std::fabs(expected_up);
        if (!special) {
            stats.accumulate_bounded(gate_gradient[index], expected_gate, gate_bound);
            if (gated) stats.accumulate_bounded(up_gradient[index], expected_up, up_bound);
        }
        else if (!special_value_holds(gate_gradient[index], expected_gate, gate_bound + 0x1p-126)) {
            report_special_failure(gated ? "SwiGLU gate gradient" : "SiLU gradient", *special, index,
                                   to_double(gate_gradient[index]), expected_gate);
            return;
        }
        else if (gated && !special_value_holds(up_gradient[index], expected_up, up_bound + 0x1p-126)) {
            report_special_failure("SwiGLU up gradient", *special, index, to_double(up_gradient[index]), expected_up);
            return;
        }
    }
}

/** SwiGLU gradients over @c swiglu_gradients_cases through @c check_swiglu_gradients_case. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename kernel_type_>
error_stats_t test_swiglu_gradients(kernel_type_ kernel) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);

    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<swiglu_case_t> const cases = swiglu_gradients_cases<scalar_t>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        swiglu_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_swiglu_gradients_case<scalar_t>(stats, backend, kernel, generator, test_case);
    }
    return stats;
}

/** Which gradients an RMSNorm gradients case asks for. */
enum class rmsnorm_gradients_t { inputs_k, inputs_and_gains_k };

/** The values an RMSNorm gradients case reads. */
enum class rmsnorm_values_t {

    /** Inputs in [−3, 3], output gradients in [−1, 1] and gains in [0.5, 1.5]. */
    random_k,

    /** Inputs near 2¹⁰⁰ and output gradients near 2¹²⁰, whose sums overflow F32 while the
     *  gradients stay finite, and a NaN in the second row, which poisons that row and every gain
     *  gradient but leaves the first row finite. */
    overflowing_k,

    /** Single vectors at ε = 0 whose γ × dy overflows F32 or whose squares vanish, and gain
     *  gradients whose overflowing terms cancel, beside a NaN column. */
    limits_k,
};

inline std::string_view format_as(rmsnorm_gradients_t gradients) noexcept {
    return gradients == rmsnorm_gradients_t::inputs_k ? "inputs" : "inputs and gains";
}

inline std::string_view format_as(rmsnorm_values_t values) noexcept {
    constexpr std::string_view names[] = {"random", "overflowing", "limits"};
    return names[static_cast<std::size_t>(values)];
}

/** One RMSNorm gradients case over @b [rows,groups×columns] inputs: learned γ for a single group,
 *  unit gains for several. */
struct rmsnorm_gradients_case_t {

    /** Rows of the inputs and gradients. */
    std::size_t rows;

    /** Vectors per row. */
    std::size_t groups;

    /** Values per vector. */
    std::size_t columns;

    /** The gradients the kernel writes. */
    rmsnorm_gradients_t gradients;

    /** The values of the inputs and output gradients. */
    rmsnorm_values_t values = rmsnorm_values_t::random_k;

    /** The operand the sweep case is placed in. */
    rmsnorm_operand_t operand = rmsnorm_operand_t::input_k;

    /** The special-values sweep case, if any. */
    std::optional<special_case_t> special {};
};

/** The row a failed RMSNorm gradients case prints, like "33×3×257, inputs and gains, random". */
inline std::string format_as(rmsnorm_gradients_case_t const &test_case) {
    std::string row = fmt::format("{}×{}×{}, {}, {}", test_case.rows, test_case.groups, test_case.columns,
                                  test_case.gradients, test_case.values);
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}, {}", test_case.operand, *test_case.special);
    return row;
}

/** A pre-norm and a QK-norm whose 33rd row leaves a partial block, at widths with and without a
 *  vector tail, a row whose sums overflow F32 beside a poisoned one, the limits within the bound of
 *  a 99-wide vector, then the special-values sweep over two rows, placed in the inputs, gains or
 *  output gradients in turn. */
template <typename scalar_type_>
std::vector<rmsnorm_gradients_case_t> rmsnorm_gradients_cases() {
    rmsnorm_gradients_t const inputs = rmsnorm_gradients_t::inputs_k, both = rmsnorm_gradients_t::inputs_and_gains_k;
    std::vector<rmsnorm_gradients_case_t> cases {
        {33, 1, 99, both},
        {33, 3, 257, both},
        {33, 8, 128, inputs},
        {33, 1, 2048, both},
        {33, 2, 5, both},
        {2, 1, 99, both, rmsnorm_values_t::overflowing_k},
        {1, 1, 99, both, rmsnorm_values_t::limits_k},
    };
    constexpr rmsnorm_operand_t operands[] = {rmsnorm_operand_t::input_k, rmsnorm_operand_t::gain_k,
                                              rmsnorm_operand_t::output_gradient_k};
    if constexpr (holds_special_values<scalar_type_>())
        for (special_case_t const &sweep : special_cases())
            cases.push_back(
                {2, 1, special_width(sweep), both, rmsnorm_values_t::random_k, operands[sweep.index % 3], sweep});
    return cases;
}

/** Holds RMSNorm gradients @p observed to @p expected within @p factor of each one's magnitude, or
 *  under sweep case @p special to its special-values contract up to the first element that breaks
 *  it, which @p operation and its @p offset name. */
template <typename scalar_type_>
void check_rmsnorm_gradients(error_stats_t &stats, char const *operation,
                             nk::vector_view<typename scalar_type_::gradient_t> observed,
                             std::span<tracked<reference_for<scalar_type_>> const> expected, double factor,
                             std::optional<special_case_t> const &special, std::size_t offset) {
    for (std::size_t col = 0; col < observed.size(); col++) {
        double const tolerance = factor * expected[col].magnitude;
        if (!special) stats.accumulate_bounded(observed[col], expected[col].value, tolerance);
        else if (!special_value_holds(observed[col], to_double(expected[col].value), tolerance)) {
            report_special_failure(operation, *special, offset + col, to_double(observed[col]),
                                   to_double(expected[col].value));
            return;
        }
    }
}

/** RMSNorm gradients of single vectors at ε = 0, and gain gradients whose overflowing terms cancel,
 *  all within the bound of a vector of @p bound_columns. */
template <typename scalar_type_, typename backend_type_, typename kernel_type_>
void check_rmsnorm_gradients_limits(error_stats_t &stats, backend_type_ &backend, kernel_type_ kernel,
                                    std::size_t bound_columns) {
    using scalar_t = scalar_type_;
    using gradient_t = typename scalar_t::gradient_t;
    using raw_t = typename gradient_t::raw_t;
    using value_t = tracked<reference_for<scalar_t>>;
    double const bound = nk_each_rmsnorm_gradients_error_bound(scalar_t::dtype(), bound_columns);

    auto const run = [&](nk::matrix_view<scalar_t> x, nk::vector_view<gradient_t> gamma,
                         nk::matrix_view<gradient_t> y_gradient, nk::matrix_span<gradient_t> x_gradient,
                         nk::vector_span<gradient_t> gamma_gradient, std::size_t columns, raw_t eps) {
        std::size_t const groups = x.extent(1) / columns;
        backend.call(kernel, x.raw_values_data(), gamma.raw_values_data(), y_gradient.raw_values_data(),
                     x_gradient.raw_values_data(), gamma_gradient.raw_values_data(), x.extent(0), groups, columns,
                     x.stride_bytes(0), y_gradient.stride_bytes(0), x_gradient.stride_bytes(0), eps);
        return stats.expect_status(backend.synchronize());
    };

    // At ε = 0, γ × dy can overflow F32 despite a finite result, and squares can vanish.
    auto const check_vector = [&]<std::size_t width_>(double const(&values)[width_], raw_t const(&gains)[width_],
                                                      raw_t const(&gradients)[width_]) {
        constexpr std::size_t width = width_;
        auto vector_x = make_vector<scalar_t>(backend, width);
        auto vector_gamma = make_vector<gradient_t>(backend, width),
             vector_y_gradient = make_vector<gradient_t>(backend, width);
        auto vector_x_gradient = make_vector<gradient_t>(backend, width);
        auto vector_gamma_gradient = make_vector<gradient_t>(backend, width);
        for (std::size_t col = 0; col < width; col++) {
            vector_x[col] = narrow<scalar_t>(values[col]);
            vector_gamma[col] = gains[col];
            vector_y_gradient[col] = gradients[col];
        }
        if (!run({vector_x.data(), 1, width}, vector_gamma.view(), {vector_y_gradient.data(), 1, width},
                 {vector_x_gradient.data(), 1, width}, vector_gamma_gradient.span(), width, 0))
            return;
        std::vector<value_t> expected(width);
        rmsnorm_gradients_reference(vector_x.view(), vector_gamma.view(), vector_y_gradient.view(), expected, {}, 0.0);
        check_rmsnorm_gradients<scalar_t>(stats, "RMSNorm input gradient", vector_x_gradient.view(), expected, bound,
                                          std::nullopt, 0);
    };
    double const large_input = nk::min_of(0x1p50, to_double(nk::finite_max<scalar_t>()) / 4);
    double const tiny_input = to_double(narrow<scalar_t>(0x1p-75)) ? 0x1p-74 : 0x1p-14;
    check_vector({0.0, large_input}, {0x1p80f, 1.0f}, {0x1p60f, 0.0f});
    check_vector({tiny_input, tiny_input / 2}, {1.0f, 1.0f}, {1.0f, 1.0f});
    // A product that only F64 keeps finite through its own cancellation, and a γ × dy that F32
    // flushes before a large s scales it back up; F16 can't hold either input
    if (to_double(narrow<scalar_t>(41 * 0x1p-85))) {
        check_vector({41 * 0x1p-85}, {1.0f}, {1.125f * 0x1p89f});
        check_vector({0x1p-70, 0.0}, {1.0f, 0x1p-80f}, {0.0f, 0x1p-70f});
    }

    // Two +2¹²⁷ terms overflow before the two −2¹²⁷ terms cancel them, even beside a NaN column.
    constexpr std::size_t cancelling_rows = 4;
    constexpr raw_t magnitude = 0x1p127f;
    raw_t const nan = gradient_t::quiet_nan().raw();
    double const tolerance = (bound + cancelling_rows * nk_accumulation_error_bound(gradient_t::dtype())) *
                             cancelling_rows * magnitude;
    auto const check_cancellation = [&]<std::size_t width_>(raw_t const(&terms)[width_],
                                                            raw_t const(&expected)[width_]) {
        auto ones = make_vector<scalar_t>(backend, cancelling_rows * width_);
        auto unit_gamma = make_vector<gradient_t>(backend, width_);
        auto cancelling_gradient = make_vector<gradient_t>(backend, cancelling_rows * width_);
        auto cancelling_x_gradient = make_vector<gradient_t>(backend, cancelling_rows * width_);
        auto cancelling_gamma_gradient = make_vector<gradient_t>(backend, width_);
        for (auto &one : ones) one = narrow<scalar_t>(1.0);
        for (auto &gain : unit_gamma) gain = 1.0f;
        nk::matrix_span<gradient_t> const gradients {cancelling_gradient.data(), cancelling_rows, width_};
        for (std::size_t row = 0; row < cancelling_rows; ++row)
            for (std::size_t col = 0; col < width_; ++col)
                gradients.operator[](row, col) = row < cancelling_rows / 2 ? terms[col] : -terms[col];
        if (!run({ones.data(), cancelling_rows, width_}, unit_gamma.view(), gradients,
                 {cancelling_x_gradient.data(), cancelling_rows, width_}, cancelling_gamma_gradient.span(), width_, 0))
            return;
        for (std::size_t col = 0; col < width_; ++col)
            stats.accumulate_bounded(cancelling_gamma_gradient[col], expected[col], tolerance);
    };
    check_cancellation({magnitude}, {0});
    check_cancellation({nan, magnitude}, {nan, 0});
}

/** One @c test_rmsnorm_gradients case against @c rmsnorm_gradients_reference: the input gradient
 *  within the bound on the magnitudes of its two terms, the gain gradient, which must overwrite its
 *  buffer, within the bound on its summands with one extra gradient rounding per vector. */
template <typename scalar_type_, typename backend_type_, typename kernel_type_>
void check_rmsnorm_gradients_case(error_stats_t &stats, backend_type_ &backend, kernel_type_ kernel,
                                  split_mix_generator_t &generator, rmsnorm_gradients_case_t const &test_case) {
    using scalar_t = scalar_type_;
    if (test_case.values == rmsnorm_values_t::limits_k)
        return check_rmsnorm_gradients_limits<scalar_t>(stats, backend, kernel, test_case.columns);
    using gradient_t = typename scalar_t::gradient_t;
    using raw_t = typename gradient_t::raw_t;
    using value_t = tracked<reference_for<scalar_t>>;
    std::uniform_real_distribution<double> input_distribution(-3, 3);
    std::uniform_real_distribution<raw_t> gradient_distribution(-1, 1), gain_distribution(0.5f, 1.5f);
    raw_t const epsilon = 1e-6f;
    std::optional<special_case_t> const &special = test_case.special;
    bool const overflowing = test_case.values == rmsnorm_values_t::overflowing_k;
    std::size_t const rows = test_case.rows, groups = test_case.groups, columns = test_case.columns;
    std::size_t const width = groups * columns, stride = width + 16, gradient_stride = width + 8;
    double const x_scale = overflowing ? nk::min_of(0x1p100, to_double(nk::finite_max<scalar_t>()) / 4) : 1;
    raw_t const y_gradient_scale = overflowing ? 0x1p120f : 1;
    auto x_storage = make_vector<scalar_t>(backend, (rows + 1) * stride);
    auto y_gradient_storage = make_vector<gradient_t>(backend, (rows + 1) * gradient_stride);
    auto x_gradient_storage = make_vector<gradient_t>(backend, rows * gradient_stride);
    auto gamma = make_vector<gradient_t>(backend, 2 * stride),
         gamma_gradient = make_vector<gradient_t>(backend, columns);
    for (auto &value : x_storage) value = narrow<scalar_t>(x_scale * input_distribution(generator));
    for (auto &value : y_gradient_storage) value = y_gradient_scale * gradient_distribution(generator);
    for (auto &gain : gamma) gain = gain_distribution(generator);
    for (auto &gain : gamma_gradient) gain = 1e30f;
    auto const x = strided_matrix(x_storage.data(), rows, width, stride);
    auto const y_gradient = strided_matrix(y_gradient_storage.data(), rows, width, gradient_stride);
    auto const x_gradient = strided_matrix(x_gradient_storage.data(), rows, width, gradient_stride);
    if (overflowing) x.operator[](1, 7) = scalar_t::quiet_nan();
    if (special && !(test_case.operand == rmsnorm_operand_t::gain_k ? place_special(*special, gamma, 1, columns, stride)
                     : test_case.operand == rmsnorm_operand_t::output_gradient_k
                         ? place_special(*special, y_gradient_storage, rows, columns, gradient_stride)
                         : place_special(*special, x_storage, rows, columns, stride)))
        return;
    nk::vector_view<gradient_t> const gains = groups == 1 ? nk::vector_view<gradient_t> {gamma.data(), columns}
                                                          : nk::vector_view<gradient_t> {};
    nk::vector_span<gradient_t> const gain_gradients = test_case.gradients == rmsnorm_gradients_t::inputs_and_gains_k
                                                           ? gamma_gradient.span()
                                                           : nk::vector_span<gradient_t> {};
    backend.call(kernel, x.raw_values_data(), gains.raw_values_data(), y_gradient.raw_values_data(),
                 x_gradient.raw_values_data(), gain_gradients.raw_values_data(), rows, groups, columns,
                 x.stride_bytes(0), y_gradient.stride_bytes(0), x_gradient.stride_bytes(0), epsilon);
    if (!stats.expect_status(backend.synchronize())) return;

    double const bound = nk_each_rmsnorm_gradients_error_bound(scalar_t::dtype(), columns);
    double const gain_bound = bound + rows * groups * nk_accumulation_error_bound(gradient_t::dtype());
    std::vector<value_t> expected_inputs(columns), expected_gains(gain_gradients.size());
    for (std::size_t row = 0; row < rows; row++)
        for (std::size_t first = 0; first < width; first += columns) {
            nk::range_t const channels(first, first + columns);
            rmsnorm_gradients_reference<scalar_t>(x.operator[](row, channels, nk::slice).as_vector(), gains,
                                                  y_gradient.operator[](row, channels, nk::slice).as_vector(),
                                                  expected_inputs, expected_gains, epsilon);
            check_rmsnorm_gradients<scalar_t>(stats, "RMSNorm input gradient",
                                              x_gradient.operator[](row, channels, nk::slice).as_vector(),
                                              expected_inputs, bound, special, row * width + first);
        }
    if (gain_gradients)
        check_rmsnorm_gradients<scalar_t>(stats, "RMSNorm gain gradient", gain_gradients, expected_gains, gain_bound,
                                          special, 0);
}

/** RMSNorm gradients of @p scalar_type_ rows over @c rmsnorm_gradients_cases through
 *  @c check_rmsnorm_gradients_case. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename kernel_type_>
error_stats_t test_rmsnorm_gradients(kernel_type_ kernel) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);

    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<rmsnorm_gradients_case_t> const cases = rmsnorm_gradients_cases<scalar_t>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        rmsnorm_gradients_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_rmsnorm_gradients_case<scalar_t>(stats, backend, kernel, generator, test_case);
    }
    return stats;
}

/** The rows a cross-entropy case reads. */
enum class crossentropy_rows_t {

    /** Twelve rows of random logits: ordinary ones beside an ignored target, a row of −∞, a NaN,
     *  a half-masked row, logits up to 2¹⁰³ apart, a tie at 2¹⁰⁰, an ignored NaN, and a +∞ beside
     *  a target that stays finite. */
    mixed_k,

    /** Fixed rows at the limits: a target with a 2⁻²⁹ complement, tied logits at an infinite
     *  scale, +∞ at the target, then single rows whose weights fall below F32's range. */
    limits_k,
};

/** One cross-entropy case over rows of @c classes logits. */
struct crossentropy_case_t {

    /** Logits per row. */
    std::size_t classes;

    /** The special-values sweep case placed in the first row or the ignored second one, if any. */
    std::optional<special_case_t> special {};

    /** The rows the case reads. */
    crossentropy_rows_t rows = crossentropy_rows_t::mixed_k;
};

/** The row a failed cross-entropy case prints, like "257 classes", "19 classes, limits" or "64
 *  classes, sweep ...". */
inline std::string format_as(crossentropy_case_t const &test_case) {
    std::string row = fmt::format("{} classes", test_case.classes);
    if (test_case.rows == crossentropy_rows_t::limits_k) row += ", limits";
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}", *test_case.special);
    return row;
}

/** Class counts with and without a vector tail, a chunk tail and several chunks, the limits over 19
 *  classes, spanning every tier's main loop and tail, then the special-values sweep in the logits
 *  of the first row and of the ignored second one. */
template <typename scalar_type_>
std::vector<crossentropy_case_t> crossentropy_cases() {
    std::vector<crossentropy_case_t> cases {{1}, {10}, {257}, {4099}, {19, {}, crossentropy_rows_t::limits_k}};
    if constexpr (holds_special_values<scalar_type_>())
        for (special_case_t const &sweep : special_cases()) cases.push_back({special_width(sweep), sweep});
    return cases;
}

/** Cross-entropy of fixed rows: a target with a 2⁻²⁹ complement, tied logits at an infinite scale
 *  and +∞ at the target. Then single rows of @p wide classes, whose weights fall below F32's
 *  range, still reach their scale. */
template <typename scalar_type_, typename backend_type_, typename kernel_type_>
void check_crossentropy_limits(error_stats_t &stats, backend_type_ &backend, kernel_type_ kernel, std::size_t wide) {
    using scalar_t = scalar_type_;
    using gradient_t = typename scalar_t::gradient_t;
    using raw_t = typename gradient_t::raw_t;

    // A target with a 2⁻²⁹ complement, tied logits at an infinite scale, and +∞ at the target
    auto edge_storage = make_vector<scalar_t>(backend, 6);
    nk::matrix_span<scalar_t> const edge_logits {edge_storage.data(), 3, 2};
    auto edge_gradient_storage = make_vector<gradient_t>(backend, 6);
    nk::matrix_span<gradient_t> const edge_gradient {edge_gradient_storage.data(), 3, 2};
    auto edge_targets = make_vector<u32_t>(backend, 3);
    auto edge_losses = make_vector<f32_t>(backend, 3), edge_log_sum_exp = make_vector<f32_t>(backend, 3);
    edge_logits.operator[](0, 0) = narrow<scalar_t>(0.0), edge_logits.operator[](0, 1) = narrow<scalar_t>(-20.0);
    edge_logits.operator[](1, 0) = edge_logits.operator[](1, 1) = narrow<scalar_t>(1.0);
    edge_logits.operator[](2, 0) = scalar_t::positive_infinity(), edge_logits.operator[](2, 1) = narrow<scalar_t>(0.0);
    nk_u32_t *edge_target_values = edge_targets.raw_values_data();
    for (std::size_t row = 0; row < 3; row++) edge_target_values[row] = 0;
    for (float const scale : {1.0f, std::numeric_limits<float>::infinity()}) {
        backend.call(kernel, edge_logits.raw_values_data(), edge_targets.raw_values_data(),
                     edge_losses.raw_values_data(), edge_log_sum_exp.raw_values_data(), edge_gradient.raw_values_data(),
                     std::size_t(3), std::size_t(2), 2 * sizeof(scalar_t), 2 * sizeof(gradient_t), scale);
        if (!stats.expect_status(backend.synchronize())) return;
        if (scale == 1.0f) {
            double const complement = std::exp(-20.0) / (1 + std::exp(-20.0));
            stats.accumulate_bounded(edge_gradient.operator[](0, 0), -complement,
                                     nk_each_crossentropy_error_bound(2) * 2 * complement);
            stats.expect_true(to_double(edge_log_sum_exp[2]) == std::numeric_limits<double>::infinity() &&
                                  std::isnan(to_double(edge_losses[2])),
                              "a +∞ target logit leaves a finite log-sum-exp or a number for its loss");
        }
        else
            stats.expect_true(to_double(edge_gradient.operator[](1, 0)) == -std::numeric_limits<double>::infinity() &&
                                  to_double(edge_gradient.operator[](1, 1)) == std::numeric_limits<double>::infinity(),
                              "tied logits at an infinite scale miss their infinite gradients");
    }

    // Weights below F32's range still reach their scale and the target's complement, over a width
    // spanning every tier's main loop and tail, also in place over F32 logits and under a subnormal
    // scale, and a zero scale raises no FE_INVALID on the host; an infinite scale saturates every
    // present class, even one whose exponent overflows, and gives NaN for the absent ones
    double const infinity = std::numeric_limits<double>::infinity(), largest = to_double(nk::finite_max<scalar_t>());
    auto logits = make_vector<scalar_t>(backend, wide);
    auto gradient = make_vector<gradient_t>(backend, wide);
    auto losses = make_vector<f32_t>(backend, 1);
    auto targets = make_vector<u32_t>(backend, 1);
    targets[0] = u32_t(0);
    auto check_row = [&](nk::vector_span<gradient_t> outputs, double first, double second, double rest,
                         raw_t row_scale) {
        std::vector<double> inputs(wide);
        for (std::size_t col = 0; col < wide; col++) {
            logits[col] = narrow<scalar_t>(col == 0 ? first : col == 1 ? second : rest);
            inputs[col] = to_double(logits[col]);
        }
        check_host_contract(backend, clear_invalid_flag);
        backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses.raw_values_data(), nullptr,
                     outputs.raw_values_data(), std::size_t(1), wide, wide * sizeof(scalar_t),
                     wide * sizeof(gradient_t), row_scale);
        if (!stats.expect_status(backend.synchronize())) return;
        check_host_contract(backend, [&] {
            if (std::isfinite(row_scale)) stats.expect_true(!raised_invalid_flag(), "cross-entropy raises FE_INVALID");
        });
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
            double const result = to_double(outputs[col]);
            double const reference = std::isinf(row_scale)
                                         ? (col ? (logit != -infinity ? row_scale : std::nan(""))
                                                : (present ? -row_scale : std::nan("")))
                                         : (col ? std::exp(logit - maximum) / sum : -others / sum) * row_scale;
            held = held && (result != 0 || static_cast<raw_t>(reference) == 0) &&
                   bound_ratio(outputs[col], reference, bound * std::fabs(reference) + 0x1p-149) <= 1;
        }
        stats.expect_true(held, "a weight below F32's range vanished before its scale");
    };
    for (raw_t const huge_scale : {0x1p120f, std::numeric_limits<raw_t>::infinity()})
        check_row(gradient.span(), 0, -110, -110, huge_scale);
    check_row(gradient.span(), 0, -largest, -infinity, std::numeric_limits<raw_t>::infinity());
    check_row(gradient.span(), largest * 0.5, -largest * 0.5, -infinity, std::numeric_limits<raw_t>::infinity());
    check_row(gradient.span(), 0, -104, -104, 1);
    check_row(gradient.span(), 0, -103, -103, 0.5f);
    check_row(gradient.span(), 0, -1, -infinity, 0x1p-148f);
    check_row(gradient.span(), 0, 0x1p-30, -infinity, 0x1p-149f);
    check_row(gradient.span(), -largest, -largest, -largest, 0);
    if constexpr (std::is_same_v<scalar_t, gradient_t>) {
        check_row(logits.span(), 0, -100, -infinity, 1);
        check_row(logits.span(), 0, -104, -104, 1);
    }
}

/** One @c test_crossentropy case against @c crossentropy_reference. The loss is formed as
 *  (maximum − target) + log Σ, as it must be for the tied row, and a second call without the
 *  gradient and the log-sum-exp must give losses within the same bound. A sweep case holds the
 *  special-values contract instead, its first row's target rotating with the sweep. */
template <typename scalar_type_, typename backend_type_, typename kernel_type_>
void check_crossentropy_case(error_stats_t &stats, backend_type_ &backend, kernel_type_ kernel,
                             split_mix_generator_t &generator, crossentropy_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using reference_t = reference_for<scalar_t>;
    if (test_case.rows == crossentropy_rows_t::limits_k)
        return check_crossentropy_limits<scalar_t>(stats, backend, kernel, test_case.classes);
    using gradient_t = typename scalar_t::gradient_t;
    using raw_t = typename gradient_t::raw_t;
    std::uniform_real_distribution<double> logit_distribution(-8, 8);
    std::size_t const rows = 12, ignored_row = 1, empty_row = 2, poisoned_row = 3, masked_row = 4, extreme_row = 5;
    std::size_t const tied_row = 9, ignored_poisoned_row = 10, infinite_row = 11;
    double const extreme_scale = nk::min_of(0x1p100, to_double(nk::finite_max<scalar_t>()) / 16);
    raw_t const gradient_scale = 1.0f / rows;
    double const negligible = 0x1p-100 * gradient_scale;
    std::optional<special_case_t> const &special = test_case.special;
    std::size_t const classes = test_case.classes, logits_values = classes + 3, gradient_values = classes + 5;
    nk_f64_t const bound = nk_each_crossentropy_error_bound(classes);
    std::vector<reference_t> expected_gradient(classes);
    auto logits_storage = make_vector<scalar_t>(backend, rows * logits_values);
    auto const logits = strided_matrix(logits_storage.data(), rows, classes, logits_values);
    auto gradient_storage = make_vector<gradient_t>(backend, rows * gradient_values);
    auto const gradient = strided_matrix(gradient_storage.data(), rows, classes, gradient_values);
    auto targets = make_vector<u32_t>(backend, rows);
    auto losses = make_vector<f32_t>(backend, rows), losses_alone = make_vector<f32_t>(backend, rows);
    auto log_sum_exp = make_vector<f32_t>(backend, rows);
    nk_u32_t *target_values = targets.raw_values_data();
    for (std::size_t row = 0; row < rows; row++) {
        bool const ignored = row == ignored_row || row == ignored_poisoned_row;
        std::size_t const target = special ? special->index / 2 % classes : generator() % classes;
        target_values[row] = static_cast<nk_u32_t>(ignored ? classes : target);
        for (std::size_t col = 0; col < classes; col++) {
            bool const masked = row == empty_row || (row == masked_row && col % 2 && col != target_values[row]);
            double const scale = row == extreme_row ? extreme_scale : 1;
            logits.operator[](row, col) = masked            ? scalar_t::negative_infinity()
                                          : row == tied_row ? narrow<scalar_t>(0x1p100)
                                                            : narrow<scalar_t>(scale * logit_distribution(generator));
        }
    }
    logits.operator[](poisoned_row, classes / 2) = scalar_t::quiet_nan();
    logits.operator[](ignored_poisoned_row, classes / 2) = scalar_t::quiet_nan();
    // A single class has no logit beside the target, so that row stays ordinary
    if (classes > 1)
        logits.operator[](infinite_row, (target_values[infinite_row] + 1) % classes) = scalar_t::positive_infinity();
    if (special && !place_special(*special, logits_storage, 1, classes, logits_values)) return;

    backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses.raw_values_data(),
                 log_sum_exp.raw_values_data(), gradient.raw_values_data(), rows, classes, logits.stride_bytes(0),
                 gradient.stride_bytes(0), gradient_scale);
    backend.call(kernel, logits.raw_values_data(), targets.raw_values_data(), losses_alone.raw_values_data(), nullptr,
                 nullptr, rows, classes, logits.stride_bytes(0), std::size_t(0), gradient_scale);
    if (!stats.expect_status(backend.synchronize())) return;

    for (std::size_t row = 0; row < rows; row++) {
        crossentropy_results<reference_t> const reference = crossentropy_reference<reference_t, scalar_t>(
            logits.row(row).as_vector(), target_values[row], std::span<reference_t>(expected_gradient), gradient_scale);
        double const expected_loss = to_double(reference.loss);
        double const expected_log_sum_exp = to_double(reference.log_sum_exp);
        double const loss_bound = bound * (1 + std::fabs(expected_loss));
        double const log_sum_exp_bound = bound * (1 + std::fabs(expected_log_sum_exp));
        if (special) {
            if (!special_value_holds(log_sum_exp[row], expected_log_sum_exp, log_sum_exp_bound)) {
                report_special_failure("cross-entropy log-sum-exp", *special, row, to_double(log_sum_exp[row]),
                                       expected_log_sum_exp);
                return;
            }
            if (!special_value_holds(losses[row], expected_loss, loss_bound)) {
                report_special_failure("cross-entropy loss", *special, row, to_double(losses[row]), expected_loss);
                return;
            }
            for (std::size_t col = 0; col < classes; col++) {
                double const gap = std::fabs(to_double(logits.operator[](row, col)) - expected_log_sum_exp);
                double const tolerance = bound * (1 + (std::isfinite(gap) ? gap : 0)) * gradient_scale + negligible;
                if (special_value_holds(gradient.operator[](row, col), to_double(expected_gradient[col]), tolerance))
                    continue;
                report_special_failure("cross-entropy gradient", *special, row * classes + col,
                                       to_double(gradient.operator[](row, col)), to_double(expected_gradient[col]));
                return;
            }
            continue;
        }
        stats.accumulate_bounded(log_sum_exp[row], expected_log_sum_exp, log_sum_exp_bound);
        stats.accumulate_bounded(losses[row], expected_loss, loss_bound);
        stats.accumulate_bounded(losses_alone[row], expected_loss, loss_bound);
        if (target_values[row] >= classes)
            stats.expect_true(to_double(losses[row]) == 0 && to_double(losses_alone[row]) == 0,
                              "an ignored target leaves a loss");
        for (std::size_t col = 0; col < classes; col++) {
            // The gap is |logit − maximum| + log Σ, and −(1 − p) bounds the target
            double const gap = std::fabs(to_double(logits.operator[](row, col)) - expected_log_sum_exp);
            stats.accumulate_bounded(
                gradient.operator[](row, col), to_double(expected_gradient[col]),
                bound * (1 + (std::isfinite(gap) ? gap : 0)) * std::fabs(to_double(expected_gradient[col])) +
                    negligible);
        }
    }
}

/** Cross-entropy of @p scalar_type_ logits over @c crossentropy_cases through
 *  @c check_crossentropy_case. */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename kernel_type_>
error_stats_t test_crossentropy(kernel_type_ kernel) {
    using scalar_t = scalar_type_;

    backend_type_ backend = make_backend<backend_type_>();
    error_stats_t stats(comparison_family_t::bounded_k);

    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<crossentropy_case_t> const cases = crossentropy_cases<scalar_t>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        crossentropy_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_crossentropy_case<scalar_t>(stats, backend, kernel, generator, test_case);
    }
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_EACH_HPP
