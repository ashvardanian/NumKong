/**
 *  @file cpp/numkong/random.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief Random number generation utilities for NumKong types.
 *
 *  Lightweight header with random fill functions for testing and benchmarking. Narrow floats take
 *  their values through @c nk::cast, so this header links the library.
 */
#ifndef NUMKONG_RANDOM_HPP
#define NUMKONG_RANDOM_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <algorithm> // `std::sort`
#include <exception> // `std::terminate`
#include <random>    // `std::uniform_int_distribution`
#include <span>      // `std::span`

#include "numkong/cast.hpp"   // `nk::cast`, `nk::to_f32`
#include "numkong/memory.hpp" // `a_host_accessible_allocator`
#include "numkong/tensor.hpp" // `values_of`
#include "numkong/types.hpp"  // `i`, `a_dtype`

namespace ashvardanian::numkong {

/** A run these fills may write, as they draw on the CPU: any but an owner of device memory. */
template <typename operand_type_>
concept a_host_accessible_run_ = !requires {
    requires !a_host_accessible_allocator<typename std::remove_cvref_t<operand_type_>::allocator_type>;
};

/** @p value rounded into @p value_type_, through @c nk::cast for the narrow floats. */
template <typename value_type_, typename float_type_>
value_type_ from_float_(float_type_ value) noexcept {
    if constexpr (std::is_constructible_v<value_type_, float_type_>) return static_cast<value_type_>(value);
    else return cast<f32_t, value_type_>(f32_t {static_cast<float>(value)});
}

/** The value of @p value as a @p float_type_, through @c nk::to_f32 for the narrow floats. */
template <typename float_type_, typename value_type_>
float_type_ to_float_(value_type_ value) noexcept {
    if constexpr (std::is_constructible_v<float_type_, value_type_>) return static_cast<float_type_>(value);
    else return static_cast<float_type_>(to_f32(value));
}

/** Lightweight clamp to avoid pulling in <tt>\<algorithm\></tt> for @c std::clamp. */
template <typename scalar_type_>
scalar_type_ clamp(scalar_type_ val, scalar_type_ low, scalar_type_ high) noexcept {
    return val < low ? low : val > high ? high : val;
}

/**
 *  @brief Fill array with uniform random values.
 *
 *  @tparam dtype_ The value type, e.g., f32_t, f64_t, i32_t, when the storage is raw.
 *  @tparam generator_type_ A random number generator type, e.g., @c std::mt19937_64.
 *
 *  @param[in,out] generator The random number generator.
 *  @param[out] operand A contiguous run or rank-1 tensor of whole storage values. A packed value
 *      contains several dimensions.
 *  @param[in] min_val Lowest value drawn.
 *  @param[in] max_val Highest value drawn.
 */
template <typename dtype_ = void, typename generator_type_, a_host_accessible_run_ operand_type_,
          a_dtype value_type_ = dtype_of<operand_type_, dtype_>,
          typename component_type_ = typename value_type_::component_t>
void fill_uniform(generator_type_ &generator, operand_type_ &&operand, component_type_ min_val,
                  component_type_ max_val) noexcept {
    auto const [values, status] = values_of<value_type_>(operand);
    if (failed(status)) std::terminate();

    // Packed types draw every dimension apart
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        std::uniform_int_distribution<std::int32_t> distribution(min_val, max_val);
        for (value_type_ &value : values)
            for (std::size_t j = 0; j < dimensions_per_value<value_type_>(); ++j)
                value[j] = static_cast<component_type_>(distribution(generator));
    }
    // Integer distribution types aren't always defined
    else if constexpr (is_integral_dtype<value_type_>()) {
        using small_integer_t = std::conditional_t<is_signed_dtype<value_type_>(), std::int32_t, std::uint32_t>;
        using large_integer_t = std::conditional_t<is_signed_dtype<value_type_>(), std::int64_t, std::uint64_t>;
        using distribution_integer_t = std::conditional_t<sizeof(value_type_) <= 4, small_integer_t, large_integer_t>;
        std::uniform_int_distribution<distribution_integer_t> distribution(min_val, max_val);
        for (value_type_ &value : values) value = static_cast<value_type_>(distribution(generator));
    }
    // Complex types need both real and imaginary parts filled
    else if constexpr (is_complex_dtype<value_type_>()) {
        using component_t = typename value_type_::component_t;
        using distribution_float_t = std::conditional_t<sizeof(component_t) <= 4, float, double>;
        std::uniform_real_distribution<distribution_float_t> distribution(to_float_<distribution_float_t>(min_val),
                                                                          to_float_<distribution_float_t>(max_val));
        for (value_type_ &value : values) {
            distribution_float_t const real = distribution(generator), imag = distribution(generator);
            value = value_type_(from_float_<component_t>(real), from_float_<component_t>(imag));
        }
    }
    // Floats and other types use a fixed range for better numerical stability
    else {
        using distribution_float_t = std::conditional_t<sizeof(value_type_) <= 4, float, double>;
        std::uniform_real_distribution<distribution_float_t> distribution(to_float_<distribution_float_t>(min_val),
                                                                          to_float_<distribution_float_t>(max_val));
        for (value_type_ &value : values) value = from_float_<value_type_>(distribution(generator));
    }
}

/** Fill a contiguous run of storage values, drawing random bytes for packed sub-byte types. */
template <typename dtype_ = void, typename generator_type_, a_host_accessible_run_ operand_type_,
          a_dtype value_type_ = dtype_of<operand_type_, dtype_>>
void fill_uniform(generator_type_ &generator, operand_type_ &&operand) noexcept {
    auto const [values, status] = values_of<value_type_>(operand);
    if (failed(status)) std::terminate();

    // Packed types take random bytes
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        std::uniform_int_distribution<std::uint32_t> distribution(0, 255);
        for (value_type_ &value : values)
            value = value_type_::from_raw(static_cast<typename value_type_::raw_t>(distribution(generator)));
    }
    else if constexpr (is_integral_dtype<value_type_>())
        return fill_uniform(generator, values, finite_min<value_type_>(), finite_max<value_type_>());
    else return fill_uniform(generator, values, -10, +10);
}

/**
 *  @brief Fill array with lognormal distribution, good for detecting numerical edge cases.
 *
 *  Probability Density Function (PDF):
 *
 *      f(x; μ, σ) = 1 / (x · σ · √(2π)) · exp(−(ln x − μ)² / (2σ²)),  x > 0
 *
 *  Equivalently, if X ~ 𝒩(μ, σ²), then eˣ ~ LogNormal(μ, σ). Values span many orders of magnitude,
 *  which is useful for exercising overflow/underflow paths in low-precision arithmetic. Common in
 *  modeling latencies, file sizes, and NLP token frequencies.
 */
template <typename value_type_, typename generator_type_>
void fill_lognormal(generator_type_ &generator, std::span<value_type_> values, double mean = 0.0,
                    double stddev = 0.5) noexcept {

    // Packed types draw every dimension apart
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        std::lognormal_distribution<float> distribution(static_cast<float>(mean), static_cast<float>(stddev));
        for (value_type_ &value : values)
            for (std::size_t j = 0; j < dimensions_per_value<value_type_>(); ++j)
                value[j] = static_cast<std::uint8_t>(clamp(distribution(generator), 0.0f, 255.0f));
    }
    // Complex types need both real and imaginary parts filled
    else if constexpr (is_complex_dtype<value_type_>()) {
        using component_t = typename value_type_::component_t;
        using distribution_float_t = std::conditional_t<sizeof(component_t) <= 4, float, double>;
        std::lognormal_distribution<distribution_float_t> distribution(static_cast<distribution_float_t>(mean),
                                                                       static_cast<distribution_float_t>(stddev));
        std::bernoulli_distribution sign_distribution(0.5);
        distribution_float_t const clamp_max = to_float_<distribution_float_t>(finite_max<component_t>());
        distribution_float_t const clamp_min = to_float_<distribution_float_t>(finite_min<component_t>());
        constexpr distribution_float_t signs[] = {1, -1};
        for (value_type_ &value : values) {
            distribution_float_t const real = clamp(distribution(generator) * signs[sign_distribution(generator)],
                                                    clamp_min, clamp_max);
            distribution_float_t const imag = clamp(distribution(generator) * signs[sign_distribution(generator)],
                                                    clamp_min, clamp_max);
            value = value_type_(from_float_<component_t>(real), from_float_<component_t>(imag));
        }
    }
    // Floats and integers: unified path with trait-based clamping
    else {
        using distribution_float_t = std::conditional_t<sizeof(value_type_) <= 4, float, double>;
        std::lognormal_distribution<distribution_float_t> distribution(static_cast<distribution_float_t>(mean),
                                                                       static_cast<distribution_float_t>(stddev));
        std::bernoulli_distribution sign_distribution(0.5);
        distribution_float_t const clamp_max = to_float_<distribution_float_t>(finite_max<value_type_>());
        distribution_float_t const clamp_min = to_float_<distribution_float_t>(finite_min<value_type_>());
        constexpr distribution_float_t signs[] = {1, -1};
        for (value_type_ &value : values) {
            distribution_float_t val = distribution(generator);
            if constexpr (is_signed_dtype<value_type_>()) val *= signs[sign_distribution(generator)];
            value = from_float_<value_type_>(clamp(val, clamp_min, clamp_max));
        }
    }
}

/**
 *  @brief Fill array with Cauchy distribution, heavy tails for stress testing.
 *
 *  Probability Density Function (PDF):
 *
 *      f(x; x₀, γ) = 1 / (π · γ · (1 + ((x − x₀) / γ)²))
 *
 *  The Cauchy distribution has no defined mean or variance, as all its moments diverge, making it
 *  ideal for stress-testing numerical stability with extreme outliers. Common in robust Bayesian
 *  priors, half-Cauchy, metaheuristic Levy flights, and adversarial robustness evaluation.
 */
template <typename value_type_, typename generator_type_>
void fill_cauchy(generator_type_ &generator, std::span<value_type_> values, double location = 0.0,
                 double scale = 1.0) noexcept {

    // Packed types draw every dimension apart
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        std::cauchy_distribution<float> distribution(static_cast<float>(location), static_cast<float>(scale));
        for (value_type_ &value : values)
            for (std::size_t j = 0; j < dimensions_per_value<value_type_>(); ++j)
                value[j] = static_cast<std::uint8_t>(clamp(distribution(generator), 0.0f, 255.0f));
    }
    // Complex types need both real and imaginary parts filled
    else if constexpr (is_complex_dtype<value_type_>()) {
        using component_t = typename value_type_::component_t;
        using distribution_float_t = std::conditional_t<sizeof(component_t) <= 4, float, double>;
        std::cauchy_distribution<distribution_float_t> distribution(static_cast<distribution_float_t>(location),
                                                                    static_cast<distribution_float_t>(scale));
        distribution_float_t const clamp_max = to_float_<distribution_float_t>(finite_max<component_t>());
        distribution_float_t const clamp_min = to_float_<distribution_float_t>(finite_min<component_t>());
        for (value_type_ &value : values) {
            distribution_float_t const real = clamp(distribution(generator), clamp_min, clamp_max);
            distribution_float_t const imag = clamp(distribution(generator), clamp_min, clamp_max);
            value = value_type_(from_float_<component_t>(real), from_float_<component_t>(imag));
        }
    }
    // Floats and integers: unified two-sided clamp
    else {
        using distribution_float_t = std::conditional_t<sizeof(value_type_) <= 4, float, double>;
        std::cauchy_distribution<distribution_float_t> distribution(static_cast<distribution_float_t>(location),
                                                                    static_cast<distribution_float_t>(scale));
        distribution_float_t const clamp_max = to_float_<distribution_float_t>(finite_max<value_type_>());
        distribution_float_t const clamp_min = to_float_<distribution_float_t>(finite_min<value_type_>());
        for (value_type_ &value : values)
            value = from_float_<value_type_>(clamp(distribution(generator), clamp_min, clamp_max));
    }
}

/** Fill paired latitudes and longitudes in radians. Reject unequal lengths before
 *  drawing any values or writing either span. */
template <typename value_type_, typename generator_type_>
status_t fill_coordinates(generator_type_ &generator, std::span<value_type_> latitudes,
                          std::span<value_type_> longitudes) noexcept {
    if (latitudes.size() != longitudes.size()) return status_t::unexpected_dimensions_k;
    using distribution_float_t = std::conditional_t<sizeof(value_type_) <= 4, float, double>;
    constexpr distribution_float_t pi = distribution_float_t(3.14159265358979323846);
    std::uniform_real_distribution<distribution_float_t> lat_distribution(-pi / 2, pi / 2);
    std::uniform_real_distribution<distribution_float_t> lon_distribution(-pi, pi);
    for (std::size_t i = 0; i < latitudes.size(); ++i) {
        latitudes[i] = from_float_<value_type_>(lat_distribution(generator));
        longitudes[i] = from_float_<value_type_>(lon_distribution(generator));
    }
    return status_t::success_k;
}

/**
 *  @brief Fill destination coordinate arrays within a max angular separation of origin coordinates.
 *
 *  Uses the great-circle destination formula to place each destination point at a random angular
 *  distance (uniform in [0, @p max_separation_rad]) and random bearing from the corresponding
 *  origin point. Coordinates are in radians. All four spans must have the same length.
 */
template <typename value_type_, typename generator_type_>
status_t fill_nearby_coordinates(generator_type_ &generator,
                                 std::span<std::type_identity_t<value_type_> const> origin_latitudes,
                                 std::span<std::type_identity_t<value_type_> const> origin_longitudes,
                                 std::span<value_type_> latitudes, std::span<value_type_> longitudes,
                                 double max_separation_rad) noexcept {
    if (latitudes.size() != longitudes.size() || origin_latitudes.size() != latitudes.size() ||
        origin_longitudes.size() != latitudes.size())
        return status_t::unexpected_dimensions_k;
    using float_t = std::conditional_t<sizeof(value_type_) <= 4, float, double>;
    constexpr float_t pi = float_t(3.14159265358979323846);
    std::uniform_real_distribution<float_t> separation_distribution(0, float_t(max_separation_rad));
    std::uniform_real_distribution<float_t> bearing_distribution(0, float_t(2) * pi);
    for (std::size_t i = 0; i < latitudes.size(); ++i) {
        float_t origin_lat = to_float_<float_t>(origin_latitudes[i]);
        float_t origin_lon = to_float_<float_t>(origin_longitudes[i]);
        float_t separation = separation_distribution(generator);
        float_t bearing = bearing_distribution(generator);
        float_t sin_origin_lat = std::sin(origin_lat), cos_origin_lat = std::cos(origin_lat);
        float_t sin_sep = std::sin(separation), cos_sep = std::cos(separation);
        float_t dest_lat = std::asin(sin_origin_lat * cos_sep + cos_origin_lat * sin_sep * std::cos(bearing));
        float_t dest_lon = origin_lon + std::atan2(std::sin(bearing) * sin_sep * cos_origin_lat,
                                                   cos_sep - sin_origin_lat * std::sin(dest_lat));
        latitudes[i] = from_float_<value_type_>(dest_lat);
        longitudes[i] = from_float_<value_type_>(dest_lon);
    }
    return status_t::success_k;
}

/** Fill a contiguous run as a probability distribution (sums to 1.0). */
template <typename dtype_ = void, typename generator_type_, a_host_accessible_run_ operand_type_,
          a_dtype value_type_ = dtype_of<operand_type_, dtype_>>
void fill_probability(generator_type_ &generator, operand_type_ &&operand) noexcept {
    auto const [values, status] = values_of<value_type_>(operand);
    if (failed(status)) std::terminate();

    using distribution_float_t = std::conditional_t<sizeof(value_type_) <= 4, float, double>;
    std::uniform_real_distribution<distribution_float_t> distribution(distribution_float_t(0.01),
                                                                      distribution_float_t(1));

    distribution_float_t sum = 0;
    for (value_type_ &value : values) {
        distribution_float_t val = distribution(generator);
        value = from_float_<value_type_>(val);
        sum += val;
    }
    for (value_type_ &value : values) value = from_float_<value_type_>(to_float_<distribution_float_t>(value) / sum);
}

/**
 *  @brief Fill array with sorted unique random integer values, in-place.
 *
 *  Draws @c n values from [0, @p max_val − n], sorts once, then adds each element's index.
 *  Duplicates become distinct in O(n log n) without retries. The contiguous @p operand must not
 *  hold more than @p max_val values.
 */
template <typename dtype_ = void, typename generator_type_, a_host_accessible_run_ operand_type_,
          a_dtype value_type_ = dtype_of<operand_type_, dtype_>>
void fill_sorted_unique(generator_type_ &generator, operand_type_ &&operand, value_type_ max_val) noexcept {
    auto const [values, status] = values_of<value_type_>(operand);
    if (failed(status)) std::terminate();
    using raw_t = typename value_type_::raw_t;
    raw_t range = raw_t(max_val) - raw_t(values.size());
    fill_uniform(generator, values, raw_t(0), range);
    std::sort(values.begin(), values.end());
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = value_type_(raw_t(values[i]) + raw_t(i));
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_RANDOM_HPP
