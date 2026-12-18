/**
 *  @file test/curved.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief Bilinear and Mahalanobis tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"        // `run_kernel_case`, `tracked`
#include "numkong/curved.hpp" // `nk::bilinear`

namespace ashvardanian::numkong::test {

/** aᵀ × C × b for vectors of length d and a d × d matrix @p c, without conjugating @p a.
 *  Accumulate the d² terms at the reference precision of @p in_type_, tracking their magnitudes
 *  to bound cancellation across rows as well as within a row. */
template <typename in_type_>
tracked<reference_for<in_type_>> bilinear_reference(nk::vector_view<in_type_> a, nk::vector_view<in_type_> b,
                                                    nk::matrix_view<in_type_> c) noexcept {
    using result_type_ = tracked<reference_for<in_type_>>;
    std::size_t const d = c.extent(0);
    result_type_ sum {};
    for (std::size_t i = 0; i < d; i++)
        for (std::size_t j = 0; j < d; j++) sum = sum + result_type_(a[i]) * result_type_(c[i, j]) * result_type_(b[j]);
    return sum;
}

/** √((a−b)ᵀ × C × (a−b)) for vectors of length d under the d × d positive semidefinite @p c.
 *  Widen the inputs before subtraction and carry the magnitudes of the terms of the quadratic
 *  form through the square root, so nearly equal vectors retain a meaningful error bound. */
template <typename in_type_>
tracked<reference_for<in_type_>> mahalanobis_reference(nk::vector_view<in_type_> a, nk::vector_view<in_type_> b,
                                                       nk::matrix_view<in_type_> c) noexcept {
    using result_type_ = tracked<reference_for<in_type_>>;
    std::size_t const d = c.extent(0);
    result_type_ sum {};
    for (std::size_t i = 0; i < d; i++) {
        result_type_ di = result_type_(a[i]) - result_type_(b[i]);
        for (std::size_t j = 0; j < d; j++) {
            result_type_ dj = result_type_(a[j]) - result_type_(b[j]);
            sum = sum + di * result_type_(c[i, j]) * dj;
        }
    }
    return square_root_reference(sum);
}

/**
 *  @brief Makes a square matrix positive semi-definite via symmetrization and diagonal dominance.
 *
 *  Uses Gershgorin's circle theorem, so that (a − b)ᵀ × M × (a − b) ≥ 0 keeps the Mahalanobis
 *  square root from NaN: a symmetric matrix whose diagonal entries each exceed the absolute row sum
 *  of their off-diagonal entries is positive definite.
 */
template <typename scalar_type_>
void make_psd(nk::matrix_span<scalar_type_> matrix) {
    nk_size_t const n = matrix.extent(0);
    for (nk_size_t i = 0; i < n; ++i)
        for (nk_size_t j = i + 1; j < n; ++j)
            matrix[i, j] = matrix[j, i] = narrow<scalar_type_>((to_double(matrix[i, j]) + to_double(matrix[j, i])) / 2);
    for (nk_size_t i = 0; i < n; ++i) {
        double row_sum = 0;
        for (nk_size_t j = 0; j < n; ++j)
            if (i != j) row_sum += std::fabs(to_double(matrix[i, j]));
        matrix[i, i] = narrow<scalar_type_>(row_sum + 1);
    }
}

/** Template for bilinear form test: a^T * M * b. */
template <typename scalar_type_>
error_stats_t test_bilinear(typename scalar_type_::curved_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::curved_result_t;
    std::size_t const dimensions = test_run.settings.curved_dimensions;

    error_stats_t stats(nk_bilinear_error_bound(scalar_t::dtype(), dimensions));
    // (1 + step)(1 − step) − 1 leaves only the rounding error of the outer product.
    using component_t = typename scalar_t::component_t;
    double const step = std::ldexp(1.0, -int(component_t::mantissa_bits() / 2 + 1));
    auto const raw = [](double value) { return scalar_t(narrow<component_t>(value)).raw_; };
    raw_t const left[] = {raw(1 + step), raw(1)}, right[] = {raw(1), raw(1)};
    raw_t const diagonal[] = {raw(1 - step), raw(0), raw(0), raw(-1)};
    result_t residual;
    if (!stats.expect_status(kernel(left, right, diagonal, 2, &residual.raw_, nullptr))) return stats;
    stats.accumulate(residual, result_t(narrow<typename result_t::component_t>(-step * step)));

    split_mix_generator_t generator(case_stream_key());

    auto a = make_vector<scalar_t>(dimensions), b = make_vector<scalar_t>(dimensions);
    auto m = make_vector<scalar_t>(dimensions * dimensions);
    nk::matrix_span<scalar_t> const matrix(m.values_data(), dimensions, dimensions);
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);
        fill_random(generator, m);

        result_t result;
        stats.expect_status(
            kernel(a.raw_values_data(), b.raw_values_data(), m.raw_values_data(), dimensions, &result.raw_, nullptr));

        stats.accumulate(result, bilinear_reference<scalar_t>(a.view(), b.view(), matrix));
    }

    return stats;
}

/** Template for Mahalanobis distance test: sqrt((a-b)^T * M * (a-b)). */
template <typename scalar_type_>
error_stats_t test_mahalanobis(typename scalar_type_::curved_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::curved_result_t;
    std::size_t const dimensions = test_run.settings.curved_dimensions;

    error_stats_t stats(nk_mahalanobis_error_bound(scalar_t::dtype(), dimensions));
    // The all-ones matrix gives the absolute sum, including the term lost between 1 and −1.
    double const remainder = half_ulp<scalar_t>(1.0) / 2;
    raw_t const point[] = {scalar_t::one().raw_, narrow<scalar_t>(remainder).raw_, narrow<scalar_t>(-1).raw_};
    raw_t const origin[3] = {};
    raw_t ones[9];
    std::fill_n(ones, 9, scalar_t::one().raw_);
    result_t distance;
    if (!stats.expect_status(kernel(point, origin, ones, 3, &distance.raw_, nullptr))) return stats;
    stats.accumulate(distance, remainder);

    split_mix_generator_t generator(case_stream_key());

    auto a = make_vector<scalar_t>(dimensions), b = make_vector<scalar_t>(dimensions);
    auto m = make_vector<scalar_t>(dimensions * dimensions);
    nk::matrix_span<scalar_t> const matrix(m.values_data(), dimensions, dimensions);

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);
        fill_random(generator, m);
        make_psd(matrix);

        result_t result;
        stats.expect_status(
            kernel(a.raw_values_data(), b.raw_values_data(), m.raw_values_data(), dimensions, &result.raw_, nullptr));

        stats.accumulate(result, mahalanobis_reference<scalar_t>(a.view(), b.view(), matrix));
    }
    return stats;
}

void run_curved_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("nk_bilinear_f32_serial", test_bilinear<f32_t>, serial, nk_bilinear_f32_serial);
    run_kernel_case("nk_bilinear_f64_serial", test_bilinear<f64_t>, serial, nk_bilinear_f64_serial);
    run_kernel_case("nk_bilinear_f32c_serial", test_bilinear<f32c_t>, serial, nk_bilinear_f32c_serial);
    run_kernel_case("nk_bilinear_f64c_serial", test_bilinear<f64c_t>, serial, nk_bilinear_f64c_serial);
    run_kernel_case("nk_mahalanobis_f32_serial", test_mahalanobis<f32_t>, serial, nk_mahalanobis_f32_serial);
    run_kernel_case("nk_mahalanobis_f64_serial", test_mahalanobis<f64_t>, serial, nk_mahalanobis_f64_serial);
    run_kernel_case("nk_bilinear_f16_serial", test_bilinear<f16_t>, serial, nk_bilinear_f16_serial);
    run_kernel_case("nk_bilinear_f16c_serial", test_bilinear<f16c_t>, serial, nk_bilinear_f16c_serial);
    run_kernel_case("nk_mahalanobis_f16_serial", test_mahalanobis<f16_t>, serial, nk_mahalanobis_f16_serial);
    run_kernel_case("nk_bilinear_bf16_serial", test_bilinear<bf16_t>, serial, nk_bilinear_bf16_serial);
    run_kernel_case("nk_bilinear_bf16c_serial", test_bilinear<bf16c_t>, serial, nk_bilinear_bf16c_serial);
    run_kernel_case("nk_mahalanobis_bf16_serial", test_mahalanobis<bf16_t>, serial, nk_mahalanobis_bf16_serial);

    run_kernel_case("nk_bilinear_f32_best", test_bilinear<f32_t>, serial, cpu_best<nk_bilinear_f32_best>);
    run_kernel_case("nk_bilinear_f64_best", test_bilinear<f64_t>, serial, cpu_best<nk_bilinear_f64_best>);
    run_kernel_case("nk_bilinear_f32c_best", test_bilinear<f32c_t>, serial, cpu_best<nk_bilinear_f32c_best>);
    run_kernel_case("nk_bilinear_f64c_best", test_bilinear<f64c_t>, serial, cpu_best<nk_bilinear_f64c_best>);
    run_kernel_case("nk_mahalanobis_f32_best", test_mahalanobis<f32_t>, serial, cpu_best<nk_mahalanobis_f32_best>);
    run_kernel_case("nk_mahalanobis_f64_best", test_mahalanobis<f64_t>, serial, cpu_best<nk_mahalanobis_f64_best>);
    run_kernel_case("nk_bilinear_f16_best", test_bilinear<f16_t>, serial, cpu_best<nk_bilinear_f16_best>);
    run_kernel_case("nk_bilinear_f16c_best", test_bilinear<f16c_t>, serial, cpu_best<nk_bilinear_f16c_best>);
    run_kernel_case("nk_mahalanobis_f16_best", test_mahalanobis<f16_t>, serial, cpu_best<nk_mahalanobis_f16_best>);
    run_kernel_case("nk_bilinear_bf16_best", test_bilinear<bf16_t>, serial, cpu_best<nk_bilinear_bf16_best>);
    run_kernel_case("nk_bilinear_bf16c_best", test_bilinear<bf16c_t>, serial, cpu_best<nk_bilinear_bf16c_best>);
    run_kernel_case("nk_mahalanobis_bf16_best", test_mahalanobis<bf16_t>, serial, cpu_best<nk_mahalanobis_bf16_best>);

#if NUMKONG_TARGET_NEON
    run_kernel_case("nk_bilinear_f64_neon", test_bilinear<f64_t>, nk_cap_neon_k, nk_bilinear_f64_neon);
    run_kernel_case("nk_mahalanobis_f64_neon", test_mahalanobis<f64_t>, nk_cap_neon_k, nk_mahalanobis_f64_neon);
    run_kernel_case("nk_bilinear_f32_neon", test_bilinear<f32_t>, nk_cap_neon_k, nk_bilinear_f32_neon);
    run_kernel_case("nk_bilinear_f32c_neon", test_bilinear<f32c_t>, nk_cap_neon_k, nk_bilinear_f32c_neon);
    run_kernel_case("nk_mahalanobis_f32_neon", test_mahalanobis<f32_t>, nk_cap_neon_k, nk_mahalanobis_f32_neon);
    run_kernel_case("nk_bilinear_f16_neon", test_bilinear<f16_t>, nk_cap_neon_k, nk_bilinear_f16_neon);
    run_kernel_case("nk_bilinear_f16c_neon", test_bilinear<f16c_t>, nk_cap_neon_k, nk_bilinear_f16c_neon);
    run_kernel_case("nk_mahalanobis_f16_neon", test_mahalanobis<f16_t>, nk_cap_neon_k, nk_mahalanobis_f16_neon);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT
    auto const neonbfdot = nk_cap_neonbfdot_k;
    run_kernel_case("nk_bilinear_bf16_neonbfdot", test_bilinear<bf16_t>, neonbfdot, nk_bilinear_bf16_neonbfdot);
    run_kernel_case("nk_bilinear_bf16c_neonbfdot", test_bilinear<bf16c_t>, neonbfdot, nk_bilinear_bf16c_neonbfdot);
    run_kernel_case("nk_mahalanobis_bf16_neonbfdot", test_mahalanobis<bf16_t>, neonbfdot,
                    nk_mahalanobis_bf16_neonbfdot);
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("nk_bilinear_f64_haswell", test_bilinear<f64_t>, haswell, nk_bilinear_f64_haswell);
    run_kernel_case("nk_mahalanobis_f64_haswell", test_mahalanobis<f64_t>, haswell, nk_mahalanobis_f64_haswell);
    run_kernel_case("nk_bilinear_f32_haswell", test_bilinear<f32_t>, haswell, nk_bilinear_f32_haswell);
    run_kernel_case("nk_bilinear_f16_haswell", test_bilinear<f16_t>, haswell, nk_bilinear_f16_haswell);
    run_kernel_case("nk_bilinear_bf16_haswell", test_bilinear<bf16_t>, haswell, nk_bilinear_bf16_haswell);
    run_kernel_case("nk_mahalanobis_f32_haswell", test_mahalanobis<f32_t>, haswell, nk_mahalanobis_f32_haswell);
    run_kernel_case("nk_mahalanobis_f16_haswell", test_mahalanobis<f16_t>, haswell, nk_mahalanobis_f16_haswell);
    run_kernel_case("nk_mahalanobis_bf16_haswell", test_mahalanobis<bf16_t>, haswell, nk_mahalanobis_bf16_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    auto const skylake = nk_cap_skylake_k;
    run_kernel_case("nk_bilinear_f32_skylake", test_bilinear<f32_t>, skylake, nk_bilinear_f32_skylake);
    run_kernel_case("nk_bilinear_f64_skylake", test_bilinear<f64_t>, skylake, nk_bilinear_f64_skylake);
    run_kernel_case("nk_bilinear_f32c_skylake", test_bilinear<f32c_t>, skylake, nk_bilinear_f32c_skylake);
    run_kernel_case("nk_bilinear_f64c_skylake", test_bilinear<f64c_t>, skylake, nk_bilinear_f64c_skylake);
    run_kernel_case("nk_mahalanobis_f32_skylake", test_mahalanobis<f32_t>, skylake, nk_mahalanobis_f32_skylake);
    run_kernel_case("nk_mahalanobis_f64_skylake", test_mahalanobis<f64_t>, skylake, nk_mahalanobis_f64_skylake);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_GENOA
    run_kernel_case("nk_bilinear_bf16_genoa", test_bilinear<bf16_t>, nk_cap_genoa_k, nk_bilinear_bf16_genoa);
    run_kernel_case("nk_bilinear_bf16c_genoa", test_bilinear<bf16c_t>, nk_cap_genoa_k, nk_bilinear_bf16c_genoa);
    run_kernel_case("nk_mahalanobis_bf16_genoa", test_mahalanobis<bf16_t>, nk_cap_genoa_k, nk_mahalanobis_bf16_genoa);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_bilinear_f64_rvv", test_bilinear<f64_t>, nk_cap_rvv_k, nk_bilinear_f64_rvv);
    run_kernel_case("nk_mahalanobis_f64_rvv", test_mahalanobis<f64_t>, nk_cap_rvv_k, nk_mahalanobis_f64_rvv);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_SMEF64
    run_kernel_case("nk_bilinear_f32_smef64", test_bilinear<f32_t>, nk_cap_smef64_k, nk_bilinear_f32_smef64);
    run_kernel_case("nk_bilinear_f32c_smef64", test_bilinear<f32c_t>, nk_cap_smef64_k, nk_bilinear_f32c_smef64);
    run_kernel_case("nk_mahalanobis_f32_smef64", test_mahalanobis<f32_t>, nk_cap_smef64_k, nk_mahalanobis_f32_smef64);
    run_kernel_case("nk_bilinear_f64_smef64", test_bilinear<f64_t>, nk_cap_smef64_k, nk_bilinear_f64_smef64);
    run_kernel_case("nk_bilinear_f64c_smef64", test_bilinear<f64c_t>, nk_cap_smef64_k, nk_bilinear_f64c_smef64);
    run_kernel_case("nk_mahalanobis_f64_smef64", test_mahalanobis<f64_t>, nk_cap_smef64_k, nk_mahalanobis_f64_smef64);
#endif // NUMKONG_TARGET_SMEF64
}

} // namespace ashvardanian::numkong::test
