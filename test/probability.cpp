/**
 *  @file test/probability.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief KL-divergence and Jensen-Shannon distance tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"             // `run_kernel_case`, `bounded_reference_for`
#include "numkong/probability.hpp" // `nk::kullbackleibler`
#include "numkong/random.hpp"      // `nk::fill_probability`

namespace ashvardanian::numkong::test {

/** Σᵢ pᵢ · log(pᵢ / qᵢ) over the terms with pᵢ > 0, tracked in the reference of @p scalar_type_,
 *  the oracle of the Kullback-Leibler kernels. */
template <typename result_type_, typename scalar_type_>
bounded_reference_for<scalar_type_, result_type_> kullbackleibler_reference(nk::vector_view<scalar_type_> p,
                                                                            nk::vector_view<scalar_type_> q) noexcept {
    using reference_t = bounded_reference_for<scalar_type_, result_type_>;
    reference_t sum {};
    for (std::size_t i = 0; i < p.size(); i++) {
        reference_t pi(p[i]), qi(q[i]);
        if (pi > reference_t(0)) sum = sum + pi * (pi / qi).log();
    }
    return sum;
}

/** √(½ · (KL(p‖m) + KL(q‖m))) with m = ½ · (p + q), tracked in the reference of @p scalar_type_,
 *  the oracle of the Jensen-Shannon kernels. */
template <typename result_type_, typename scalar_type_>
bounded_reference_for<scalar_type_, result_type_> jensenshannon_reference(nk::vector_view<scalar_type_> p,
                                                                          nk::vector_view<scalar_type_> q) noexcept {
    using reference_t = bounded_reference_for<scalar_type_, result_type_>;
    reference_t sum {};
    reference_t half(0.5);
    for (std::size_t i = 0; i < p.size(); i++) {
        reference_t pi(p[i]), qi(q[i]);
        reference_t mi = half * (pi + qi);
        if (pi > reference_t(0)) sum = sum + pi * (pi / mi).log();
        if (qi > reference_t(0)) sum = sum + qi * (qi / mi).log();
    }
    reference_t divergence = half * sum;
    return divergence > reference_t(0) ? square_root_reference(divergence) : reference_t(0);
}

/** Template for the KL divergence test, whose inputs must be probability distributions: positive
 *  values summing to 1. */
template <typename scalar_type_>
error_stats_t test_kullbackleibler(typename scalar_type_::probability_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::probability_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    error_stats_t stats(nk_probability_error_bound(scalar_t::dtype(), test_run.settings.dense_dimensions));
    split_mix_generator_t generator(case_stream_key());
    auto p = make_vector<scalar_t>(test_run.settings.dense_dimensions),
         q = make_vector<scalar_t>(test_run.settings.dense_dimensions);

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        nk::fill_probability(generator, p);
        nk::fill_probability(generator, q);

        result_t result;
        stats.expect_status(kernel(p.raw_values_data(), q.raw_values_data(), test_run.settings.dense_dimensions,
                                   &result.raw_, nullptr));

        stats.accumulate(result, kullbackleibler_reference<result_t>(p.view(), q.view()));
    }

    return stats;
}

/** Template for the Jensen-Shannon distance test, whose inputs must be probability distributions:
 *  positive values summing to 1. */
template <typename scalar_type_>
error_stats_t test_jensenshannon(typename scalar_type_::probability_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::probability_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    error_stats_t stats(nk_probability_error_bound(scalar_t::dtype(), test_run.settings.dense_dimensions));
    split_mix_generator_t generator(case_stream_key());
    auto p = make_vector<scalar_t>(test_run.settings.dense_dimensions),
         q = make_vector<scalar_t>(test_run.settings.dense_dimensions);

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        nk::fill_probability(generator, p);
        nk::fill_probability(generator, q);

        result_t result;
        stats.expect_status(kernel(p.raw_values_data(), q.raw_values_data(), test_run.settings.dense_dimensions,
                                   &result.raw_, nullptr));

        stats.accumulate(result, jensenshannon_reference<result_t>(p.view(), q.view()));
    }

    return stats;
}

void run_probability_cases() {

    run_kernel_case("nk_kullbackleibler_f32_serial", test_kullbackleibler<f32_t>, nk_cap_serial_k,
                    nk_kullbackleibler_f32_serial);
    run_kernel_case("nk_kullbackleibler_f64_serial", test_kullbackleibler<f64_t>, nk_cap_serial_k,
                    nk_kullbackleibler_f64_serial);
    run_kernel_case("nk_kullbackleibler_bf16_serial", test_kullbackleibler<bf16_t>, nk_cap_serial_k,
                    nk_kullbackleibler_bf16_serial);
    run_kernel_case("nk_kullbackleibler_f16_serial", test_kullbackleibler<f16_t>, nk_cap_serial_k,
                    nk_kullbackleibler_f16_serial);
    run_kernel_case("nk_jensenshannon_f32_serial", test_jensenshannon<f32_t>, nk_cap_serial_k,
                    nk_jensenshannon_f32_serial);
    run_kernel_case("nk_jensenshannon_f64_serial", test_jensenshannon<f64_t>, nk_cap_serial_k,
                    nk_jensenshannon_f64_serial);
    run_kernel_case("nk_jensenshannon_bf16_serial", test_jensenshannon<bf16_t>, nk_cap_serial_k,
                    nk_jensenshannon_bf16_serial);
    run_kernel_case("nk_jensenshannon_f16_serial", test_jensenshannon<f16_t>, nk_cap_serial_k,
                    nk_jensenshannon_f16_serial);

    run_kernel_case("nk_kullbackleibler_f32_best", test_kullbackleibler<f32_t>, nk_cap_serial_k,
                    cpu_best<nk_kullbackleibler_f32_best>);
    run_kernel_case("nk_kullbackleibler_f64_best", test_kullbackleibler<f64_t>, nk_cap_serial_k,
                    cpu_best<nk_kullbackleibler_f64_best>);
    run_kernel_case("nk_kullbackleibler_f16_best", test_kullbackleibler<f16_t>, nk_cap_serial_k,
                    cpu_best<nk_kullbackleibler_f16_best>);
    run_kernel_case("nk_kullbackleibler_bf16_best", test_kullbackleibler<bf16_t>, nk_cap_serial_k,
                    cpu_best<nk_kullbackleibler_bf16_best>);
    run_kernel_case("nk_jensenshannon_f32_best", test_jensenshannon<f32_t>, nk_cap_serial_k,
                    cpu_best<nk_jensenshannon_f32_best>);
    run_kernel_case("nk_jensenshannon_f64_best", test_jensenshannon<f64_t>, nk_cap_serial_k,
                    cpu_best<nk_jensenshannon_f64_best>);
    run_kernel_case("nk_jensenshannon_f16_best", test_jensenshannon<f16_t>, nk_cap_serial_k,
                    cpu_best<nk_jensenshannon_f16_best>);
    run_kernel_case("nk_jensenshannon_bf16_best", test_jensenshannon<bf16_t>, nk_cap_serial_k,
                    cpu_best<nk_jensenshannon_bf16_best>);

#if NUMKONG_TARGET_NEON
    run_kernel_case("nk_kullbackleibler_f32_neon", test_kullbackleibler<f32_t>, nk_cap_neon_k,
                    nk_kullbackleibler_f32_neon);
    run_kernel_case("nk_jensenshannon_f32_neon", test_jensenshannon<f32_t>, nk_cap_neon_k, nk_jensenshannon_f32_neon);
    run_kernel_case("nk_kullbackleibler_f64_neon", test_kullbackleibler<f64_t>, nk_cap_neon_k,
                    nk_kullbackleibler_f64_neon);
    run_kernel_case("nk_jensenshannon_f64_neon", test_jensenshannon<f64_t>, nk_cap_neon_k, nk_jensenshannon_f64_neon);
    run_kernel_case("nk_kullbackleibler_f16_neon", test_kullbackleibler<f16_t>, nk_cap_neon_k,
                    nk_kullbackleibler_f16_neon);
    run_kernel_case("nk_jensenshannon_f16_neon", test_jensenshannon<f16_t>, nk_cap_neon_k, nk_jensenshannon_f16_neon);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_HASWELL
    run_kernel_case("nk_kullbackleibler_f32_haswell", test_kullbackleibler<f32_t>, nk_cap_haswell_k,
                    nk_kullbackleibler_f32_haswell);
    run_kernel_case("nk_jensenshannon_f32_haswell", test_jensenshannon<f32_t>, nk_cap_haswell_k,
                    nk_jensenshannon_f32_haswell);
    run_kernel_case("nk_kullbackleibler_f16_haswell", test_kullbackleibler<f16_t>, nk_cap_haswell_k,
                    nk_kullbackleibler_f16_haswell);
    run_kernel_case("nk_kullbackleibler_f64_haswell", test_kullbackleibler<f64_t>, nk_cap_haswell_k,
                    nk_kullbackleibler_f64_haswell);
    run_kernel_case("nk_jensenshannon_f16_haswell", test_jensenshannon<f16_t>, nk_cap_haswell_k,
                    nk_jensenshannon_f16_haswell);
    run_kernel_case("nk_jensenshannon_f64_haswell", test_jensenshannon<f64_t>, nk_cap_haswell_k,
                    nk_jensenshannon_f64_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    run_kernel_case("nk_kullbackleibler_f32_skylake", test_kullbackleibler<f32_t>, nk_cap_skylake_k,
                    nk_kullbackleibler_f32_skylake);
    run_kernel_case("nk_kullbackleibler_f64_skylake", test_kullbackleibler<f64_t>, nk_cap_skylake_k,
                    nk_kullbackleibler_f64_skylake);
    run_kernel_case("nk_jensenshannon_f32_skylake", test_jensenshannon<f32_t>, nk_cap_skylake_k,
                    nk_jensenshannon_f32_skylake);
    run_kernel_case("nk_jensenshannon_f64_skylake", test_jensenshannon<f64_t>, nk_cap_skylake_k,
                    nk_jensenshannon_f64_skylake);
    run_kernel_case("nk_kullbackleibler_f16_skylake", test_kullbackleibler<f16_t>, nk_cap_skylake_k,
                    nk_kullbackleibler_f16_skylake);
    run_kernel_case("nk_jensenshannon_f16_skylake", test_jensenshannon<f16_t>, nk_cap_skylake_k,
                    nk_jensenshannon_f16_skylake);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_kullbackleibler_f32_rvv", test_kullbackleibler<f32_t>, nk_cap_rvv_k,
                    nk_kullbackleibler_f32_rvv);
    run_kernel_case("nk_kullbackleibler_f64_rvv", test_kullbackleibler<f64_t>, nk_cap_rvv_k,
                    nk_kullbackleibler_f64_rvv);
    run_kernel_case("nk_kullbackleibler_f16_rvv", test_kullbackleibler<f16_t>, nk_cap_rvv_k,
                    nk_kullbackleibler_f16_rvv);
    run_kernel_case("nk_kullbackleibler_bf16_rvv", test_kullbackleibler<bf16_t>, nk_cap_rvv_k,
                    nk_kullbackleibler_bf16_rvv);
    run_kernel_case("nk_jensenshannon_f32_rvv", test_jensenshannon<f32_t>, nk_cap_rvv_k, nk_jensenshannon_f32_rvv);
    run_kernel_case("nk_jensenshannon_f64_rvv", test_jensenshannon<f64_t>, nk_cap_rvv_k, nk_jensenshannon_f64_rvv);
    run_kernel_case("nk_jensenshannon_f16_rvv", test_jensenshannon<f16_t>, nk_cap_rvv_k, nk_jensenshannon_f16_rvv);
    run_kernel_case("nk_jensenshannon_bf16_rvv", test_jensenshannon<bf16_t>, nk_cap_rvv_k, nk_jensenshannon_bf16_rvv);
#endif // NUMKONG_TARGET_RVV
}

} // namespace ashvardanian::numkong::test
