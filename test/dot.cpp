/**
 *  @file test/dot.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief Dot product precision tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"
#include "numkong/dot.hpp"

namespace ashvardanian::numkong::test {

/** ⟨a,b⟩ accumulated in @p result_type_, the oracle of the dot kernels. */
template <typename in_type_, typename result_type_>
void dot_reference(in_type_ const *a, in_type_ const *b, std::size_t d, result_type_ *r) noexcept {
    result_type_ sum {};
    std::size_t const n = d / nk::dimensions_per_value<in_type_>();
    for (std::size_t i = 0; i < n; i++) sum = fma_reference(a[i], b[i], sum);
    *r = sum;
}

/** Conjugated ⟨a,b⟩ accumulated in @p result_type_, the oracle of the vdot kernels. */
template <typename in_type_, typename result_type_>
void vdot_reference(in_type_ const *a, in_type_ const *b, std::size_t d, result_type_ *r) noexcept {
    result_type_ sum {};
    for (std::size_t i = 0; i < d; i++) sum = fcma_reference(a[i], b[i], sum);
    *r = sum;
}

/** Unified dot product test for all types: float, integer, and complex. Works with f32_t, f64_t,
 *  f16_t, bf16_t, e4m3_t, e5m2_t, i8_t, u8_t, f32c_t, f64c_t. */
template <typename scalar_type_>
error_stats_t test_dot(typename scalar_type_::dot_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::dot_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const dims_per_value = nk::dimensions_per_value<scalar_t>();
    std::size_t const n = nk::divide_round_up(test_run.settings.dense_dimensions, dims_per_value) * dims_per_value;
    error_stats_t stats(nk_dot_error_bound(scalar_t::dtype(), n));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(n), b = make_vector<scalar_t>(n);

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), n, &result.raw_, nullptr));

        reference_t reference;
        dot_reference<scalar_t, reference_t>(a.values_data(), b.values_data(), n, &reference);

        stats.accumulate(result, reference);
    }
    // At 2²² roundings F32's n × u reaches 1, where γ(n) stops; the bound must keep growing
    if constexpr (std::is_same_v<scalar_t, f16_t> || std::is_same_v<scalar_t, bf16_t>) {
        std::size_t const depth = 4'194'303;
        nk_f64_t const shallower = nk_dot_error_bound(scalar_t::dtype(), depth - 1).magnitude,
                       deeper = nk_dot_error_bound(scalar_t::dtype(), depth).magnitude;
        stats.expect_true(shallower <= deeper && std::isfinite(deeper),
                          "the dot bound shrinks or turns infinite across n × u = 1");
        auto deep_a = make_vector<scalar_t>(depth), deep_b = make_vector<scalar_t>(depth);
        deep_a[0] = narrow<scalar_t>(4096.0), deep_b[0] = narrow<scalar_t>(4096.0);
        deep_a[depth - 1] = narrow<scalar_t>(8.0), deep_b[depth - 1] = narrow<scalar_t>(1.0);
        result_t result;
        if (!stats.expect_status(
                kernel(deep_a.raw_values_data(), deep_b.raw_values_data(), depth, &result.raw_, nullptr)))
            return stats;
        // A bound past n × u = ½ admits zero, so the exact 2²⁴ + 8 holds the result to its rounding
        stats.accumulate_bounded(result, 0x1p24 + 8.0, 0.0);
        // Past any bound, or the F32 range, only the value the reference rounds to passes
        nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity(), past_range = 0x1.fffffep127 + 0x1p102;
        error_stats_t rounded(nk_error_bound_t {0, 1, 0}), misrounded(nk_error_bound_t {0, 1, 0}),
            clamped(nk_error_bound_t {0, 1, 0}), overflowed(nk_error_bound_t {0, 1, 0}),
            saturated(nk_error_bound_t {0, 1, 0}), infinite(nk_error_bound_t {0, 1, 0}),
            straddling(nk_error_bound_t {0, 1, 0}), unbounded(nk_error_bound_t {0, 1, 0});
        rounded.accumulate_bounded(result_t(0x1p24f), 0x1p24 + 1.0, infinity);
        misrounded.accumulate_bounded(result_t(0x1p24f + 2.0f), 0x1p24 + 1.0, infinity);
        clamped.accumulate_bounded(result_t(0x1.fffffep127f), past_range, 0.0);
        overflowed.accumulate_bounded(result_t(std::numeric_limits<float>::infinity()), past_range, 0.0);
        // 2^128 lies 2^103 past the overflow midpoint, so IEEE rounds it to +Inf
        saturated.accumulate_bounded(result_t(0x1.fffffep127f), 0x1p128, 0.0);
        infinite.accumulate_bounded(result_t(std::numeric_limits<float>::infinity()), 0x1p128, 0.0);
        straddling.accumulate_bounded(result_t(0x1.fffffep127f), 0x1p128, 0x1p104);
        unbounded.accumulate_bounded(result_t(0x1.fffffep127f), 0x1p128, infinity);
        stats.expect_true(!should_fail(rounded) && should_fail(misrounded),
                          "an infinite bound judged a result by more than its rounding");
        stats.expect_true(!should_fail(clamped) && should_fail(overflowed),
                          "a reference rounding to F32_MAX took an overflowed result or refused it");
        stats.expect_true(
            should_fail(saturated) && should_fail(unbounded) && !should_fail(infinite) && !should_fail(straddling),
            "a reference past the overflow midpoint took a saturated result or refused +Inf");
    }
    return stats;
}

/** Conjugate dot product test for complex types (vdot = conj(a) * b). */
template <typename scalar_type_>
error_stats_t test_vdot(typename scalar_type_::vdot_kernel_t kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using result_t = typename scalar_t::vdot_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    error_stats_t stats(nk_dot_error_bound(scalar_t::dtype(), test_run.settings.dense_dimensions));
    split_mix_generator_t generator(case_stream_key());
    auto a = make_vector<scalar_t>(test_run.settings.dense_dimensions),
         b = make_vector<scalar_t>(test_run.settings.dense_dimensions);

    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        fill_random(generator, a);
        fill_random(generator, b);

        result_t result;
        stats.expect_status(kernel(a.raw_values_data(), b.raw_values_data(), test_run.settings.dense_dimensions,
                                   &result.raw_, nullptr));

        reference_t reference;
        vdot_reference<scalar_t, reference_t>(a.values_data(), b.values_data(), test_run.settings.dense_dimensions,
                                              &reference);

        stats.accumulate(result, reference);
    }
    return stats;
}

void run_dot_cases() {

    run_kernel_case("nk_dot_f64_serial", test_dot<f64_t>, nk_cap_serial_k, nk_dot_f64_serial);
    run_kernel_case("nk_dot_f32_serial", test_dot<f32_t>, nk_cap_serial_k, nk_dot_f32_serial);
    run_kernel_case("nk_dot_bf16_serial", test_dot<bf16_t>, nk_cap_serial_k, nk_dot_bf16_serial);
    run_kernel_case("nk_dot_f16_serial", test_dot<f16_t>, nk_cap_serial_k, nk_dot_f16_serial);
    run_kernel_case("nk_dot_e5m2_serial", test_dot<e5m2_t>, nk_cap_serial_k, nk_dot_e5m2_serial);
    run_kernel_case("nk_dot_e4m3_serial", test_dot<e4m3_t>, nk_cap_serial_k, nk_dot_e4m3_serial);
    run_kernel_case("nk_dot_e3m2_serial", test_dot<e3m2_t>, nk_cap_serial_k, nk_dot_e3m2_serial);
    run_kernel_case("nk_dot_e2m3_serial", test_dot<e2m3_t>, nk_cap_serial_k, nk_dot_e2m3_serial);
    run_kernel_case("nk_dot_e2m1_serial", test_dot<e2m1x2_t>, nk_cap_serial_k, nk_dot_e2m1_serial);
    run_kernel_case("nk_dot_i8_serial", test_dot<i8_t>, nk_cap_serial_k, nk_dot_i8_serial);
    run_kernel_case("nk_dot_i4_serial", test_dot<i4x2_t>, nk_cap_serial_k, nk_dot_i4_serial);
    run_kernel_case("nk_dot_u8_serial", test_dot<u8_t>, nk_cap_serial_k, nk_dot_u8_serial);
    run_kernel_case("nk_dot_u4_serial", test_dot<u4x2_t>, nk_cap_serial_k, nk_dot_u4_serial);
    run_kernel_case("nk_dot_u1_serial", test_dot<u1x8_t>, nk_cap_serial_k, nk_dot_u1_serial);
    run_kernel_case("nk_dot_f32c_serial", test_dot<f32c_t>, nk_cap_serial_k, nk_dot_f32c_serial);
    run_kernel_case("nk_vdot_f32c_serial", test_vdot<f32c_t>, nk_cap_serial_k, nk_vdot_f32c_serial);
    run_kernel_case("nk_dot_f64c_serial", test_dot<f64c_t>, nk_cap_serial_k, nk_dot_f64c_serial);
    run_kernel_case("nk_vdot_f64c_serial", test_vdot<f64c_t>, nk_cap_serial_k, nk_vdot_f64c_serial);
    run_kernel_case("nk_dot_f16c_serial", test_dot<f16c_t>, nk_cap_serial_k, nk_dot_f16c_serial);
    run_kernel_case("nk_vdot_f16c_serial", test_vdot<f16c_t>, nk_cap_serial_k, nk_vdot_f16c_serial);
    run_kernel_case("nk_dot_bf16c_serial", test_dot<bf16c_t>, nk_cap_serial_k, nk_dot_bf16c_serial);
    run_kernel_case("nk_vdot_bf16c_serial", test_vdot<bf16c_t>, nk_cap_serial_k, nk_vdot_bf16c_serial);

    run_kernel_case("nk_dot_f64_best", test_dot<f64_t>, nk_cap_serial_k, cpu_best<nk_dot_f64_best>);
    run_kernel_case("nk_dot_f32_best", test_dot<f32_t>, nk_cap_serial_k, cpu_best<nk_dot_f32_best>);
    run_kernel_case("nk_dot_bf16_best", test_dot<bf16_t>, nk_cap_serial_k, cpu_best<nk_dot_bf16_best>);
    run_kernel_case("nk_dot_f16_best", test_dot<f16_t>, nk_cap_serial_k, cpu_best<nk_dot_f16_best>);
    run_kernel_case("nk_dot_e5m2_best", test_dot<e5m2_t>, nk_cap_serial_k, cpu_best<nk_dot_e5m2_best>);
    run_kernel_case("nk_dot_e4m3_best", test_dot<e4m3_t>, nk_cap_serial_k, cpu_best<nk_dot_e4m3_best>);
    run_kernel_case("nk_dot_e3m2_best", test_dot<e3m2_t>, nk_cap_serial_k, cpu_best<nk_dot_e3m2_best>);
    run_kernel_case("nk_dot_e2m3_best", test_dot<e2m3_t>, nk_cap_serial_k, cpu_best<nk_dot_e2m3_best>);
    run_kernel_case("nk_dot_e2m1_best", test_dot<e2m1x2_t>, nk_cap_serial_k, cpu_best<nk_dot_e2m1_best>);
    run_kernel_case("nk_dot_i8_best", test_dot<i8_t>, nk_cap_serial_k, cpu_best<nk_dot_i8_best>);
    run_kernel_case("nk_dot_i4_best", test_dot<i4x2_t>, nk_cap_serial_k, cpu_best<nk_dot_i4_best>);
    run_kernel_case("nk_dot_u8_best", test_dot<u8_t>, nk_cap_serial_k, cpu_best<nk_dot_u8_best>);
    run_kernel_case("nk_dot_u4_best", test_dot<u4x2_t>, nk_cap_serial_k, cpu_best<nk_dot_u4_best>);
    run_kernel_case("nk_dot_u1_best", test_dot<u1x8_t>, nk_cap_serial_k, cpu_best<nk_dot_u1_best>);
    run_kernel_case("nk_dot_f32c_best", test_dot<f32c_t>, nk_cap_serial_k, cpu_best<nk_dot_f32c_best>);
    run_kernel_case("nk_vdot_f32c_best", test_vdot<f32c_t>, nk_cap_serial_k, cpu_best<nk_vdot_f32c_best>);
    run_kernel_case("nk_dot_f64c_best", test_dot<f64c_t>, nk_cap_serial_k, cpu_best<nk_dot_f64c_best>);
    run_kernel_case("nk_vdot_f64c_best", test_vdot<f64c_t>, nk_cap_serial_k, cpu_best<nk_vdot_f64c_best>);
    run_kernel_case("nk_dot_f16c_best", test_dot<f16c_t>, nk_cap_serial_k, cpu_best<nk_dot_f16c_best>);
    run_kernel_case("nk_vdot_f16c_best", test_vdot<f16c_t>, nk_cap_serial_k, cpu_best<nk_vdot_f16c_best>);
    run_kernel_case("nk_dot_bf16c_best", test_dot<bf16c_t>, nk_cap_serial_k, cpu_best<nk_dot_bf16c_best>);
    run_kernel_case("nk_vdot_bf16c_best", test_vdot<bf16c_t>, nk_cap_serial_k, cpu_best<nk_vdot_bf16c_best>);

#if NUMKONG_TARGET_NEON
    run_kernel_case("nk_dot_f64_neon", test_dot<f64_t>, nk_cap_neon_k, nk_dot_f64_neon);
    run_kernel_case("nk_dot_f32_neon", test_dot<f32_t>, nk_cap_neon_k, nk_dot_f32_neon);
    run_kernel_case("nk_dot_f32c_neon", test_dot<f32c_t>, nk_cap_neon_k, nk_dot_f32c_neon);
    run_kernel_case("nk_vdot_f32c_neon", test_vdot<f32c_t>, nk_cap_neon_k, nk_vdot_f32c_neon);
    run_kernel_case("nk_dot_f64c_neon", test_dot<f64c_t>, nk_cap_neon_k, nk_dot_f64c_neon);
    run_kernel_case("nk_vdot_f64c_neon", test_vdot<f64c_t>, nk_cap_neon_k, nk_vdot_f64c_neon);
    run_kernel_case("nk_dot_bf16_neon", test_dot<bf16_t>, nk_cap_neon_k, nk_dot_bf16_neon);
    run_kernel_case("nk_dot_f16_neon", test_dot<f16_t>, nk_cap_neon_k, nk_dot_f16_neon);
    run_kernel_case("nk_dot_e5m2_neon", test_dot<e5m2_t>, nk_cap_neon_k, nk_dot_e5m2_neon);
    run_kernel_case("nk_dot_e4m3_neon", test_dot<e4m3_t>, nk_cap_neon_k, nk_dot_e4m3_neon);
    run_kernel_case("nk_dot_e3m2_neon", test_dot<e3m2_t>, nk_cap_neon_k, nk_dot_e3m2_neon);
    run_kernel_case("nk_dot_e2m3_neon", test_dot<e2m3_t>, nk_cap_neon_k, nk_dot_e2m3_neon);
    run_kernel_case("nk_dot_f16c_neon", test_dot<f16c_t>, nk_cap_neon_k, nk_dot_f16c_neon);
    run_kernel_case("nk_vdot_f16c_neon", test_vdot<f16c_t>, nk_cap_neon_k, nk_vdot_f16c_neon);
    run_kernel_case("nk_dot_u1_neon", test_dot<u1x8_t>, nk_cap_neon_k, nk_dot_u1_neon);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONSDOT
    run_kernel_case("nk_dot_e3m2_neonsdot", test_dot<e3m2_t>, nk_cap_neonsdot_k, nk_dot_e3m2_neonsdot);
    run_kernel_case("nk_dot_e2m3_neonsdot", test_dot<e2m3_t>, nk_cap_neonsdot_k, nk_dot_e2m3_neonsdot);
    run_kernel_case("nk_dot_e2m1_neonsdot", test_dot<e2m1x2_t>, nk_cap_neonsdot_k, nk_dot_e2m1_neonsdot);
    run_kernel_case("nk_dot_i8_neonsdot", test_dot<i8_t>, nk_cap_neonsdot_k, nk_dot_i8_neonsdot);
    run_kernel_case("nk_dot_i4_neonsdot", test_dot<i4x2_t>, nk_cap_neonsdot_k, nk_dot_i4_neonsdot);
    run_kernel_case("nk_dot_u8_neonsdot", test_dot<u8_t>, nk_cap_neonsdot_k, nk_dot_u8_neonsdot);
    run_kernel_case("nk_dot_u4_neonsdot", test_dot<u4x2_t>, nk_cap_neonsdot_k, nk_dot_u4_neonsdot);
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFHM
    run_kernel_case("nk_dot_f16_neonfhm", test_dot<f16_t>, nk_cap_neonfhm_k, nk_dot_f16_neonfhm);
    run_kernel_case("nk_dot_f16c_neonfhm", test_dot<f16c_t>, nk_cap_neonfhm_k, nk_dot_f16c_neonfhm);
    run_kernel_case("nk_vdot_f16c_neonfhm", test_vdot<f16c_t>, nk_cap_neonfhm_k, nk_vdot_f16c_neonfhm);
    run_kernel_case("nk_dot_e5m2_neonfhm", test_dot<e5m2_t>, nk_cap_neonfhm_k, nk_dot_e5m2_neonfhm);
    run_kernel_case("nk_dot_e4m3_neonfhm", test_dot<e4m3_t>, nk_cap_neonfhm_k, nk_dot_e4m3_neonfhm);
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONBFDOT
    run_kernel_case("nk_dot_bf16_neonbfdot", test_dot<bf16_t>, nk_cap_neonbfdot_k, nk_dot_bf16_neonbfdot);
    run_kernel_case("nk_dot_bf16c_neonbfdot", test_dot<bf16c_t>, nk_cap_neonbfdot_k, nk_dot_bf16c_neonbfdot);
    run_kernel_case("nk_vdot_bf16c_neonbfdot", test_vdot<bf16c_t>, nk_cap_neonbfdot_k, nk_vdot_bf16c_neonbfdot);
    run_kernel_case("nk_dot_e5m2_neonbfdot", test_dot<e5m2_t>, nk_cap_neonbfdot_k, nk_dot_e5m2_neonbfdot);
    run_kernel_case("nk_dot_e4m3_neonbfdot", test_dot<e4m3_t>, nk_cap_neonbfdot_k, nk_dot_e4m3_neonbfdot);
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONFP8
    run_kernel_case("nk_dot_e5m2_neonfp8", test_dot<e5m2_t>, nk_cap_neonfp8_k, nk_dot_e5m2_neonfp8);
    run_kernel_case("nk_dot_e4m3_neonfp8", test_dot<e4m3_t>, nk_cap_neonfp8_k, nk_dot_e4m3_neonfp8);
    run_kernel_case("nk_dot_e3m2_neonfp8", test_dot<e3m2_t>, nk_cap_neonfp8_k, nk_dot_e3m2_neonfp8);
    run_kernel_case("nk_dot_e2m3_neonfp8", test_dot<e2m3_t>, nk_cap_neonfp8_k, nk_dot_e2m3_neonfp8);
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_SVE
    run_kernel_case("nk_dot_f64_sve", test_dot<f64_t>, nk_cap_sve_k, nk_dot_f64_sve);
    run_kernel_case("nk_dot_f32_sve", test_dot<f32_t>, nk_cap_sve_k, nk_dot_f32_sve);
    run_kernel_case("nk_dot_f32c_sve", test_dot<f32c_t>, nk_cap_sve_k, nk_dot_f32c_sve);
    run_kernel_case("nk_vdot_f32c_sve", test_vdot<f32c_t>, nk_cap_sve_k, nk_vdot_f32c_sve);
    run_kernel_case("nk_dot_f64c_sve", test_dot<f64c_t>, nk_cap_sve_k, nk_dot_f64c_sve);
    run_kernel_case("nk_vdot_f64c_sve", test_vdot<f64c_t>, nk_cap_sve_k, nk_vdot_f64c_sve);
#endif // NUMKONG_TARGET_SVE

#if NUMKONG_TARGET_SVEHALF
    run_kernel_case("nk_dot_f16_svehalf", test_dot<f16_t>, nk_cap_svehalf_k, nk_dot_f16_svehalf);
    run_kernel_case("nk_dot_f16c_svehalf", test_dot<f16c_t>, nk_cap_svehalf_k, nk_dot_f16c_svehalf);
    run_kernel_case("nk_vdot_f16c_svehalf", test_vdot<f16c_t>, nk_cap_svehalf_k, nk_vdot_f16c_svehalf);
#endif // NUMKONG_TARGET_SVEHALF

#if NUMKONG_TARGET_SVEBFDOT
    run_kernel_case("nk_dot_bf16_svebfdot", test_dot<bf16_t>, nk_cap_svebfdot_k, nk_dot_bf16_svebfdot);
#endif // NUMKONG_TARGET_SVEBFDOT

#if NUMKONG_TARGET_SVESDOT
    run_kernel_case("nk_dot_i8_svesdot", test_dot<i8_t>, nk_cap_svesdot_k, nk_dot_i8_svesdot);
    run_kernel_case("nk_dot_u8_svesdot", test_dot<u8_t>, nk_cap_svesdot_k, nk_dot_u8_svesdot);
#endif // NUMKONG_TARGET_SVESDOT

#if NUMKONG_TARGET_HASWELL
    run_kernel_case("nk_dot_f64c_haswell", test_dot<f64c_t>, nk_cap_haswell_k, nk_dot_f64c_haswell);
    run_kernel_case("nk_vdot_f64c_haswell", test_vdot<f64c_t>, nk_cap_haswell_k, nk_vdot_f64c_haswell);
    run_kernel_case("nk_dot_f32c_haswell", test_dot<f32c_t>, nk_cap_haswell_k, nk_dot_f32c_haswell);
    run_kernel_case("nk_vdot_f32c_haswell", test_vdot<f32c_t>, nk_cap_haswell_k, nk_vdot_f32c_haswell);
    run_kernel_case("nk_dot_bf16c_haswell", test_dot<bf16c_t>, nk_cap_haswell_k, nk_dot_bf16c_haswell);
    run_kernel_case("nk_vdot_bf16c_haswell", test_vdot<bf16c_t>, nk_cap_haswell_k, nk_vdot_bf16c_haswell);
    run_kernel_case("nk_dot_f16c_haswell", test_dot<f16c_t>, nk_cap_haswell_k, nk_dot_f16c_haswell);
    run_kernel_case("nk_vdot_f16c_haswell", test_vdot<f16c_t>, nk_cap_haswell_k, nk_vdot_f16c_haswell);
    run_kernel_case("nk_dot_f64_haswell", test_dot<f64_t>, nk_cap_haswell_k, nk_dot_f64_haswell);
    run_kernel_case("nk_dot_f32_haswell", test_dot<f32_t>, nk_cap_haswell_k, nk_dot_f32_haswell);
    run_kernel_case("nk_dot_bf16_haswell", test_dot<bf16_t>, nk_cap_haswell_k, nk_dot_bf16_haswell);
    run_kernel_case("nk_dot_f16_haswell", test_dot<f16_t>, nk_cap_haswell_k, nk_dot_f16_haswell);
    run_kernel_case("nk_dot_e5m2_haswell", test_dot<e5m2_t>, nk_cap_haswell_k, nk_dot_e5m2_haswell);
    run_kernel_case("nk_dot_e4m3_haswell", test_dot<e4m3_t>, nk_cap_haswell_k, nk_dot_e4m3_haswell);
    run_kernel_case("nk_dot_e3m2_haswell", test_dot<e3m2_t>, nk_cap_haswell_k, nk_dot_e3m2_haswell);
    run_kernel_case("nk_dot_e2m3_haswell", test_dot<e2m3_t>, nk_cap_haswell_k, nk_dot_e2m3_haswell);
    run_kernel_case("nk_dot_e2m1_haswell", test_dot<e2m1x2_t>, nk_cap_haswell_k, nk_dot_e2m1_haswell);
    run_kernel_case("nk_dot_i8_haswell", test_dot<i8_t>, nk_cap_haswell_k, nk_dot_i8_haswell);
    run_kernel_case("nk_dot_i4_haswell", test_dot<i4x2_t>, nk_cap_haswell_k, nk_dot_i4_haswell);
    run_kernel_case("nk_dot_u8_haswell", test_dot<u8_t>, nk_cap_haswell_k, nk_dot_u8_haswell);
    run_kernel_case("nk_dot_u4_haswell", test_dot<u4x2_t>, nk_cap_haswell_k, nk_dot_u4_haswell);
    run_kernel_case("nk_dot_u1_haswell", test_dot<u1x8_t>, nk_cap_haswell_k, nk_dot_u1_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    run_kernel_case("nk_dot_f64_skylake", test_dot<f64_t>, nk_cap_skylake_k, nk_dot_f64_skylake);
    run_kernel_case("nk_dot_f32_skylake", test_dot<f32_t>, nk_cap_skylake_k, nk_dot_f32_skylake);
    run_kernel_case("nk_dot_bf16_skylake", test_dot<bf16_t>, nk_cap_skylake_k, nk_dot_bf16_skylake);
    run_kernel_case("nk_dot_f16_skylake", test_dot<f16_t>, nk_cap_skylake_k, nk_dot_f16_skylake);
    run_kernel_case("nk_dot_e5m2_skylake", test_dot<e5m2_t>, nk_cap_skylake_k, nk_dot_e5m2_skylake);
    run_kernel_case("nk_dot_e4m3_skylake", test_dot<e4m3_t>, nk_cap_skylake_k, nk_dot_e4m3_skylake);
    run_kernel_case("nk_dot_e3m2_skylake", test_dot<e3m2_t>, nk_cap_skylake_k, nk_dot_e3m2_skylake);
    run_kernel_case("nk_dot_e2m3_skylake", test_dot<e2m3_t>, nk_cap_skylake_k, nk_dot_e2m3_skylake);
    run_kernel_case("nk_dot_e2m1_skylake", test_dot<e2m1x2_t>, nk_cap_skylake_k, nk_dot_e2m1_skylake);
    run_kernel_case("nk_dot_i8_skylake", test_dot<i8_t>, nk_cap_skylake_k, nk_dot_i8_skylake);
    run_kernel_case("nk_dot_u8_skylake", test_dot<u8_t>, nk_cap_skylake_k, nk_dot_u8_skylake);
    run_kernel_case("nk_dot_f32c_skylake", test_dot<f32c_t>, nk_cap_skylake_k, nk_dot_f32c_skylake);
    run_kernel_case("nk_vdot_f32c_skylake", test_vdot<f32c_t>, nk_cap_skylake_k, nk_vdot_f32c_skylake);
    run_kernel_case("nk_dot_f64c_skylake", test_dot<f64c_t>, nk_cap_skylake_k, nk_dot_f64c_skylake);
    run_kernel_case("nk_vdot_f64c_skylake", test_vdot<f64c_t>, nk_cap_skylake_k, nk_vdot_f64c_skylake);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
    run_kernel_case("nk_dot_e4m3_icelake", test_dot<e4m3_t>, nk_cap_icelake_k, nk_dot_e4m3_icelake);
    run_kernel_case("nk_dot_e3m2_icelake", test_dot<e3m2_t>, nk_cap_icelake_k, nk_dot_e3m2_icelake);
    run_kernel_case("nk_dot_e2m3_icelake", test_dot<e2m3_t>, nk_cap_icelake_k, nk_dot_e2m3_icelake);
    run_kernel_case("nk_dot_i8_icelake", test_dot<i8_t>, nk_cap_icelake_k, nk_dot_i8_icelake);
    run_kernel_case("nk_dot_i4_icelake", test_dot<i4x2_t>, nk_cap_icelake_k, nk_dot_i4_icelake);
    run_kernel_case("nk_dot_u8_icelake", test_dot<u8_t>, nk_cap_icelake_k, nk_dot_u8_icelake);
    run_kernel_case("nk_dot_u4_icelake", test_dot<u4x2_t>, nk_cap_icelake_k, nk_dot_u4_icelake);
    run_kernel_case("nk_dot_u1_icelake", test_dot<u1x8_t>, nk_cap_icelake_k, nk_dot_u1_icelake);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_ALDER
    run_kernel_case("nk_dot_e2m3_alder", test_dot<e2m3_t>, nk_cap_alder_k, nk_dot_e2m3_alder);
    run_kernel_case("nk_dot_e2m1_alder", test_dot<e2m1x2_t>, nk_cap_alder_k, nk_dot_e2m1_alder);
    run_kernel_case("nk_dot_i8_alder", test_dot<i8_t>, nk_cap_alder_k, nk_dot_i8_alder);
    run_kernel_case("nk_dot_u8_alder", test_dot<u8_t>, nk_cap_alder_k, nk_dot_u8_alder);
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_SIERRA
    run_kernel_case("nk_dot_e2m3_sierra", test_dot<e2m3_t>, nk_cap_sierra_k, nk_dot_e2m3_sierra);
    run_kernel_case("nk_dot_e2m1_sierra", test_dot<e2m1x2_t>, nk_cap_sierra_k, nk_dot_e2m1_sierra);
    run_kernel_case("nk_dot_i8_sierra", test_dot<i8_t>, nk_cap_sierra_k, nk_dot_i8_sierra);
    run_kernel_case("nk_dot_u8_sierra", test_dot<u8_t>, nk_cap_sierra_k, nk_dot_u8_sierra);
#endif // NUMKONG_TARGET_SIERRA

#if NUMKONG_TARGET_GENOA
    run_kernel_case("nk_dot_bf16_genoa", test_dot<bf16_t>, nk_cap_genoa_k, nk_dot_bf16_genoa);
    run_kernel_case("nk_dot_e5m2_genoa", test_dot<e5m2_t>, nk_cap_genoa_k, nk_dot_e5m2_genoa);
    run_kernel_case("nk_dot_bf16c_genoa", test_dot<bf16c_t>, nk_cap_genoa_k, nk_dot_bf16c_genoa);
    run_kernel_case("nk_vdot_bf16c_genoa", test_vdot<bf16c_t>, nk_cap_genoa_k, nk_vdot_bf16c_genoa);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_DIAMOND
    run_kernel_case("nk_dot_f16_diamond", test_dot<f16_t>, nk_cap_diamond_k, nk_dot_f16_diamond);
    run_kernel_case("nk_dot_e5m2_diamond", test_dot<e5m2_t>, nk_cap_diamond_k, nk_dot_e5m2_diamond);
    run_kernel_case("nk_dot_e4m3_diamond", test_dot<e4m3_t>, nk_cap_diamond_k, nk_dot_e4m3_diamond);
#endif // NUMKONG_TARGET_DIAMOND

#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_dot_f64c_rvv", test_dot<f64c_t>, nk_cap_rvv_k, nk_dot_f64c_rvv);
    run_kernel_case("nk_vdot_f64c_rvv", test_vdot<f64c_t>, nk_cap_rvv_k, nk_vdot_f64c_rvv);
    run_kernel_case("nk_dot_f32c_rvv", test_dot<f32c_t>, nk_cap_rvv_k, nk_dot_f32c_rvv);
    run_kernel_case("nk_vdot_f32c_rvv", test_vdot<f32c_t>, nk_cap_rvv_k, nk_vdot_f32c_rvv);
    run_kernel_case("nk_dot_f64_rvv", test_dot<f64_t>, nk_cap_rvv_k, nk_dot_f64_rvv);
    run_kernel_case("nk_dot_f32_rvv", test_dot<f32_t>, nk_cap_rvv_k, nk_dot_f32_rvv);
    run_kernel_case("nk_dot_bf16_rvv", test_dot<bf16_t>, nk_cap_rvv_k, nk_dot_bf16_rvv);
    run_kernel_case("nk_dot_f16_rvv", test_dot<f16_t>, nk_cap_rvv_k, nk_dot_f16_rvv);
    run_kernel_case("nk_dot_e5m2_rvv", test_dot<e5m2_t>, nk_cap_rvv_k, nk_dot_e5m2_rvv);
    run_kernel_case("nk_dot_e4m3_rvv", test_dot<e4m3_t>, nk_cap_rvv_k, nk_dot_e4m3_rvv);
    run_kernel_case("nk_dot_e3m2_rvv", test_dot<e3m2_t>, nk_cap_rvv_k, nk_dot_e3m2_rvv);
    run_kernel_case("nk_dot_e2m3_rvv", test_dot<e2m3_t>, nk_cap_rvv_k, nk_dot_e2m3_rvv);
    run_kernel_case("nk_dot_e2m1_rvv", test_dot<e2m1x2_t>, nk_cap_rvv_k, nk_dot_e2m1_rvv);
    run_kernel_case("nk_dot_i8_rvv", test_dot<i8_t>, nk_cap_rvv_k, nk_dot_i8_rvv);
    run_kernel_case("nk_dot_i4_rvv", test_dot<i4x2_t>, nk_cap_rvv_k, nk_dot_i4_rvv);
    run_kernel_case("nk_dot_u8_rvv", test_dot<u8_t>, nk_cap_rvv_k, nk_dot_u8_rvv);
    run_kernel_case("nk_dot_u4_rvv", test_dot<u4x2_t>, nk_cap_rvv_k, nk_dot_u4_rvv);
    run_kernel_case("nk_dot_u1_rvv", test_dot<u1x8_t>, nk_cap_rvv_k, nk_dot_u1_rvv);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
    run_kernel_case("nk_dot_f64_v128relaxed", test_dot<f64_t>, nk_cap_v128relaxed_k, nk_dot_f64_v128relaxed);
    run_kernel_case("nk_dot_f32_v128relaxed", test_dot<f32_t>, nk_cap_v128relaxed_k, nk_dot_f32_v128relaxed);
    run_kernel_case("nk_dot_bf16_v128relaxed", test_dot<bf16_t>, nk_cap_v128relaxed_k, nk_dot_bf16_v128relaxed);
    run_kernel_case("nk_dot_f16_v128relaxed", test_dot<f16_t>, nk_cap_v128relaxed_k, nk_dot_f16_v128relaxed);
    run_kernel_case("nk_dot_e5m2_v128relaxed", test_dot<e5m2_t>, nk_cap_v128relaxed_k, nk_dot_e5m2_v128relaxed);
    run_kernel_case("nk_dot_e4m3_v128relaxed", test_dot<e4m3_t>, nk_cap_v128relaxed_k, nk_dot_e4m3_v128relaxed);
    run_kernel_case("nk_dot_e3m2_v128relaxed", test_dot<e3m2_t>, nk_cap_v128relaxed_k, nk_dot_e3m2_v128relaxed);
    run_kernel_case("nk_dot_e2m3_v128relaxed", test_dot<e2m3_t>, nk_cap_v128relaxed_k, nk_dot_e2m3_v128relaxed);
    run_kernel_case("nk_dot_e2m1_v128relaxed", test_dot<e2m1x2_t>, nk_cap_v128relaxed_k, nk_dot_e2m1_v128relaxed);
    run_kernel_case("nk_dot_i8_v128relaxed", test_dot<i8_t>, nk_cap_v128relaxed_k, nk_dot_i8_v128relaxed);
    run_kernel_case("nk_dot_i4_v128relaxed", test_dot<i4x2_t>, nk_cap_v128relaxed_k, nk_dot_i4_v128relaxed);
    run_kernel_case("nk_dot_u8_v128relaxed", test_dot<u8_t>, nk_cap_v128relaxed_k, nk_dot_u8_v128relaxed);
    run_kernel_case("nk_dot_u4_v128relaxed", test_dot<u4x2_t>, nk_cap_v128relaxed_k, nk_dot_u4_v128relaxed);
    run_kernel_case("nk_dot_f32c_v128relaxed", test_dot<f32c_t>, nk_cap_v128relaxed_k, nk_dot_f32c_v128relaxed);
    run_kernel_case("nk_vdot_f32c_v128relaxed", test_vdot<f32c_t>, nk_cap_v128relaxed_k, nk_vdot_f32c_v128relaxed);
    run_kernel_case("nk_dot_f64c_v128relaxed", test_dot<f64c_t>, nk_cap_v128relaxed_k, nk_dot_f64c_v128relaxed);
    run_kernel_case("nk_vdot_f64c_v128relaxed", test_vdot<f64c_t>, nk_cap_v128relaxed_k, nk_vdot_f64c_v128relaxed);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_V128
    run_kernel_case("nk_dot_bf16_v128", test_dot<bf16_t>, nk_cap_v128_k, nk_dot_bf16_v128);
    run_kernel_case("nk_dot_i8_v128", test_dot<i8_t>, nk_cap_v128_k, nk_dot_i8_v128);
    run_kernel_case("nk_dot_u8_v128", test_dot<u8_t>, nk_cap_v128_k, nk_dot_u8_v128);
    run_kernel_case("nk_dot_u1_v128", test_dot<u1x8_t>, nk_cap_v128_k, nk_dot_u1_v128);
#endif // NUMKONG_TARGET_V128

#if NUMKONG_TARGET_RVVHALF
    run_kernel_case("nk_dot_f16_rvvhalf", test_dot<f16_t>, nk_cap_rvvhalf_k, nk_dot_f16_rvvhalf);
    run_kernel_case("nk_dot_e5m2_rvvhalf", test_dot<e5m2_t>, nk_cap_rvvhalf_k, nk_dot_e5m2_rvvhalf);
    run_kernel_case("nk_dot_e4m3_rvvhalf", test_dot<e4m3_t>, nk_cap_rvvhalf_k, nk_dot_e4m3_rvvhalf);
#endif // NUMKONG_TARGET_RVVHALF

#if NUMKONG_TARGET_RVVBF16
    run_kernel_case("nk_dot_bf16_rvvbf16", test_dot<bf16_t>, nk_cap_rvvbf16_k, nk_dot_bf16_rvvbf16);
    run_kernel_case("nk_dot_e5m2_rvvbf16", test_dot<e5m2_t>, nk_cap_rvvbf16_k, nk_dot_e5m2_rvvbf16);
    run_kernel_case("nk_dot_e4m3_rvvbf16", test_dot<e4m3_t>, nk_cap_rvvbf16_k, nk_dot_e4m3_rvvbf16);
#endif // NUMKONG_TARGET_RVVBF16

#if NUMKONG_TARGET_RVVBB
    run_kernel_case("nk_dot_u1_rvvbb", test_dot<u1x8_t>, nk_cap_rvvbb_k, nk_dot_u1_rvvbb);
#endif // NUMKONG_TARGET_RVVBB

#if NUMKONG_TARGET_LOONGSONASX
    run_kernel_case("nk_dot_f64_loongsonasx", test_dot<f64_t>, nk_cap_loongsonasx_k, nk_dot_f64_loongsonasx);
    run_kernel_case("nk_dot_f32_loongsonasx", test_dot<f32_t>, nk_cap_loongsonasx_k, nk_dot_f32_loongsonasx);
    run_kernel_case("nk_dot_bf16_loongsonasx", test_dot<bf16_t>, nk_cap_loongsonasx_k, nk_dot_bf16_loongsonasx);
    run_kernel_case("nk_dot_i8_loongsonasx", test_dot<i8_t>, nk_cap_loongsonasx_k, nk_dot_i8_loongsonasx);
    run_kernel_case("nk_dot_u8_loongsonasx", test_dot<u8_t>, nk_cap_loongsonasx_k, nk_dot_u8_loongsonasx);
#endif // NUMKONG_TARGET_LOONGSONASX

#if NUMKONG_TARGET_POWERVSX
    run_kernel_case("nk_dot_f64_powervsx", test_dot<f64_t>, nk_cap_powervsx_k, nk_dot_f64_powervsx);
    run_kernel_case("nk_dot_f32_powervsx", test_dot<f32_t>, nk_cap_powervsx_k, nk_dot_f32_powervsx);
    run_kernel_case("nk_dot_bf16_powervsx", test_dot<bf16_t>, nk_cap_powervsx_k, nk_dot_bf16_powervsx);
    run_kernel_case("nk_dot_f16_powervsx", test_dot<f16_t>, nk_cap_powervsx_k, nk_dot_f16_powervsx);
    run_kernel_case("nk_dot_i8_powervsx", test_dot<i8_t>, nk_cap_powervsx_k, nk_dot_i8_powervsx);
    run_kernel_case("nk_dot_u8_powervsx", test_dot<u8_t>, nk_cap_powervsx_k, nk_dot_u8_powervsx);
    run_kernel_case("nk_dot_u1_powervsx", test_dot<u1x8_t>, nk_cap_powervsx_k, nk_dot_u1_powervsx);
#endif // NUMKONG_TARGET_POWERVSX
}

} // namespace ashvardanian::numkong::test
