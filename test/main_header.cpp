/**
 *  @file test/main_header.cpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief Entry point of the header-only suite: every capability's kernels compiled inline, over
 *      the C headers and the @c numkong::types containers alone.
 *
 *  The C++ SDK links the library, so this suite runs the per-capability cross files, whose kernels
 *  it calls by name, and checks that the dispatch points and the finder report the missing library.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "numkong/capabilities.h" // `nk_configure_thread_cpu`, `nk_find_kernel_punned`

#include "harness.hpp" // `error_stats_t`, `run_kernel_case`
#include "cross.hpp"   // `test_dots_packed_tile`

using namespace ashvardanian::numkong::test;

/** 2ˣ against its F64 oracle, walking adjacent F32 inputs near −150, −126, 127 and 128 and
 *  across [−152, 129], with ±0, ±∞ and NaN: within ε × 2ˣ + 2⁻¹⁴⁹, +∞ only past F32, +0 at and
 *  below −150, and nonzero for every representable subnormal. */
template <typename kernel_type_>
error_stats_t test_exp2(kernel_type_ kernel) {
    error_stats_t stats(
        nk_error_bound_t {nk_accumulation_error_bound(nk_f32_k), 0, std::numeric_limits<nk_f32_t>::denorm_min()});
    std::vector<nk_f32_t> inputs;
    for (nk_f32_t const center : {-150.0f, -126.0f, 127.0f, 128.0f}) {
        nk_f32_t below = center, above = center;
        for (int step = 0; step != 256; ++step)
            inputs.push_back(below), inputs.push_back(above), below = std::nextafter(below, -1000.0f),
                                                              above = std::nextafter(above, 1000.0f);
    }
    for (int step = 0; step <= 2810; ++step) inputs.push_back(-152.0f + step * 0.1f);
    double const infinity = std::numeric_limits<double>::infinity();
    for (double const edge : {0.0, -0.0, infinity, -infinity, std::numeric_limits<double>::quiet_NaN(), 127.5,
                              -142.5323944091797, -149.5, -149.0})
        inputs.push_back(static_cast<nk_f32_t>(edge));
    while (inputs.size() % 64) inputs.push_back(0.0f);
    std::vector<nk_f32_t> outputs(inputs.size());
    kernel(inputs.data(), outputs.data(), static_cast<nk_size_t>(inputs.size()));
    double const largest = (std::numeric_limits<nk_f32_t>::max)();
    for (std::size_t index = 0; index != inputs.size(); ++index) {
        double const x = inputs[index], expected = std::exp2(x), result = outputs[index];
        if (x <= -150) stats.expect_signed_zero(f32_t(outputs[index]), 0.0, "exp2 missed its zero cutoff");
        else if (expected <= largest)
            stats.expect_true(result > 0 && std::isfinite(result), "exp2 missed its finite range");
        double const bound = stats.error_bound.relative * expected + stats.error_bound.absolute;
        stats.accumulate_bounded(f32_t(outputs[index]), expected, bound - half_ulp<f32_t>(expected));
    }
    return stats;
}

/** Serial 2ˣ over whole vectors, for @c test_exp2. */
static void exp2_serial(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0; i != n; ++i) y[i] = nk_f32_exp2_serial_(x[i]);
}

/** Each tier's 2ˣ over whole vectors, for @c test_exp2. */
#if NUMKONG_TARGET_NEON
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif
static void exp2_neon(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0; i != n; i += 4) vst1q_f32(y + i, nk_exp2_f32x4_neon_(vld1q_f32(x + i)));
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#if NUMKONG_TARGET_SME
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sme"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+sme")
#endif
__arm_locally_streaming static void exp2_sme(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0; i < n; i += svcntw()) {
        svbool_t const predicate_b32x = svwhilelt_b32_u64(i, n);
        svst1_f32(predicate_b32x, y + i, nk_exp2_f32x_sme_(svld1_f32(predicate_b32x, x + i)));
    }
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#if NUMKONG_TARGET_HASWELL
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif
static void exp2_haswell(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0; i != n; i += 8) _mm256_storeu_ps(y + i, nk_exp2_f32x8_haswell_(_mm256_loadu_ps(x + i)));
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#if NUMKONG_TARGET_SKYLAKE
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif
static void exp2_skylake(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0; i != n; i += 16) _mm512_storeu_ps(y + i, nk_exp2_f32x16_skylake_(_mm512_loadu_ps(x + i)));
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#if NUMKONG_TARGET_V128RELAXED
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("relaxed-simd")
#endif
static void exp2_v128relaxed(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0; i != n; i += 4) wasm_v128_store(y + i, nk_exp2_f32x4_v128relaxed_(wasm_v128_load(x + i)));
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#if NUMKONG_TARGET_RVV
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif
static void exp2_rvv(nk_f32_t const *x, nk_f32_t *y, nk_size_t n) {
    for (nk_size_t i = 0, vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m4(n - i);
        __riscv_vse32_v_f32m4(y + i, nk_exp2_f32m4_rvv_(__riscv_vle32_v_f32m4(x + i, vl), vl), vl);
    }
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

/** The header-only stub of @p best_, called with the arguments of its capability kernels, which it
 *  never reads, reports the missing library over every mask. */
template <auto best_, typename... arguments_types_>
static error_stats_t test_missing_library(arguments_types_... arguments) {
    error_stats_t stats(comparison_family_t::exact_k);
    stats.expect_true(call_best<best_>(nk_cap_any_k, arguments...) == nk_missing_library_k,
                      "a header-only dispatch point ran a kernel");
    return stats;
}

/** The header-only finder is a stub, reporting the missing library with null outputs. */
static error_stats_t test_find_kernel() {
    error_stats_t stats(comparison_family_t::exact_k);
    nk_kernel_punned_t kernel = nullptr;
    nk_capability_t capability = nk_cap_any_k;
    nk_status_t const status = nk_find_kernel_punned(nk_kernel_dot_k, nk_f32_k, nk_cap_any_k, &kernel, &capability);
    stats.expect_true(status == nk_missing_library_k && !kernel && !capability,
                      "the header-only finder found a kernel");
    return stats;
}

static void run_dispatch_cases() {
    run_kernel_case(
        "test_missing_library<nk_dot_f32_best>",
        [] { return test_missing_library<nk_dot_f32_best>(nullptr, nullptr, 0, nullptr, nullptr); }, nk_cap_serial_k);
    run_kernel_case(
        "test_missing_library<nk_dots_packed_bf16_best>",
        [] {
            return test_missing_library<nk_dots_packed_bf16_best>(nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr, 0,
                                                                  nullptr);
        },
        nk_cap_serial_k);
    run_kernel_case(
        "test_missing_library<nk_reduce_moments_f32_best>",
        [] { return test_missing_library<nk_reduce_moments_f32_best>(nullptr, 0, 0, nullptr, nullptr, nullptr); },
        nk_cap_serial_k);
    run_kernel_case(
        "test_missing_library<nk_cast_best>",
        [] { return test_missing_library<nk_cast_best>(nullptr, nk_f32_k, nullptr, nk_f16_k, 0, nullptr); },
        nk_cap_serial_k);
    run_kernel_case("test_find_kernel", test_find_kernel, nk_cap_serial_k);
    run_kernel_case("nk_f32_exp2_serial", test_exp2, nk_cap_serial_k, exp2_serial);
#if NUMKONG_TARGET_NEON
    run_kernel_case("nk_exp2_f32_neon", test_exp2, nk_cap_neon_k, exp2_neon);
#endif
#if NUMKONG_TARGET_SME
    run_kernel_case("nk_exp2_f32_sme", test_exp2, nk_cap_sme_k, exp2_sme);
#endif
#if NUMKONG_TARGET_HASWELL
    run_kernel_case("nk_exp2_f32_haswell", test_exp2, nk_cap_haswell_k, exp2_haswell);
#endif
#if NUMKONG_TARGET_SKYLAKE
    run_kernel_case("nk_exp2_f32_skylake", test_exp2, nk_cap_skylake_k, exp2_skylake);
#endif
#if NUMKONG_TARGET_V128RELAXED
    run_kernel_case("nk_exp2_f32_v128relaxed", test_exp2, nk_cap_v128relaxed_k,
                    exp2_v128relaxed);
#endif
#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_exp2_f32_rvv", test_exp2, nk_cap_rvv_k, exp2_rvv);
#endif
}

/** A composed packed driver called without the workspace that hand-written ones do not take. */
template <typename packed_fn_type_>
static auto without_workspace(packed_fn_type_ *packed_fn) {
    return [packed_fn](auto... arguments) { packed_fn(arguments..., nullptr); };
}

/** The packed drivers, which only a unit compiling the kernels inline sees. */
static void run_dots_packed_cases() {
#if NUMKONG_TARGET_SERIAL
    run_kernel_case("nk_dots_packed_tile_f32_serial", test_dots_packed_tile<f32_t>, nk_cap_serial_k,
                    nk_dots_pack_size_f32_serial, nk_dots_pack_f32_serial,
                    without_workspace(nk_dots_packed_f32_serial_));
    run_kernel_case("nk_dots_packed_tile_f64_serial", test_dots_packed_tile<f64_t>, nk_cap_serial_k,
                    nk_dots_pack_size_f64_serial, nk_dots_pack_f64_serial,
                    without_workspace(nk_dots_packed_f64_serial_));
    run_kernel_case("nk_dots_packed_tile_nvfp4_serial", test_dots_packed_tile<nvfp4_t>, nk_cap_serial_k,
                    nk_dots_pack_size_nvfp4_serial, nk_dots_pack_nvfp4_serial,
                    without_workspace(nk_dots_packed_nvfp4_serial_));
#endif
#if NUMKONG_TARGET_SKYLAKE
    run_kernel_case("nk_dots_packed_tile_bf16_skylake_", test_dots_packed_tile<bf16_t>, nk_cap_skylake_k,
                    nk_dots_pack_size_bf16_skylake, nk_dots_pack_bf16_skylake,
                    without_workspace(nk_dots_packed_bf16_skylake_));
    run_kernel_case("nk_dots_packed_tile_f64_skylake_", test_dots_packed_tile<f64_t>, nk_cap_skylake_k,
                    nk_dots_pack_size_f64_skylake, nk_dots_pack_f64_skylake,
                    without_workspace(nk_dots_packed_f64_skylake_));
    run_kernel_case("nk_dots_packed_tile_mxfp8e4m3_skylake_", test_dots_packed_tile<mxfp8e4m3_t>, nk_cap_skylake_k,
                    nk_dots_pack_size_mxfp8e4m3_skylake, nk_dots_pack_mxfp8e4m3_skylake,
                    without_workspace(nk_dots_packed_mxfp8e4m3_skylake_));
#endif
#if NUMKONG_TARGET_ICELAKE
    run_kernel_case("nk_dots_packed_tile_i8_icelake_", test_dots_packed_tile<i8_t>, nk_cap_icelake_k,
                    nk_dots_pack_size_i8_icelake, nk_dots_pack_i8_icelake,
                    without_workspace(nk_dots_packed_i8_icelake_));
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
    run_kernel_case("nk_dots_packed_tile_bf16_sapphireamx_", test_dots_packed_tile<bf16_t>, nk_cap_sapphireamx_k,
                    nk_dots_pack_size_bf16_sapphireamx, nk_dots_pack_bf16_sapphireamx,
                    nk_dots_packed_bf16_sapphireamx_);
    run_kernel_case("nk_dots_packed_tile_i8_sapphireamx_", test_dots_packed_tile<i8_t>, nk_cap_sapphireamx_k,
                    nk_dots_pack_size_i8_sapphireamx, nk_dots_pack_i8_sapphireamx, nk_dots_packed_i8_sapphireamx_);
    run_kernel_case("nk_dots_packed_tile_mxfp4_sapphireamx_", test_dots_packed_tile<mxfp4_t>, nk_cap_sapphireamx_k,
                    nk_dots_pack_size_mxfp4_sapphireamx, nk_dots_pack_mxfp4_sapphireamx,
                    nk_dots_packed_mxfp4_sapphireamx_);
#endif
#if NUMKONG_TARGET_GRANITEAMX
    run_kernel_case("nk_dots_packed_tile_f16_graniteamx_", test_dots_packed_tile<f16_t>, nk_cap_graniteamx_k,
                    nk_dots_pack_size_f16_graniteamx, nk_dots_pack_f16_graniteamx, nk_dots_packed_f16_graniteamx_);
#endif
#if NUMKONG_TARGET_NEONBFDOT
    run_kernel_case("nk_dots_packed_tile_bf16_neonbfdot_", test_dots_packed_tile<bf16_t>, nk_cap_neonbfdot_k,
                    nk_dots_pack_size_bf16_neonbfdot, nk_dots_pack_bf16_neonbfdot, nk_dots_packed_bf16_neonbfdot_);
#endif
#if NUMKONG_TARGET_SME
    run_kernel_case("nk_dots_packed_tile_bf16_sme_", test_dots_packed_tile<bf16_t>, nk_cap_sme_k,
                    nk_dots_pack_size_bf16_sme, nk_dots_pack_bf16_sme, nk_dots_packed_bf16_sme_);
    run_kernel_case("nk_dots_packed_tile_i8_sme_", test_dots_packed_tile<i8_t>, nk_cap_sme_k, nk_dots_pack_size_i8_sme,
                    nk_dots_pack_i8_sme, nk_dots_packed_i8_sme_);
#endif
#if NUMKONG_TARGET_SMEF64
    run_kernel_case("nk_dots_packed_tile_f32_smef64_", test_dots_packed_tile<f32_t>, nk_cap_smef64_k,
                    nk_dots_pack_size_f32_smef64, nk_dots_pack_f32_smef64, nk_dots_packed_f32_smef64_);
    run_kernel_case("nk_dots_packed_tile_f64_smef64_", test_dots_packed_tile<f64_t>, nk_cap_smef64_k,
                    nk_dots_pack_size_f64_smef64, nk_dots_pack_f64_smef64, nk_dots_packed_f64_smef64_);
#endif
#if NUMKONG_TARGET_SMEBI32
    run_kernel_case("nk_dots_packed_tile_u1_smebi32_", test_dots_packed_tile<u1x8_t>, nk_cap_smebi32_k,
                    nk_dots_pack_size_u1_smebi32, nk_dots_pack_u1_smebi32, nk_dots_packed_u1_smebi32_);
#endif
#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_dots_packed_tile_f32_rvv_", test_dots_packed_tile<f32_t>, nk_cap_rvv_k,
                    nk_dots_pack_size_f32_rvv, nk_dots_pack_f32_rvv, nk_dots_packed_f32_rvv_);
    run_kernel_case("nk_dots_packed_tile_i8_rvv_", test_dots_packed_tile<i8_t>, nk_cap_rvv_k, nk_dots_pack_size_i8_rvv,
                    nk_dots_pack_i8_rvv, nk_dots_packed_i8_rvv_);
#endif
#if NUMKONG_TARGET_POWERMMA
    run_kernel_case("nk_dots_packed_tile_bf16_powermma_", test_dots_packed_tile<bf16_t>, nk_cap_powermma_k,
                    nk_dots_pack_size_bf16_powermma, nk_dots_pack_bf16_powermma, nk_dots_packed_bf16_powermma_);
    run_kernel_case("nk_dots_packed_tile_i8_powermma_", test_dots_packed_tile<i8_t>, nk_cap_powermma_k,
                    nk_dots_pack_size_i8_powermma, nk_dots_pack_i8_powermma, nk_dots_packed_i8_powermma_);
#endif
}

int main(int argc, char **argv) {
    start_test_run(argc, argv);
    machine_t const machine = probe_machine();
    print(test_run.settings);
    [[maybe_unused]] nk_status_t const configured = nk_configure_thread_cpu(machine.detected); // Also enables AMX

    run_dispatch_cases();
    run_dots_packed_cases();
    run_cross_serial_cases();
    run_shapes_fast_math_cases();
    run_cross_x8664_cases();
    run_cross_x8664amx_cases();
    run_cross_arm64_cases();
    run_cross_riscv64_cases();
    run_cross_ppc64_cases();
    run_cross_loongarch64_cases();
    run_cross_wasm_cases();
    return finish_test_run();
}
