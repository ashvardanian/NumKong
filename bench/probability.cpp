/**
 *  @file bench/probability.cpp
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief KL-divergence and Jensen-Shannon distance benchmarks.
 */

#include "numkong/probability.h" // `nk_kullbackleibler_f64_serial`

#include "harness.hpp" // `run_dense`

namespace ashvardanian::numkong::bench {

void bench_probability(bench_settings_t const &env) {
    constexpr nk_dtype_t f32_k = nk_f32_k;
    constexpr nk_dtype_t f16_k = nk_f16_k;
    constexpr nk_dtype_t bf16_k = nk_bf16_k;
    constexpr nk_dtype_t f64_k = nk_f64_k;

#if NUMKONG_TARGET_NEON
    if (section(env, "Probability Divergences NEON", nk_cap_neon_k)) {
        run_dense<f32_k>(env, "kullbackleibler_f32_neon", nk_kullbackleibler_f32_neon);
        run_dense<f32_k>(env, "jensenshannon_f32_neon", nk_jensenshannon_f32_neon);
        run_dense<f64_k>(env, "kullbackleibler_f64_neon", nk_kullbackleibler_f64_neon);
        run_dense<f64_k>(env, "jensenshannon_f64_neon", nk_jensenshannon_f64_neon);
        run_dense<f16_k>(env, "kullbackleibler_f16_neon", nk_kullbackleibler_f16_neon);
        run_dense<f16_k>(env, "jensenshannon_f16_neon", nk_jensenshannon_f16_neon);
    }
#endif

#if NUMKONG_TARGET_HASWELL
    if (section(env, "Probability Divergences Haswell", nk_cap_haswell_k)) {
        run_dense<f32_k>(env, "kullbackleibler_f32_haswell", nk_kullbackleibler_f32_haswell);
        run_dense<f32_k>(env, "jensenshannon_f32_haswell", nk_jensenshannon_f32_haswell);
        run_dense<f16_k>(env, "kullbackleibler_f16_haswell", nk_kullbackleibler_f16_haswell);
        run_dense<f16_k>(env, "jensenshannon_f16_haswell", nk_jensenshannon_f16_haswell);
        run_dense<f64_k>(env, "kullbackleibler_f64_haswell", nk_kullbackleibler_f64_haswell);
        run_dense<f64_k>(env, "jensenshannon_f64_haswell", nk_jensenshannon_f64_haswell);
    }
#endif

#if NUMKONG_TARGET_SKYLAKE
    if (section(env, "Probability Divergences Skylake", nk_cap_skylake_k)) {
        run_dense<f32_k>(env, "kullbackleibler_f32_skylake", nk_kullbackleibler_f32_skylake);
        run_dense<f32_k>(env, "jensenshannon_f32_skylake", nk_jensenshannon_f32_skylake);
        run_dense<f64_k>(env, "kullbackleibler_f64_skylake", nk_kullbackleibler_f64_skylake);
        run_dense<f64_k>(env, "jensenshannon_f64_skylake", nk_jensenshannon_f64_skylake);
        run_dense<f16_k>(env, "kullbackleibler_f16_skylake", nk_kullbackleibler_f16_skylake);
        run_dense<f16_k>(env, "jensenshannon_f16_skylake", nk_jensenshannon_f16_skylake);
    }
#endif

#if NUMKONG_TARGET_RVV
    if (section(env, "Probability Divergences RVV", nk_cap_rvv_k)) {
        run_dense<f32_k>(env, "kullbackleibler_f32_rvv", nk_kullbackleibler_f32_rvv);
        run_dense<f32_k>(env, "jensenshannon_f32_rvv", nk_jensenshannon_f32_rvv);
        run_dense<f64_k>(env, "kullbackleibler_f64_rvv", nk_kullbackleibler_f64_rvv);
        run_dense<f64_k>(env, "jensenshannon_f64_rvv", nk_jensenshannon_f64_rvv);
        run_dense<f16_k>(env, "kullbackleibler_f16_rvv", nk_kullbackleibler_f16_rvv);
        run_dense<f16_k>(env, "jensenshannon_f16_rvv", nk_jensenshannon_f16_rvv);
        run_dense<bf16_k>(env, "kullbackleibler_bf16_rvv", nk_kullbackleibler_bf16_rvv);
        run_dense<bf16_k>(env, "jensenshannon_bf16_rvv", nk_jensenshannon_bf16_rvv);
    }
#endif
    // Serial fallbacks
    section(env, "Probability Divergences Serial", nk_cap_serial_k);
    run_dense<bf16_k>(env, "kullbackleibler_bf16_serial", nk_kullbackleibler_bf16_serial);
    run_dense<bf16_k>(env, "jensenshannon_bf16_serial", nk_jensenshannon_bf16_serial);
    run_dense<f16_k>(env, "kullbackleibler_f16_serial", nk_kullbackleibler_f16_serial);
    run_dense<f16_k>(env, "jensenshannon_f16_serial", nk_jensenshannon_f16_serial);
    run_dense<f32_k>(env, "kullbackleibler_f32_serial", nk_kullbackleibler_f32_serial);
    run_dense<f32_k>(env, "jensenshannon_f32_serial", nk_jensenshannon_f32_serial);
    run_dense<f64_k>(env, "kullbackleibler_f64_serial", nk_kullbackleibler_f64_serial);
    run_dense<f64_k>(env, "jensenshannon_f64_serial", nk_jensenshannon_f64_serial);
}

} // namespace ashvardanian::numkong::bench
