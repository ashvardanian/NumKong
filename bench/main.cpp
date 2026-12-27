/**
 *  @file bench/main.cpp
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief NumKong C++ benchmark suite, main entry point.
 *
 *  Comprehensive benchmarks for NumKong SIMD-optimized functions measuring throughput performance.
 *  Run the benchmarks with:
 *
 *  @code{.sh}
 *  cmake -B build_release -D NUMKONG_BUILD_BENCH=1
 *  cmake --build build_release
 *  build_release/numkong_bench
 *  @endcode
 *
 *  The variables it reads are listed in `harness.hpp`.
 */

#include <fmt/format.h> // `fmt::println`

#include "numkong/capabilities.h" // `nk_status_t`

#include "harness.hpp" // `bench_settings_t`

using namespace ashvardanian::numkong::bench;

/** The devices @c NUMWARS_DEVICES names, or the first of each vendor found when it is unset. */
static std::vector<gpu_t> selected_devices(bench_settings_t const &env) {
    std::vector<gpu_t> found;
    if constexpr (NUMKONG_HEADER_ONLY) {
        if (env.devices) {
            fmt::println(stderr, "This header-only executable accepts only CPU workloads");
            std::exit(1);
        }
        return found;
    }
    nk_capability_t enabled = 0;
    if (!env.devices) {
        for (gpu_vendor_t const &vendor : gpu_vendors)
            if (vendor.enabled(0, &enabled) == nk_success_k) found.push_back({vendor, 0});
        return found;
    }
    for (gpu_t const &gpu : *env.devices)
        if (nk_status_t const status = gpu.vendor.enabled(gpu.ordinal, &enabled); status != nk_success_k) {
            fmt::println(stderr, "{}:{}: {}", gpu.vendor.name, gpu.ordinal, nk_status_name(status));
            std::exit(1);
        }
    return *env.devices;
}

static nk::status_t bench_device(bench_settings_t const &env, gpu_t const &gpu) {
    nk_capability_t capabilities = 0;
    if (nk_status_t const status = gpu.vendor.enabled(gpu.ordinal, &capabilities); status != nk_success_k)
        return static_cast<nk::status_t>(status);
    fmt::println("- {}:{}: {}", gpu.vendor.name, gpu.ordinal, capability_names_t {capabilities});
    switch (gpu.vendor.capability) {
    case nk_cap_cuda_k: return bench_cross_cuda(env, gpu.ordinal);
    case nk_cap_rocm_k: return bench_cross_rocm(env, gpu.ordinal);
    case nk_cap_metal_k: return bench_cross_metal(env, gpu.ordinal);
    default: return nk::status_t::missing_gpu_k;
    }
}

int main(int argc, char **argv) {
    bench_settings_t const env = read_bench_settings(argc, argv);
    machine_t const machine = probe_machine();
    auto const devices = selected_devices(env);
    [[maybe_unused]] nk_status_t const configured = nk_configure_thread_cpu(machine.detected); // Also enables AMX

#if NUMKONG_COMPARE_TO_MKL
    mkl_set_num_threads(1);
#elif NUMKONG_COMPARE_TO_BLAS
    if (openblas_set_num_threads) openblas_set_num_threads(1);
#endif // NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_BLAS

    print(machine);
    print(env);
    fmt::println("");

    // Run all benchmarks from split files
    bench_dot(env);
    bench_spatial(env);
    bench_set(env);
    bench_curved(env);
    bench_probability(env);
    bench_each(env);
    bench_trigonometry(env);
    bench_geospatial(env);
    bench_shapes(env);
    bench_sparse(env);
    bench_sparse_dot(env);
    bench_cast(env);
    bench_reduce(env);
    bench_maxsim(env);

    // Cross/batch benchmarks, ISA-family files for parallel compilation
    bench_cross_serial(env);
    bench_cross_x8664(env);
    bench_cross_arm64(env);
    bench_cross_blas(env);
    bench_cross_riscv64(env);
    bench_cross_ppc64(env);
    bench_cross_wasm(env);
    bench_cross_loongarch64(env);
    for (gpu_t const &gpu : devices)
        if (auto const status = bench_device(env, gpu); nk::failed(status)) {
            fmt::println(stderr, "{}:{}: {}", gpu.vendor.name, gpu.ordinal, nk::status_name(status));
            return 1;
        }
    return 0;
}
