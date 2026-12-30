/**
 *  @file bench/each.cpp
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief Elementwise operations benchmarks, fma, blend, sum, scale.
 */

#include <cstring> // `std::memset`

#include "numkong/capabilities.h" // `nk_kernel_kind_t`, `nk_status_t`
#include "numkong/each.h"         // `nk_each_scale_f64_serial`

#include "cross.hpp" // `run_each`

namespace ashvardanian::numkong::bench {

#if NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE

nk_status_t add_f32_with_blas(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result, nk_stream_t) {
    int const ni = static_cast<int>(n);
    cblas_scopy(ni, a, 1, result, 1);
    cblas_saxpy(ni, 1.0f, b, 1, result, 1);
    return nk_success_k;
}

nk_status_t add_f64_with_blas(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result, nk_stream_t) {
    int const ni = static_cast<int>(n);
    cblas_dcopy(ni, a, 1, result, 1);
    cblas_daxpy(ni, 1.0, b, 1, result, 1);
    return nk_success_k;
}

nk_status_t blend_f32_with_blas(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t const *alpha,
                                nk_f32_t const *beta, nk_f32_t *result, nk_stream_t) {
    int const ni = static_cast<int>(n);
    std::memset(result, 0, n * sizeof(nk_f32_t));
    if (*alpha != 0) cblas_saxpy(ni, *alpha, a, 1, result, 1);
    if (*beta != 0) cblas_saxpy(ni, *beta, b, 1, result, 1);
    return nk_success_k;
}

nk_status_t blend_f64_with_blas(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t const *alpha,
                                nk_f64_t const *beta, nk_f64_t *result, nk_stream_t) {
    int const ni = static_cast<int>(n);
    std::memset(result, 0, n * sizeof(nk_f64_t));
    if (*alpha != 0) cblas_daxpy(ni, *alpha, a, 1, result, 1);
    if (*beta != 0) cblas_daxpy(ni, *beta, b, 1, result, 1);
    return nk_success_k;
}

#endif // NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE

/** Rows of one training batch the gradient benchmarks time at once, the token count PyTorch's
 *  matching backward is measured at. */
inline constexpr std::size_t training_rows_k = 4096;

/** Times the SwiGLU gradients over @p rows rows of @p columns gate and up values; @c bytes counts
 *  both inputs, the output gradient and both gradients once. */
template <nk_dtype_t input_dtype_, typename kernel_type_>
void measure_swiglu_gradients(loop_t &loop, bench_settings_t const &env, host_backend_t backend, kernel_type_ kernel,
                              std::size_t rows, std::size_t columns) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using inputs_t = nk::vector<input_t, host_backend_t::allocator<input_t>>;
    using gradients_t = nk::vector<nk::f32_t, host_backend_t::allocator<nk::f32_t>>;
    std::size_t const count = rows * columns, input_stride = columns * sizeof(typename input_t::raw_t);
    std::size_t const gradient_stride = columns * sizeof(nk_f32_t);
    std::size_t const set_bytes = count * (2 * sizeof(typename input_t::raw_t) + 3 * sizeof(nk_f32_t));
    std::vector<std::array<inputs_t, 2>> inputs(backend.input_sets(bytes_t {set_bytes}));
    std::vector<std::array<gradients_t, 3>> gradients(inputs.size());
    for (std::size_t set = 0; set != inputs.size(); ++set) {
        auto [gate, gate_status] = random_upload<input_dtype_>(backend, count, env.seed);
        auto [up, up_status] = random_upload<input_dtype_>(backend, count, env.seed + 1);
        auto [y_gradient, y_gradient_status] = random_upload<nk_f32_k>(backend, count, env.seed + 2);
        auto [gate_gradient, gate_gradient_status] = random_upload<nk_f32_k>(backend, count, env.seed + 3);
        auto [up_gradient, up_gradient_status] = random_upload<nk_f32_k>(backend, count, env.seed + 4);
        if (!nk::succeeded(gate_status) || !nk::succeeded(up_status) || !nk::succeeded(y_gradient_status) ||
            !nk::succeeded(gate_gradient_status) || !nk::succeeded(up_gradient_status))
            return loop.skip("set allocation failed");
        inputs[set] = {std::move(gate), std::move(up)};
        gradients[set] = {std::move(y_gradient), std::move(gate_gradient), std::move(up_gradient)};
    }
    bool const timed = time_rotating(loop, backend, inputs.size(), [&](std::size_t index) {
        return backend.call(kernel, inputs[index][0].raw_values_data(), inputs[index][1].raw_values_data(),
                            gradients[index][0].raw_values_data(), gradients[index][1].raw_values_data(),
                            gradients[index][2].raw_values_data(), rows, columns, input_stride, input_stride,
                            gradient_stride, gradient_stride, gradient_stride, 1.0f, 1.0f);
    });
    if (timed) loop.byte_rate(double(set_bytes));
}

template <nk_dtype_t input_dtype_, typename kernel_type_>
void run_swiglu_gradients(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel) {
    run_benchmark(env, token_rows_name(name, training_rows_k, env.batch_per_core),
                  measure_swiglu_gradients<input_dtype_, kernel_type_ *>, host_backend_t {}, kernel, training_rows_k,
                  env.batch_per_core);
}

/** Times the RMSNorm gradients over @p rows rows of @p columns values, one group with a unit γ
 *  each, into one partial of the gain's gradient; @c bytes counts the input, the output gradient
 *  and the input gradient once. */
template <nk_dtype_t input_dtype_, typename kernel_type_>
void measure_rmsnorm_gradients(loop_t &loop, bench_settings_t const &env, host_backend_t backend, kernel_type_ kernel,
                               std::size_t rows, std::size_t columns) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using inputs_t = nk::vector<input_t, host_backend_t::allocator<input_t>>;
    using gradients_t = nk::vector<nk::f32_t, host_backend_t::allocator<nk::f32_t>>;
    std::size_t const count = rows * columns, input_stride = columns * sizeof(typename input_t::raw_t);
    std::size_t const gradient_stride = columns * sizeof(nk_f32_t);
    std::vector<nk::f32_t> const ones(columns, nk::f32_t(1.0f));
    auto [gamma, gamma_status] = upload(backend, ones.data(), columns);
    auto [gamma_gradient, gamma_gradient_status] = upload(backend, ones.data(), columns);
    if (!nk::succeeded(gamma_status) || !nk::succeeded(gamma_gradient_status))
        return loop.skip("gamma allocation failed");
    std::size_t const set_bytes = count * (sizeof(typename input_t::raw_t) + 2 * sizeof(nk_f32_t));
    std::vector<inputs_t> inputs(backend.input_sets(bytes_t {set_bytes}));
    std::vector<std::array<gradients_t, 2>> gradients(inputs.size());
    for (std::size_t set = 0; set != inputs.size(); ++set) {
        auto [x, x_status] = random_upload<input_dtype_>(backend, count, env.seed);
        auto [y_gradient, y_gradient_status] = random_upload<nk_f32_k>(backend, count, env.seed + 1);
        auto [x_gradient, x_gradient_status] = random_upload<nk_f32_k>(backend, count, env.seed + 2);
        if (!nk::succeeded(x_status) || !nk::succeeded(y_gradient_status) || !nk::succeeded(x_gradient_status))
            return loop.skip("set allocation failed");
        inputs[set] = std::move(x);
        gradients[set] = {std::move(y_gradient), std::move(x_gradient)};
    }
    bool const timed = time_rotating(loop, backend, inputs.size(), [&](std::size_t index) {
        return backend.call(kernel, inputs[index].raw_values_data(), gamma.raw_values_data(),
                            gradients[index][0].raw_values_data(), gradients[index][1].raw_values_data(),
                            gamma_gradient.raw_values_data(), rows, std::size_t(1), columns, input_stride,
                            gradient_stride, gradient_stride, 1e-6f);
    });
    if (timed) loop.byte_rate(double(set_bytes));
}

template <nk_dtype_t input_dtype_, typename kernel_type_>
void run_rmsnorm_gradients(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel) {
    run_benchmark(env, token_rows_name(name, training_rows_k, env.batch_per_core),
                  measure_rmsnorm_gradients<input_dtype_, kernel_type_ *>, host_backend_t {}, kernel, training_rows_k,
                  env.batch_per_core);
}

/** Times the cross-entropy losses and logits gradient over @p rows rows of @p classes logits;
 *  @c bytes counts the logits and their gradient once. */
template <nk_dtype_t input_dtype_, typename kernel_type_>
void measure_crossentropy(loop_t &loop, bench_settings_t const &env, host_backend_t backend, kernel_type_ kernel,
                          std::size_t rows, std::size_t classes) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using inputs_t = nk::vector<input_t, host_backend_t::allocator<input_t>>;
    using gradients_t = nk::vector<nk::f32_t, host_backend_t::allocator<nk::f32_t>>;
    std::size_t const count = rows * classes, logits_stride = classes * sizeof(typename input_t::raw_t);
    std::vector<nk::u32_t> host_targets(rows);
    for (std::size_t row = 0; row != rows; ++row) host_targets[row] = nk::u32_t(nk_u32_t(row * 7919 % classes));
    auto [targets, targets_status] = upload(backend, host_targets.data(), rows);
    auto [losses, losses_status] = random_upload<nk_f32_k>(backend, rows, env.seed);
    auto [log_sum_exp, log_sum_exp_status] = random_upload<nk_f32_k>(backend, rows, env.seed);
    if (!nk::succeeded(targets_status) || !nk::succeeded(losses_status) || !nk::succeeded(log_sum_exp_status))
        return loop.skip("row allocation failed");
    std::size_t const set_bytes = count * (sizeof(typename input_t::raw_t) + sizeof(nk_f32_t));
    std::vector<inputs_t> logits(backend.input_sets(bytes_t {set_bytes}));
    std::vector<gradients_t> gradients(logits.size());
    for (std::size_t set = 0; set != logits.size(); ++set) {
        auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
        auto [gradient, gradient_status] = random_upload<nk_f32_k>(backend, count, env.seed + 1);
        if (!nk::succeeded(upload_status) || !nk::succeeded(gradient_status)) return loop.skip("set allocation failed");
        logits[set] = std::move(uploaded);
        gradients[set] = std::move(gradient);
    }
    bool const timed = time_rotating(loop, backend, logits.size(), [&](std::size_t index) {
        return backend.call(kernel, logits[index].raw_values_data(), targets.raw_values_data(),
                            losses.raw_values_data(), log_sum_exp.raw_values_data(), gradients[index].raw_values_data(),
                            rows, classes, logits_stride, classes * sizeof(nk_f32_t), 1.0f / rows);
    });
    if (timed) loop.byte_rate(double(set_bytes));
}

template <nk_dtype_t input_dtype_, typename kernel_type_>
void run_crossentropy(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel) {
    run_benchmark(env, token_rows_name(name, training_rows_k, env.batch_per_core),
                  measure_crossentropy<input_dtype_, kernel_type_ *>, host_backend_t {}, kernel, training_rows_k,
                  env.batch_per_core);
}

void bench_each(bench_settings_t const &env) {
    constexpr nk_dtype_t i8_k = nk_i8_k;
    constexpr nk_dtype_t u8_k = nk_u8_k;
    constexpr nk_dtype_t i16_k = nk_i16_k;
    constexpr nk_dtype_t u16_k = nk_u16_k;
    constexpr nk_dtype_t i32_k = nk_i32_k;
    constexpr nk_dtype_t u32_k = nk_u32_k;
    constexpr nk_dtype_t i64_k = nk_i64_k;
    constexpr nk_dtype_t u64_k = nk_u64_k;
    constexpr nk_dtype_t f64_k = nk_f64_k;
    constexpr nk_dtype_t f32_k = nk_f32_k;
    constexpr nk_dtype_t f16_k = nk_f16_k;
    constexpr nk_dtype_t bf16_k = nk_bf16_k;
    constexpr nk_dtype_t e2m3_k = nk_e2m3_k;
    constexpr nk_dtype_t e3m2_k = nk_e3m2_k;
    constexpr nk_dtype_t e4m3_k = nk_e4m3_k;
    constexpr nk_dtype_t e5m2_k = nk_e5m2_k;
    constexpr nk_dtype_t f32c_k = nk_f32c_k;
    constexpr nk_dtype_t f64c_k = nk_f64c_k;

    constexpr nk_kernel_kind_t fma_k = nk_kernel_each_fma_k;
    constexpr nk_kernel_kind_t blend_k = nk_kernel_each_blend_k;
    constexpr nk_kernel_kind_t add_k = nk_kernel_each_add_k;
    constexpr nk_kernel_kind_t scale_k = nk_kernel_each_scale_k;

#if NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE
    section(env, "Elementwise Operations External Baselines", nk_cap_serial_k);
    run_each<f32_k, add_k>(env, "each_add_f32_with_blas", add_f32_with_blas);
    run_each<f32_k, blend_k>(env, "each_blend_f32_with_blas", blend_f32_with_blas);
    run_each<f64_k, add_k>(env, "each_add_f64_with_blas", add_f64_with_blas);
    run_each<f64_k, blend_k>(env, "each_blend_f64_with_blas", blend_f64_with_blas);
#endif // NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE

#if NUMKONG_TARGET_NEON
    if (section(env, "Elementwise Operations NEON", nk_cap_neon_k)) {
        // f64
        run_each<f64_k, add_k>(env, "each_add_f64_neon", nk_each_add_f64_neon);
        run_each<f64_k, scale_k>(env, "each_scale_f64_neon", nk_each_scale_f64_neon);
        run_each<f64_k, blend_k>(env, "each_blend_f64_neon", nk_each_blend_f64_neon);
        run_each<f64_k, fma_k>(env, "each_fma_f64_neon", nk_each_fma_f64_neon);
        // f32
        run_each<f32_k, add_k>(env, "each_add_f32_neon", nk_each_add_f32_neon);
        run_each<f32_k, scale_k>(env, "each_scale_f32_neon", nk_each_scale_f32_neon);
        run_each<f32_k, blend_k>(env, "each_blend_f32_neon", nk_each_blend_f32_neon);
        run_each<f32_k, fma_k>(env, "each_fma_f32_neon", nk_each_fma_f32_neon);
        run_swiglu<f32_k>(env, "each_swiglu_f32_neon", nk_each_swiglu_f32_neon);
        run_rmsnorm<f32_k>(env, "each_rmsnorm_f32_neon", nk_each_rmsnorm_f32_neon);
        // f16, bf16
        run_each<f16_k, scale_k>(env, "each_scale_f16_neon", nk_each_scale_f16_neon);
        run_each<f16_k, blend_k>(env, "each_blend_f16_neon", nk_each_blend_f16_neon);
        run_each<f16_k, fma_k>(env, "each_fma_f16_neon", nk_each_fma_f16_neon);
        run_swiglu<f16_k>(env, "each_swiglu_f16_neon", nk_each_swiglu_f16_neon);
        run_swiglu<bf16_k>(env, "each_swiglu_bf16_neon", nk_each_swiglu_bf16_neon);
        run_rmsnorm<f16_k>(env, "each_rmsnorm_f16_neon", nk_each_rmsnorm_f16_neon);
        run_rmsnorm<bf16_k>(env, "each_rmsnorm_bf16_neon", nk_each_rmsnorm_bf16_neon);
        // e4m3
        run_each<e4m3_k, add_k>(env, "each_add_e4m3_neon", nk_each_add_e4m3_neon);
        run_each<e4m3_k, scale_k>(env, "each_scale_e4m3_neon", nk_each_scale_e4m3_neon);
        run_each<e4m3_k, blend_k>(env, "each_blend_e4m3_neon", nk_each_blend_e4m3_neon);
        run_each<e4m3_k, fma_k>(env, "each_fma_e4m3_neon", nk_each_fma_e4m3_neon);
        run_swiglu<e4m3_k>(env, "each_swiglu_e4m3_neon", nk_each_swiglu_e4m3_neon);
        run_rmsnorm<e4m3_k>(env, "each_rmsnorm_e4m3_neon", nk_each_rmsnorm_e4m3_neon);
        run_rmsnorm<f32_k, bf16_k>(env, "each_rmscast_bf16_neon", nk_each_rmscast_bf16_neon);
        run_swiglu_gradients<f32_k>(env, "each_swiglu_gradients_f32_neon", nk_each_swiglu_gradients_f32_neon);
        run_swiglu_gradients<f16_k>(env, "each_swiglu_gradients_f16_neon", nk_each_swiglu_gradients_f16_neon);
        run_swiglu_gradients<bf16_k>(env, "each_swiglu_gradients_bf16_neon", nk_each_swiglu_gradients_bf16_neon);
        run_rmsnorm_gradients<f32_k>(env, "each_rmsnorm_gradients_f32_neon", nk_each_rmsnorm_gradients_f32_neon);
        run_rmsnorm_gradients<f16_k>(env, "each_rmsnorm_gradients_f16_neon", nk_each_rmsnorm_gradients_f16_neon);
        run_rmsnorm_gradients<bf16_k>(env, "each_rmsnorm_gradients_bf16_neon", nk_each_rmsnorm_gradients_bf16_neon);
        run_crossentropy<f32_k>(env, "each_crossentropy_f32_neon", nk_each_crossentropy_f32_neon);
        run_crossentropy<bf16_k>(env, "each_crossentropy_bf16_neon", nk_each_crossentropy_bf16_neon);
        // e5m2
        run_each<e5m2_k, add_k>(env, "each_add_e5m2_neon", nk_each_add_e5m2_neon);
        run_each<e5m2_k, scale_k>(env, "each_scale_e5m2_neon", nk_each_scale_e5m2_neon);
        run_each<e5m2_k, blend_k>(env, "each_blend_e5m2_neon", nk_each_blend_e5m2_neon);
        run_each<e5m2_k, fma_k>(env, "each_fma_e5m2_neon", nk_each_fma_e5m2_neon);
        // e2m3, e3m2
        run_each<e2m3_k, add_k>(env, "each_add_e2m3_neon", nk_each_add_e2m3_neon);
        run_each<e2m3_k, scale_k>(env, "each_scale_e2m3_neon", nk_each_scale_e2m3_neon);
        run_each<e2m3_k, blend_k>(env, "each_blend_e2m3_neon", nk_each_blend_e2m3_neon);
        run_each<e2m3_k, fma_k>(env, "each_fma_e2m3_neon", nk_each_fma_e2m3_neon);
        run_each<e3m2_k, add_k>(env, "each_add_e3m2_neon", nk_each_add_e3m2_neon);
        run_each<e3m2_k, scale_k>(env, "each_scale_e3m2_neon", nk_each_scale_e3m2_neon);
        run_each<e3m2_k, blend_k>(env, "each_blend_e3m2_neon", nk_each_blend_e3m2_neon);
        run_each<e3m2_k, fma_k>(env, "each_fma_e3m2_neon", nk_each_fma_e3m2_neon);
        // u8, i8
        run_each<u8_k, add_k>(env, "each_add_u8_neon", nk_each_add_u8_neon);
        run_each<u8_k, scale_k>(env, "each_scale_u8_neon", nk_each_scale_u8_neon);
        run_each<u8_k, blend_k>(env, "each_blend_u8_neon", nk_each_blend_u8_neon);
        run_each<u8_k, fma_k>(env, "each_fma_u8_neon", nk_each_fma_u8_neon);
        run_each<i8_k, add_k>(env, "each_add_i8_neon", nk_each_add_i8_neon);
        run_each<i8_k, scale_k>(env, "each_scale_i8_neon", nk_each_scale_i8_neon);
        run_each<i8_k, blend_k>(env, "each_blend_i8_neon", nk_each_blend_i8_neon);
        run_each<i8_k, fma_k>(env, "each_fma_i8_neon", nk_each_fma_i8_neon);
        // i16, u16
        run_each<i16_k, add_k>(env, "each_add_i16_neon", nk_each_add_i16_neon);
        run_each<i16_k, scale_k>(env, "each_scale_i16_neon", nk_each_scale_i16_neon);
        run_each<i16_k, fma_k>(env, "each_fma_i16_neon", nk_each_fma_i16_neon);
        run_each<u16_k, add_k>(env, "each_add_u16_neon", nk_each_add_u16_neon);
        run_each<u16_k, scale_k>(env, "each_scale_u16_neon", nk_each_scale_u16_neon);
        run_each<u16_k, fma_k>(env, "each_fma_u16_neon", nk_each_fma_u16_neon);
        // i32, u32
        run_each<i32_k, add_k>(env, "each_add_i32_neon", nk_each_add_i32_neon);
        run_each<i32_k, scale_k>(env, "each_scale_i32_neon", nk_each_scale_i32_neon);
        run_each<i32_k, fma_k>(env, "each_fma_i32_neon", nk_each_fma_i32_neon);
        run_each<u32_k, add_k>(env, "each_add_u32_neon", nk_each_add_u32_neon);
        run_each<u32_k, scale_k>(env, "each_scale_u32_neon", nk_each_scale_u32_neon);
        run_each<u32_k, fma_k>(env, "each_fma_u32_neon", nk_each_fma_u32_neon);
        // i64, u64
        run_each<i64_k, add_k>(env, "each_add_i64_neon", nk_each_add_i64_neon);
        run_each<i64_k, scale_k>(env, "each_scale_i64_neon", nk_each_scale_i64_neon);
        run_each<i64_k, fma_k>(env, "each_fma_i64_neon", nk_each_fma_i64_neon);
        run_each<u64_k, add_k>(env, "each_add_u64_neon", nk_each_add_u64_neon);
        run_each<u64_k, scale_k>(env, "each_scale_u64_neon", nk_each_scale_u64_neon);
        run_each<u64_k, fma_k>(env, "each_fma_u64_neon", nk_each_fma_u64_neon);
        // complex
        run_each<f32c_k, scale_k>(env, "each_scale_f32c_neon", nk_each_scale_f32c_neon);
        run_each<f32c_k, blend_k>(env, "each_blend_f32c_neon", nk_each_blend_f32c_neon);
        run_each<f32c_k, fma_k>(env, "each_fma_f32c_neon", nk_each_fma_f32c_neon);
        run_each<f64c_k, scale_k>(env, "each_scale_f64c_neon", nk_each_scale_f64c_neon);
        run_each<f64c_k, blend_k>(env, "each_blend_f64c_neon", nk_each_blend_f64c_neon);
        run_each<f64c_k, fma_k>(env, "each_fma_f64c_neon", nk_each_fma_f64c_neon);
    }
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONHALF
    if (section(env, "Elementwise Operations NEON HALF", nk_cap_neonhalf_k)) {
        run_each<f16_k, add_k>(env, "each_add_f16_neonhalf", nk_each_add_f16_neonhalf);
    }
#endif // NUMKONG_TARGET_NEONHALF

#if NUMKONG_TARGET_NEONFHM
    if (section(env, "Elementwise Operations NEON FHM", nk_cap_neonfhm_k)) {
        run_each<f16_k, fma_k>(env, "each_fma_f16_neonfhm", nk_each_fma_f16_neonfhm);
        run_each<e4m3_k, add_k>(env, "each_add_e4m3_neonfhm", nk_each_add_e4m3_neonfhm);
        run_each<e4m3_k, fma_k>(env, "each_fma_e4m3_neonfhm", nk_each_fma_e4m3_neonfhm);
        run_each<e5m2_k, add_k>(env, "each_add_e5m2_neonfhm", nk_each_add_e5m2_neonfhm);
        run_each<e5m2_k, fma_k>(env, "each_fma_e5m2_neonfhm", nk_each_fma_e5m2_neonfhm);
    }
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONBFDOT
    if (section(env, "Elementwise Operations NEON BF16", nk_cap_neonbfdot_k)) {
        run_each<bf16_k, add_k>(env, "each_add_bf16_neonbfdot", nk_each_add_bf16_neonbfdot);
        run_each<bf16_k, scale_k>(env, "each_scale_bf16_neonbfdot", nk_each_scale_bf16_neonbfdot);
        run_each<bf16_k, blend_k>(env, "each_blend_bf16_neonbfdot", nk_each_blend_bf16_neonbfdot);
        run_each<bf16_k, fma_k>(env, "each_fma_bf16_neonbfdot", nk_each_fma_bf16_neonbfdot);
    }
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_HASWELL
    if (section(env, "Elementwise Operations Haswell", nk_cap_haswell_k)) {
        // f64
        run_each<f64_k, add_k>(env, "each_add_f64_haswell", nk_each_add_f64_haswell);
        run_each<f64_k, scale_k>(env, "each_scale_f64_haswell", nk_each_scale_f64_haswell);
        run_each<f64_k, blend_k>(env, "each_blend_f64_haswell", nk_each_blend_f64_haswell);
        run_each<f64_k, fma_k>(env, "each_fma_f64_haswell", nk_each_fma_f64_haswell);
        // f32
        run_each<f32_k, add_k>(env, "each_add_f32_haswell", nk_each_add_f32_haswell);
        run_each<f32_k, scale_k>(env, "each_scale_f32_haswell", nk_each_scale_f32_haswell);
        run_each<f32_k, blend_k>(env, "each_blend_f32_haswell", nk_each_blend_f32_haswell);
        run_each<f32_k, fma_k>(env, "each_fma_f32_haswell", nk_each_fma_f32_haswell);
        // f16
        run_each<f16_k, add_k>(env, "each_add_f16_haswell", nk_each_add_f16_haswell);
        run_each<f16_k, scale_k>(env, "each_scale_f16_haswell", nk_each_scale_f16_haswell);
        run_each<f16_k, blend_k>(env, "each_blend_f16_haswell", nk_each_blend_f16_haswell);
        run_each<f16_k, fma_k>(env, "each_fma_f16_haswell", nk_each_fma_f16_haswell);
        // bf16
        run_each<bf16_k, add_k>(env, "each_add_bf16_haswell", nk_each_add_bf16_haswell);
        run_each<bf16_k, scale_k>(env, "each_scale_bf16_haswell", nk_each_scale_bf16_haswell);
        run_each<bf16_k, blend_k>(env, "each_blend_bf16_haswell", nk_each_blend_bf16_haswell);
        run_each<bf16_k, fma_k>(env, "each_fma_bf16_haswell", nk_each_fma_bf16_haswell);
        run_swiglu<f32_k>(env, "each_swiglu_f32_haswell", nk_each_swiglu_f32_haswell);
        run_swiglu<f16_k>(env, "each_swiglu_f16_haswell", nk_each_swiglu_f16_haswell);
        run_swiglu<bf16_k>(env, "each_swiglu_bf16_haswell", nk_each_swiglu_bf16_haswell);
        run_swiglu<e4m3_k>(env, "each_swiglu_e4m3_haswell", nk_each_swiglu_e4m3_haswell);
        run_rmsnorm<f32_k>(env, "each_rmsnorm_f32_haswell", nk_each_rmsnorm_f32_haswell);
        run_rmsnorm<f16_k>(env, "each_rmsnorm_f16_haswell", nk_each_rmsnorm_f16_haswell);
        run_rmsnorm<bf16_k>(env, "each_rmsnorm_bf16_haswell", nk_each_rmsnorm_bf16_haswell);
        run_rmsnorm<e4m3_k>(env, "each_rmsnorm_e4m3_haswell", nk_each_rmsnorm_e4m3_haswell);
        run_rmsnorm<f32_k, bf16_k>(env, "each_rmscast_bf16_haswell", nk_each_rmscast_bf16_haswell);
        run_swiglu_gradients<f32_k>(env, "each_swiglu_gradients_f32_haswell", nk_each_swiglu_gradients_f32_haswell);
        run_swiglu_gradients<f16_k>(env, "each_swiglu_gradients_f16_haswell", nk_each_swiglu_gradients_f16_haswell);
        run_swiglu_gradients<bf16_k>(env, "each_swiglu_gradients_bf16_haswell", nk_each_swiglu_gradients_bf16_haswell);
        run_rmsnorm_gradients<f32_k>(env, "each_rmsnorm_gradients_f32_haswell", nk_each_rmsnorm_gradients_f32_haswell);
        run_rmsnorm_gradients<f16_k>(env, "each_rmsnorm_gradients_f16_haswell", nk_each_rmsnorm_gradients_f16_haswell);
        run_rmsnorm_gradients<bf16_k>(env, "each_rmsnorm_gradients_bf16_haswell",
                                      nk_each_rmsnorm_gradients_bf16_haswell);
        run_crossentropy<f32_k>(env, "each_crossentropy_f32_haswell", nk_each_crossentropy_f32_haswell);
        run_crossentropy<bf16_k>(env, "each_crossentropy_bf16_haswell", nk_each_crossentropy_bf16_haswell);
        // e4m3
        run_each<e4m3_k, add_k>(env, "each_add_e4m3_haswell", nk_each_add_e4m3_haswell);
        run_each<e4m3_k, scale_k>(env, "each_scale_e4m3_haswell", nk_each_scale_e4m3_haswell);
        run_each<e4m3_k, blend_k>(env, "each_blend_e4m3_haswell", nk_each_blend_e4m3_haswell);
        run_each<e4m3_k, fma_k>(env, "each_fma_e4m3_haswell", nk_each_fma_e4m3_haswell);
        // e5m2
        run_each<e5m2_k, add_k>(env, "each_add_e5m2_haswell", nk_each_add_e5m2_haswell);
        run_each<e5m2_k, scale_k>(env, "each_scale_e5m2_haswell", nk_each_scale_e5m2_haswell);
        run_each<e5m2_k, blend_k>(env, "each_blend_e5m2_haswell", nk_each_blend_e5m2_haswell);
        run_each<e5m2_k, fma_k>(env, "each_fma_e5m2_haswell", nk_each_fma_e5m2_haswell);
        // i8, u8
        run_each<i8_k, add_k>(env, "each_add_i8_haswell", nk_each_add_i8_haswell);
        run_each<i8_k, scale_k>(env, "each_scale_i8_haswell", nk_each_scale_i8_haswell);
        run_each<i8_k, blend_k>(env, "each_blend_i8_haswell", nk_each_blend_i8_haswell);
        run_each<i8_k, fma_k>(env, "each_fma_i8_haswell", nk_each_fma_i8_haswell);
        run_each<u8_k, add_k>(env, "each_add_u8_haswell", nk_each_add_u8_haswell);
        run_each<u8_k, scale_k>(env, "each_scale_u8_haswell", nk_each_scale_u8_haswell);
        run_each<u8_k, blend_k>(env, "each_blend_u8_haswell", nk_each_blend_u8_haswell);
        run_each<u8_k, fma_k>(env, "each_fma_u8_haswell", nk_each_fma_u8_haswell);
        // i16, u16
        run_each<i16_k, add_k>(env, "each_add_i16_haswell", nk_each_add_i16_haswell);
        run_each<i16_k, scale_k>(env, "each_scale_i16_haswell", nk_each_scale_i16_haswell);
        run_each<i16_k, fma_k>(env, "each_fma_i16_haswell", nk_each_fma_i16_haswell);
        run_each<u16_k, add_k>(env, "each_add_u16_haswell", nk_each_add_u16_haswell);
        run_each<u16_k, scale_k>(env, "each_scale_u16_haswell", nk_each_scale_u16_haswell);
        run_each<u16_k, fma_k>(env, "each_fma_u16_haswell", nk_each_fma_u16_haswell);
        // i32, u32
        run_each<i32_k, add_k>(env, "each_add_i32_haswell", nk_each_add_i32_haswell);
        run_each<i32_k, scale_k>(env, "each_scale_i32_haswell", nk_each_scale_i32_haswell);
        run_each<i32_k, fma_k>(env, "each_fma_i32_haswell", nk_each_fma_i32_haswell);
        run_each<u32_k, add_k>(env, "each_add_u32_haswell", nk_each_add_u32_haswell);
        run_each<u32_k, scale_k>(env, "each_scale_u32_haswell", nk_each_scale_u32_haswell);
        run_each<u32_k, fma_k>(env, "each_fma_u32_haswell", nk_each_fma_u32_haswell);
        // complex
        run_each<f32c_k, scale_k>(env, "each_scale_f32c_haswell", nk_each_scale_f32c_haswell);
        run_each<f32c_k, blend_k>(env, "each_blend_f32c_haswell", nk_each_blend_f32c_haswell);
        run_each<f32c_k, fma_k>(env, "each_fma_f32c_haswell", nk_each_fma_f32c_haswell);
        run_each<f64c_k, scale_k>(env, "each_scale_f64c_haswell", nk_each_scale_f64c_haswell);
        run_each<f64c_k, blend_k>(env, "each_blend_f64c_haswell", nk_each_blend_f64c_haswell);
        run_each<f64c_k, fma_k>(env, "each_fma_f64c_haswell", nk_each_fma_f64c_haswell);
    }
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    if (section(env, "Elementwise Operations Skylake", nk_cap_skylake_k)) {
        // f64
        run_each<f64_k, add_k>(env, "each_add_f64_skylake", nk_each_add_f64_skylake);
        run_each<f64_k, scale_k>(env, "each_scale_f64_skylake", nk_each_scale_f64_skylake);
        run_each<f64_k, blend_k>(env, "each_blend_f64_skylake", nk_each_blend_f64_skylake);
        run_each<f64_k, fma_k>(env, "each_fma_f64_skylake", nk_each_fma_f64_skylake);
        // f32
        run_each<f32_k, add_k>(env, "each_add_f32_skylake", nk_each_add_f32_skylake);
        run_each<f32_k, scale_k>(env, "each_scale_f32_skylake", nk_each_scale_f32_skylake);
        run_each<f32_k, blend_k>(env, "each_blend_f32_skylake", nk_each_blend_f32_skylake);
        run_each<f32_k, fma_k>(env, "each_fma_f32_skylake", nk_each_fma_f32_skylake);
        // f16
        run_each<f16_k, scale_k>(env, "each_scale_f16_skylake", nk_each_scale_f16_skylake);
        run_each<f16_k, blend_k>(env, "each_blend_f16_skylake", nk_each_blend_f16_skylake);
        run_each<f16_k, fma_k>(env, "each_fma_f16_skylake", nk_each_fma_f16_skylake);
        // bf16
        run_each<bf16_k, add_k>(env, "each_add_bf16_skylake", nk_each_add_bf16_skylake);
        run_each<bf16_k, scale_k>(env, "each_scale_bf16_skylake", nk_each_scale_bf16_skylake);
        run_each<bf16_k, blend_k>(env, "each_blend_bf16_skylake", nk_each_blend_bf16_skylake);
        run_each<bf16_k, fma_k>(env, "each_fma_bf16_skylake", nk_each_fma_bf16_skylake);
        run_swiglu<f32_k>(env, "each_swiglu_f32_skylake", nk_each_swiglu_f32_skylake);
        run_swiglu<f16_k>(env, "each_swiglu_f16_skylake", nk_each_swiglu_f16_skylake);
        run_swiglu<bf16_k>(env, "each_swiglu_bf16_skylake", nk_each_swiglu_bf16_skylake);
        run_swiglu<e4m3_k>(env, "each_swiglu_e4m3_skylake", nk_each_swiglu_e4m3_skylake);
        run_rmsnorm<f32_k>(env, "each_rmsnorm_f32_skylake", nk_each_rmsnorm_f32_skylake);
        run_rmsnorm<f16_k>(env, "each_rmsnorm_f16_skylake", nk_each_rmsnorm_f16_skylake);
        run_rmsnorm<bf16_k>(env, "each_rmsnorm_bf16_skylake", nk_each_rmsnorm_bf16_skylake);
        run_rmsnorm<e4m3_k>(env, "each_rmsnorm_e4m3_skylake", nk_each_rmsnorm_e4m3_skylake);
        run_rmsnorm<f32_k, bf16_k>(env, "each_rmscast_bf16_skylake", nk_each_rmscast_bf16_skylake);
        run_swiglu_gradients<f32_k>(env, "each_swiglu_gradients_f32_skylake", nk_each_swiglu_gradients_f32_skylake);
        run_swiglu_gradients<f16_k>(env, "each_swiglu_gradients_f16_skylake", nk_each_swiglu_gradients_f16_skylake);
        run_swiglu_gradients<bf16_k>(env, "each_swiglu_gradients_bf16_skylake", nk_each_swiglu_gradients_bf16_skylake);
        run_rmsnorm_gradients<f32_k>(env, "each_rmsnorm_gradients_f32_skylake", nk_each_rmsnorm_gradients_f32_skylake);
        run_rmsnorm_gradients<f16_k>(env, "each_rmsnorm_gradients_f16_skylake", nk_each_rmsnorm_gradients_f16_skylake);
        run_rmsnorm_gradients<bf16_k>(env, "each_rmsnorm_gradients_bf16_skylake",
                                      nk_each_rmsnorm_gradients_bf16_skylake);
        run_crossentropy<f32_k>(env, "each_crossentropy_f32_skylake", nk_each_crossentropy_f32_skylake);
        run_crossentropy<bf16_k>(env, "each_crossentropy_bf16_skylake", nk_each_crossentropy_bf16_skylake);
        // e4m3
        run_each<e4m3_k, add_k>(env, "each_add_e4m3_skylake", nk_each_add_e4m3_skylake);
        run_each<e4m3_k, scale_k>(env, "each_scale_e4m3_skylake", nk_each_scale_e4m3_skylake);
        run_each<e4m3_k, blend_k>(env, "each_blend_e4m3_skylake", nk_each_blend_e4m3_skylake);
        run_each<e4m3_k, fma_k>(env, "each_fma_e4m3_skylake", nk_each_fma_e4m3_skylake);
        // e5m2
        run_each<e5m2_k, add_k>(env, "each_add_e5m2_skylake", nk_each_add_e5m2_skylake);
        run_each<e5m2_k, scale_k>(env, "each_scale_e5m2_skylake", nk_each_scale_e5m2_skylake);
        run_each<e5m2_k, blend_k>(env, "each_blend_e5m2_skylake", nk_each_blend_e5m2_skylake);
        run_each<e5m2_k, fma_k>(env, "each_fma_e5m2_skylake", nk_each_fma_e5m2_skylake);
        // i8, u8
        run_each<i8_k, scale_k>(env, "each_scale_i8_skylake", nk_each_scale_i8_skylake);
        run_each<i8_k, blend_k>(env, "each_blend_i8_skylake", nk_each_blend_i8_skylake);
        run_each<i8_k, fma_k>(env, "each_fma_i8_skylake", nk_each_fma_i8_skylake);
        run_each<u8_k, scale_k>(env, "each_scale_u8_skylake", nk_each_scale_u8_skylake);
        run_each<u8_k, blend_k>(env, "each_blend_u8_skylake", nk_each_blend_u8_skylake);
        run_each<u8_k, fma_k>(env, "each_fma_u8_skylake", nk_each_fma_u8_skylake);
        // i16, u16
        run_each<i16_k, scale_k>(env, "each_scale_i16_skylake", nk_each_scale_i16_skylake);
        run_each<i16_k, fma_k>(env, "each_fma_i16_skylake", nk_each_fma_i16_skylake);
        run_each<u16_k, scale_k>(env, "each_scale_u16_skylake", nk_each_scale_u16_skylake);
        run_each<u16_k, fma_k>(env, "each_fma_u16_skylake", nk_each_fma_u16_skylake);
        // i32, u32
        run_each<i32_k, scale_k>(env, "each_scale_i32_skylake", nk_each_scale_i32_skylake);
        run_each<i32_k, fma_k>(env, "each_fma_i32_skylake", nk_each_fma_i32_skylake);
        run_each<u32_k, scale_k>(env, "each_scale_u32_skylake", nk_each_scale_u32_skylake);
        run_each<u32_k, fma_k>(env, "each_fma_u32_skylake", nk_each_fma_u32_skylake);
        // i64, u64
        run_each<i64_k, scale_k>(env, "each_scale_i64_skylake", nk_each_scale_i64_skylake);
        run_each<i64_k, fma_k>(env, "each_fma_i64_skylake", nk_each_fma_i64_skylake);
        run_each<u64_k, scale_k>(env, "each_scale_u64_skylake", nk_each_scale_u64_skylake);
        run_each<u64_k, fma_k>(env, "each_fma_u64_skylake", nk_each_fma_u64_skylake);
        // complex
        run_each<f32c_k, scale_k>(env, "each_scale_f32c_skylake", nk_each_scale_f32c_skylake);
        run_each<f32c_k, blend_k>(env, "each_blend_f32c_skylake", nk_each_blend_f32c_skylake);
        run_each<f32c_k, fma_k>(env, "each_fma_f32c_skylake", nk_each_fma_f32c_skylake);
        run_each<f64c_k, scale_k>(env, "each_scale_f64c_skylake", nk_each_scale_f64c_skylake);
        run_each<f64c_k, blend_k>(env, "each_blend_f64c_skylake", nk_each_blend_f64c_skylake);
        run_each<f64c_k, fma_k>(env, "each_fma_f64c_skylake", nk_each_fma_f64c_skylake);
    }
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
    if (section(env, "Elementwise Operations Ice Lake", nk_cap_icelake_k)) {
        run_each<i8_k, add_k>(env, "each_add_i8_icelake", nk_each_add_i8_icelake);
        run_each<u8_k, add_k>(env, "each_add_u8_icelake", nk_each_add_u8_icelake);
        run_each<i16_k, add_k>(env, "each_add_i16_icelake", nk_each_add_i16_icelake);
        run_each<u16_k, add_k>(env, "each_add_u16_icelake", nk_each_add_u16_icelake);
        run_each<i32_k, add_k>(env, "each_add_i32_icelake", nk_each_add_i32_icelake);
        run_each<u32_k, add_k>(env, "each_add_u32_icelake", nk_each_add_u32_icelake);
        run_each<i64_k, add_k>(env, "each_add_i64_icelake", nk_each_add_i64_icelake);
        run_each<u64_k, add_k>(env, "each_add_u64_icelake", nk_each_add_u64_icelake);
    }
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA
    if (section(env, "Elementwise Operations Genoa", nk_cap_genoa_k)) {
        run_rmsnorm<bf16_k>(env, "each_rmsnorm_bf16_genoa", nk_each_rmsnorm_bf16_genoa);
        run_rmsnorm<e4m3_k>(env, "each_rmsnorm_e4m3_genoa", nk_each_rmsnorm_e4m3_genoa);
        run_rmsnorm_gradients<bf16_k>(env, "each_rmsnorm_gradients_bf16_genoa", nk_each_rmsnorm_gradients_bf16_genoa);
    }
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_SAPPHIRE
    if (section(env, "Elementwise Operations Sapphire", nk_cap_sapphire_k)) {
        // f16, e4m3
        run_each<f16_k, add_k>(env, "each_add_f16_sapphire", nk_each_add_f16_sapphire);
        run_each<e4m3_k, add_k>(env, "each_add_e4m3_sapphire", nk_each_add_e4m3_sapphire);
    }
#endif // NUMKONG_TARGET_SAPPHIRE

#if NUMKONG_TARGET_RVV
    if (section(env, "Elementwise Operations RVV", nk_cap_rvv_k)) {
        run_each<f64_k, scale_k>(env, "each_scale_f64_rvv", nk_each_scale_f64_rvv);
        run_each<f64_k, fma_k>(env, "each_fma_f64_rvv", nk_each_fma_f64_rvv);
        run_each<f64_k, blend_k>(env, "each_blend_f64_rvv", nk_each_blend_f64_rvv);
        run_each<f32_k, scale_k>(env, "each_scale_f32_rvv", nk_each_scale_f32_rvv);
        run_each<f32_k, fma_k>(env, "each_fma_f32_rvv", nk_each_fma_f32_rvv);
        run_each<f32_k, blend_k>(env, "each_blend_f32_rvv", nk_each_blend_f32_rvv);
        run_each<f16_k, scale_k>(env, "each_scale_f16_rvv", nk_each_scale_f16_rvv);
        run_each<f16_k, fma_k>(env, "each_fma_f16_rvv", nk_each_fma_f16_rvv);
        run_each<f16_k, blend_k>(env, "each_blend_f16_rvv", nk_each_blend_f16_rvv);
        run_each<bf16_k, scale_k>(env, "each_scale_bf16_rvv", nk_each_scale_bf16_rvv);
        run_each<bf16_k, fma_k>(env, "each_fma_bf16_rvv", nk_each_fma_bf16_rvv);
        run_each<bf16_k, blend_k>(env, "each_blend_bf16_rvv", nk_each_blend_bf16_rvv);
        run_each<i8_k, scale_k>(env, "each_scale_i8_rvv", nk_each_scale_i8_rvv);
        run_each<i8_k, fma_k>(env, "each_fma_i8_rvv", nk_each_fma_i8_rvv);
        run_each<i8_k, blend_k>(env, "each_blend_i8_rvv", nk_each_blend_i8_rvv);
        run_each<u8_k, scale_k>(env, "each_scale_u8_rvv", nk_each_scale_u8_rvv);
        run_each<u8_k, fma_k>(env, "each_fma_u8_rvv", nk_each_fma_u8_rvv);
        run_each<u8_k, blend_k>(env, "each_blend_u8_rvv", nk_each_blend_u8_rvv);
    }
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
    if (section(env, "Elementwise Operations V128 Relaxed", nk_cap_v128relaxed_k)) {
        run_each<f32_k, scale_k>(env, "each_scale_f32_v128relaxed", nk_each_scale_f32_v128relaxed);
        run_each<f32_k, blend_k>(env, "each_blend_f32_v128relaxed", nk_each_blend_f32_v128relaxed);
        run_each<f32_k, fma_k>(env, "each_fma_f32_v128relaxed", nk_each_fma_f32_v128relaxed);
        run_each<f16_k, add_k>(env, "each_add_f16_v128relaxed", nk_each_add_f16_v128relaxed);
        run_each<f16_k, scale_k>(env, "each_scale_f16_v128relaxed", nk_each_scale_f16_v128relaxed);
        run_each<f16_k, blend_k>(env, "each_blend_f16_v128relaxed", nk_each_blend_f16_v128relaxed);
        run_each<f16_k, fma_k>(env, "each_fma_f16_v128relaxed", nk_each_fma_f16_v128relaxed);
        run_each<bf16_k, scale_k>(env, "each_scale_bf16_v128relaxed", nk_each_scale_bf16_v128relaxed);
        run_each<bf16_k, blend_k>(env, "each_blend_bf16_v128relaxed", nk_each_blend_bf16_v128relaxed);
        run_each<bf16_k, fma_k>(env, "each_fma_bf16_v128relaxed", nk_each_fma_bf16_v128relaxed);
        run_each<i8_k, scale_k>(env, "each_scale_i8_v128relaxed", nk_each_scale_i8_v128relaxed);
        run_each<i8_k, blend_k>(env, "each_blend_i8_v128relaxed", nk_each_blend_i8_v128relaxed);
        run_each<i8_k, fma_k>(env, "each_fma_i8_v128relaxed", nk_each_fma_i8_v128relaxed);
        run_each<u8_k, scale_k>(env, "each_scale_u8_v128relaxed", nk_each_scale_u8_v128relaxed);
        run_each<u8_k, blend_k>(env, "each_blend_u8_v128relaxed", nk_each_blend_u8_v128relaxed);
        run_each<u8_k, fma_k>(env, "each_fma_u8_v128relaxed", nk_each_fma_u8_v128relaxed);
    }
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_V128
    if (section(env, "Elementwise Operations V128", nk_cap_v128_k)) {
        run_each<f32_k, add_k>(env, "each_add_f32_v128", nk_each_add_f32_v128);
        run_each<bf16_k, add_k>(env, "each_add_bf16_v128", nk_each_add_bf16_v128);
        run_each<i8_k, add_k>(env, "each_add_i8_v128", nk_each_add_i8_v128);
        run_each<u8_k, add_k>(env, "each_add_u8_v128", nk_each_add_u8_v128);
    }
#endif // NUMKONG_TARGET_V128

    // Serial fallbacks — f64
    section(env, "Elementwise Operations Serial", nk_cap_serial_k);
    run_each<f64_k, add_k>(env, "each_add_f64_serial", nk_each_add_f64_serial);
    run_each<f64_k, scale_k>(env, "each_scale_f64_serial", nk_each_scale_f64_serial);
    run_each<f64_k, blend_k>(env, "each_blend_f64_serial", nk_each_blend_f64_serial);
    run_each<f64_k, fma_k>(env, "each_fma_f64_serial", nk_each_fma_f64_serial);
    // Serial fallbacks — f32
    run_each<f32_k, add_k>(env, "each_add_f32_serial", nk_each_add_f32_serial);
    run_each<f32_k, scale_k>(env, "each_scale_f32_serial", nk_each_scale_f32_serial);
    run_each<f32_k, blend_k>(env, "each_blend_f32_serial", nk_each_blend_f32_serial);
    run_each<f32_k, fma_k>(env, "each_fma_f32_serial", nk_each_fma_f32_serial);
    // Serial fallbacks — f16, bf16
    run_each<f16_k, add_k>(env, "each_add_f16_serial", nk_each_add_f16_serial);
    run_each<f16_k, scale_k>(env, "each_scale_f16_serial", nk_each_scale_f16_serial);
    run_each<f16_k, blend_k>(env, "each_blend_f16_serial", nk_each_blend_f16_serial);
    run_each<f16_k, fma_k>(env, "each_fma_f16_serial", nk_each_fma_f16_serial);
    run_each<bf16_k, add_k>(env, "each_add_bf16_serial", nk_each_add_bf16_serial);
    run_each<bf16_k, scale_k>(env, "each_scale_bf16_serial", nk_each_scale_bf16_serial);
    run_each<bf16_k, blend_k>(env, "each_blend_bf16_serial", nk_each_blend_bf16_serial);
    run_each<bf16_k, fma_k>(env, "each_fma_bf16_serial", nk_each_fma_bf16_serial);
    run_swiglu<f32_k>(env, "each_swiglu_f32_serial", nk_each_swiglu_f32_serial);
    run_swiglu<f16_k>(env, "each_swiglu_f16_serial", nk_each_swiglu_f16_serial);
    run_swiglu<bf16_k>(env, "each_swiglu_bf16_serial", nk_each_swiglu_bf16_serial);
    run_swiglu<e4m3_k>(env, "each_swiglu_e4m3_serial", nk_each_swiglu_e4m3_serial);
    run_rmsnorm<f32_k>(env, "each_rmsnorm_f32_serial", nk_each_rmsnorm_f32_serial);
    run_rmsnorm<f16_k>(env, "each_rmsnorm_f16_serial", nk_each_rmsnorm_f16_serial);
    run_rmsnorm<bf16_k>(env, "each_rmsnorm_bf16_serial", nk_each_rmsnorm_bf16_serial);
    run_rmsnorm<e4m3_k>(env, "each_rmsnorm_e4m3_serial", nk_each_rmsnorm_e4m3_serial);
    run_rmsnorm<i32_k, i8_k>(env, "each_rmscast_i8_serial", nk_each_rmscast_i8_serial);
    run_swiglu_gradients<f32_k>(env, "each_swiglu_gradients_f32_serial", nk_each_swiglu_gradients_f32_serial);
    run_swiglu_gradients<f16_k>(env, "each_swiglu_gradients_f16_serial", nk_each_swiglu_gradients_f16_serial);
    run_swiglu_gradients<bf16_k>(env, "each_swiglu_gradients_bf16_serial", nk_each_swiglu_gradients_bf16_serial);
    run_rmsnorm_gradients<f32_k>(env, "each_rmsnorm_gradients_f32_serial", nk_each_rmsnorm_gradients_f32_serial);
    run_rmsnorm_gradients<f16_k>(env, "each_rmsnorm_gradients_f16_serial", nk_each_rmsnorm_gradients_f16_serial);
    run_rmsnorm_gradients<bf16_k>(env, "each_rmsnorm_gradients_bf16_serial", nk_each_rmsnorm_gradients_bf16_serial);
    run_crossentropy<f32_k>(env, "each_crossentropy_f32_serial", nk_each_crossentropy_f32_serial);
    run_crossentropy<bf16_k>(env, "each_crossentropy_bf16_serial", nk_each_crossentropy_bf16_serial);
    // Serial fallbacks — e4m3, e5m2, e2m3, e3m2
    run_each<e4m3_k, add_k>(env, "each_add_e4m3_serial", nk_each_add_e4m3_serial);
    run_each<e4m3_k, scale_k>(env, "each_scale_e4m3_serial", nk_each_scale_e4m3_serial);
    run_each<e4m3_k, blend_k>(env, "each_blend_e4m3_serial", nk_each_blend_e4m3_serial);
    run_each<e4m3_k, fma_k>(env, "each_fma_e4m3_serial", nk_each_fma_e4m3_serial);
    run_each<e5m2_k, add_k>(env, "each_add_e5m2_serial", nk_each_add_e5m2_serial);
    run_each<e5m2_k, scale_k>(env, "each_scale_e5m2_serial", nk_each_scale_e5m2_serial);
    run_each<e5m2_k, blend_k>(env, "each_blend_e5m2_serial", nk_each_blend_e5m2_serial);
    run_each<e5m2_k, fma_k>(env, "each_fma_e5m2_serial", nk_each_fma_e5m2_serial);
    run_each<e2m3_k, add_k>(env, "each_add_e2m3_serial", nk_each_add_e2m3_serial);
    run_each<e2m3_k, scale_k>(env, "each_scale_e2m3_serial", nk_each_scale_e2m3_serial);
    run_each<e2m3_k, blend_k>(env, "each_blend_e2m3_serial", nk_each_blend_e2m3_serial);
    run_each<e2m3_k, fma_k>(env, "each_fma_e2m3_serial", nk_each_fma_e2m3_serial);
    run_each<e3m2_k, add_k>(env, "each_add_e3m2_serial", nk_each_add_e3m2_serial);
    run_each<e3m2_k, scale_k>(env, "each_scale_e3m2_serial", nk_each_scale_e3m2_serial);
    run_each<e3m2_k, blend_k>(env, "each_blend_e3m2_serial", nk_each_blend_e3m2_serial);
    run_each<e3m2_k, fma_k>(env, "each_fma_e3m2_serial", nk_each_fma_e3m2_serial);
    // Serial fallbacks — i8, u8
    run_each<i8_k, add_k>(env, "each_add_i8_serial", nk_each_add_i8_serial);
    run_each<i8_k, scale_k>(env, "each_scale_i8_serial", nk_each_scale_i8_serial);
    run_each<i8_k, blend_k>(env, "each_blend_i8_serial", nk_each_blend_i8_serial);
    run_each<i8_k, fma_k>(env, "each_fma_i8_serial", nk_each_fma_i8_serial);
    run_each<u8_k, add_k>(env, "each_add_u8_serial", nk_each_add_u8_serial);
    run_each<u8_k, scale_k>(env, "each_scale_u8_serial", nk_each_scale_u8_serial);
    run_each<u8_k, blend_k>(env, "each_blend_u8_serial", nk_each_blend_u8_serial);
    run_each<u8_k, fma_k>(env, "each_fma_u8_serial", nk_each_fma_u8_serial);
    // Serial fallbacks — i16, u16
    run_each<i16_k, add_k>(env, "each_add_i16_serial", nk_each_add_i16_serial);
    run_each<i16_k, scale_k>(env, "each_scale_i16_serial", nk_each_scale_i16_serial);
    run_each<i16_k, blend_k>(env, "each_blend_i16_serial", nk_each_blend_i16_serial);
    run_each<i16_k, fma_k>(env, "each_fma_i16_serial", nk_each_fma_i16_serial);
    run_each<u16_k, add_k>(env, "each_add_u16_serial", nk_each_add_u16_serial);
    run_each<u16_k, scale_k>(env, "each_scale_u16_serial", nk_each_scale_u16_serial);
    run_each<u16_k, blend_k>(env, "each_blend_u16_serial", nk_each_blend_u16_serial);
    run_each<u16_k, fma_k>(env, "each_fma_u16_serial", nk_each_fma_u16_serial);
    // Serial fallbacks — i32, u32
    run_each<i32_k, add_k>(env, "each_add_i32_serial", nk_each_add_i32_serial);
    run_each<i32_k, scale_k>(env, "each_scale_i32_serial", nk_each_scale_i32_serial);
    run_each<i32_k, blend_k>(env, "each_blend_i32_serial", nk_each_blend_i32_serial);
    run_each<i32_k, fma_k>(env, "each_fma_i32_serial", nk_each_fma_i32_serial);
    run_each<u32_k, add_k>(env, "each_add_u32_serial", nk_each_add_u32_serial);
    run_each<u32_k, scale_k>(env, "each_scale_u32_serial", nk_each_scale_u32_serial);
    run_each<u32_k, blend_k>(env, "each_blend_u32_serial", nk_each_blend_u32_serial);
    run_each<u32_k, fma_k>(env, "each_fma_u32_serial", nk_each_fma_u32_serial);
    // Serial fallbacks — i64, u64
    run_each<i64_k, add_k>(env, "each_add_i64_serial", nk_each_add_i64_serial);
    run_each<i64_k, scale_k>(env, "each_scale_i64_serial", nk_each_scale_i64_serial);
    run_each<i64_k, blend_k>(env, "each_blend_i64_serial", nk_each_blend_i64_serial);
    run_each<i64_k, fma_k>(env, "each_fma_i64_serial", nk_each_fma_i64_serial);
    run_each<u64_k, add_k>(env, "each_add_u64_serial", nk_each_add_u64_serial);
    run_each<u64_k, scale_k>(env, "each_scale_u64_serial", nk_each_scale_u64_serial);
    run_each<u64_k, blend_k>(env, "each_blend_u64_serial", nk_each_blend_u64_serial);
    run_each<u64_k, fma_k>(env, "each_fma_u64_serial", nk_each_fma_u64_serial);
    // Serial fallbacks — complex
    run_each<f32c_k, add_k>(env, "each_add_f32c_serial", nk_each_add_f32c_serial);
    run_each<f32c_k, scale_k>(env, "each_scale_f32c_serial", nk_each_scale_f32c_serial);
    run_each<f32c_k, blend_k>(env, "each_blend_f32c_serial", nk_each_blend_f32c_serial);
    run_each<f32c_k, fma_k>(env, "each_fma_f32c_serial", nk_each_fma_f32c_serial);
    run_each<f64c_k, add_k>(env, "each_add_f64c_serial", nk_each_add_f64c_serial);
    run_each<f64c_k, scale_k>(env, "each_scale_f64c_serial", nk_each_scale_f64c_serial);
    run_each<f64c_k, blend_k>(env, "each_blend_f64c_serial", nk_each_blend_f64c_serial);
    run_each<f64c_k, fma_k>(env, "each_fma_f64c_serial", nk_each_fma_f64c_serial);
}

} // namespace ashvardanian::numkong::bench
