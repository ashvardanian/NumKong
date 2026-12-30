/**
 *  @file bench/cross.hpp
 *  @author Ash Vardanian
 *  @date September 23, 2026
 *  @brief Backend-neutral cross-kernel benchmarks: batched dots, angular and euclidean distances,
 *      ragged attention, the element-wise kernels over token rows, and packed shapes.
 *
 *  Every driver is a template over the input dtype, its kernels, and a backend value owning where
 *  operands live, how a kernel is called, when its results become readable, and how a window of
 *  calls is timed: @c host_backend_t under the loop's wall time, CUDA under events around each
 *  window of launches, and Metal under a wall clock around each window's synchronization.
 *
 *  Input sets rotate, as many as the backend asks for, so a small problem does not time a
 *  cache-resident replay. Matrix rows report `scalar-ops` and, against compensated F64 calculations
 *  over up to 4096 sampled entries of the first set, @c ulp in the output's own precision for
 *  floats or @c exact as the share of exact integer results. Attention rows report @c tokens as
 *  queries and `scalar-ops` as the 4 · depth operations per visible query-key pair and head, so a
 *  masked row is not credited for the keys it skips. Token rows report @c bytes as the inputs a
 *  single pass reads.
 */
#pragma once
#ifndef NUMKONG_BENCH_CROSS_HPP
#define NUMKONG_BENCH_CROSS_HPP

#include <cmath>   // `std::fma`, `std::sqrt`
#include <cstdint> // `std::int64_t`, `std::uint64_t`
#include <cstring> // `std::memcpy`, `std::memset`

#include <array>            // `std::array`
#include <initializer_list> // `std::initializer_list`
#include <random>           // `std::uniform_int_distribution`
#include <string>           // `std::string`
#include <string_view>      // `std::string_view`
#include <type_traits>      // `std::is_integral_v`, `std::is_invocable_v`, `std::is_same_v`
#include <vector>           // `std::vector`

#include <fmt/format.h> // `fmt::format`

#include "numkong/attention.hpp" // `nk::attention_packed_workspace`
#include "numkong/cast.h"        // `nk_cast_serial`
#include "numkong/shapes.hpp"    // `nk::shapes_packed_matrix`

#include "harness.hpp"     // `bench_settings_t`
#include "backend_cpu.hpp" // `host_backend_t`, the drivers' default backend

namespace ashvardanian::numkong::bench {

#pragma region Backend Policy

/** The allocator @p backend hands out @p value_type_ from: stateless, unless the backend's memory
 *  belongs to a context it holds and it overloads this. */
template <typename value_type_, typename backend_type_>
typename backend_type_::template allocator<value_type_> allocator_of(backend_type_ const &backend) noexcept {
    if constexpr (std::is_base_of_v<device_backend_t, backend_type_>) return backend.memory;
    else return {};
}

/** A backend copy of @p count values at @p source, returning the allocation or copy status. */
template <typename backend_type_, typename value_type_>
nk::expected<nk::vector<value_type_, typename backend_type_::template allocator<value_type_>>> upload(
    backend_type_ &backend, value_type_ const *source, std::size_t count) {
    auto destination = nk::vector<value_type_, typename backend_type_::template allocator<value_type_>>::uninitialized(
        count, allocator_of<value_type_>(backend));
    if (nk::failed(destination.status)) return destination;
    if (nk_status_t const status = backend.copy(destination.value.raw_values_data(), source,
                                                destination.value.size_bytes());
        status != nk_success_k)
        return {{}, static_cast<nk::status_t>(status)};
    return destination;
}

/** Launches set 0 once, then times @p launch over rotating sets; returns false once skipped. */
template <typename backend_type_, typename launch_type_>
bool time_rotating(loop_t &loop, backend_type_ &backend, std::size_t sets_count, launch_type_ launch) {
    nk_status_t const launch_status = launch(std::size_t(0));
    nk_status_t const ready_status = backend.synchronize();
    if (!succeeded(loop, launch_status) || !succeeded(loop, ready_status)) return false;
    nk_status_t const time_status = backend.time(loop, sets_count, launch);
    if (time_status != nk_success_k) { [[maybe_unused]] nk_status_t const drained = backend.synchronize(); }
    return succeeded(loop, time_status);
}

/** Sets @p bytes to the fastest workspace @p kernel reports for @p arguments on the stream of
 *  @p backend, none for a kernel without a query; returns false once skipped. */
template <typename backend_type_, typename kernel_type_, typename... arguments_types_>
bool workspace_size_bytes(loop_t &, backend_type_ &, nk_size_t &bytes, kernel_type_, arguments_types_...) noexcept {
    bytes = 0;
    return true;
}

template <typename backend_type_, typename kernel_type_, typename workspace_kernel_type_, typename... arguments_types_>
bool workspace_size_bytes(loop_t &loop, backend_type_ &backend, nk_size_t &bytes,
                          scratch_kernel<kernel_type_, workspace_kernel_type_> scratch,
                          arguments_types_... arguments) noexcept {
    nk_workspace_t workspace {};
    if (!succeeded(loop, backend.call(scratch.workspace, arguments..., &workspace))) return false;
    bytes = workspace.device.fastest_bytes;
    return true;
}

/** The `<columns>` suffix of a one-row benchmark name, `<rows x columns>` for more rows. */
inline std::string token_rows_name(std::string_view name, std::size_t rows, std::size_t columns) {
    if (rows == 1) return fmt::format("{}<{}>", name, columns);
    return fmt::format("{}<{}x{}>", name, rows, columns);
}

/** Uploads seeded random values, returning the allocation or copy status. */
template <nk_dtype_t input_dtype_, typename backend_type_>
nk::expected<nk::vector<typename nk::type_for<input_dtype_>::type,
                        typename backend_type_::template allocator<typename nk::type_for<input_dtype_>::type>>>
random_upload(backend_type_ &backend, std::size_t count, std::uint64_t seed) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    auto host = make_vector<input_t>(count);
    split_mix_generator_t generator(seed);
    nk::fill_uniform(generator, host);
    return upload(backend, host.values_data(), count);
}

#pragma endregion Backend Policy

#pragma region Accuracy

/** Distance in representable F32 values, with both signs mapped onto one ordered integer line. */
inline std::uint64_t ulp_distance_f32(float first, float second) noexcept {
    if (first == second) return 0;
    std::int32_t first_bits, second_bits;
    std::memcpy(&first_bits, &first, sizeof(first_bits));
    std::memcpy(&second_bits, &second, sizeof(second_bits));
    if (first_bits < 0) first_bits ^= 0x7FFFFFFF;
    if (second_bits < 0) second_bits ^= 0x7FFFFFFF;
    std::int64_t const difference = std::int64_t(first_bits) - std::int64_t(second_bits);
    return std::uint64_t(difference < 0 ? -difference : difference);
}

/** Distance in representable F64 values, with both signs mapped onto one ordered integer line. */
inline std::uint64_t ulp_distance_f64(double first, double second) noexcept {
    if (first == second) return 0;
    std::int64_t first_bits, second_bits;
    std::memcpy(&first_bits, &first, sizeof(first_bits));
    std::memcpy(&second_bits, &second, sizeof(second_bits));
    if (first_bits < 0) first_bits ^= 0x7FFFFFFFFFFFFFFFLL;
    if (second_bits < 0) second_bits ^= 0x7FFFFFFFFFFFFFFFLL;
    return first_bits >= second_bits ? std::uint64_t(first_bits) - std::uint64_t(second_bits)
                                     : std::uint64_t(second_bits) - std::uint64_t(first_bits);
}

/** Dot product with FMA residuals and compensated summation for accuracy checks. */
inline double dot_compensated_f64(double const *first, double const *second, std::size_t count) noexcept {
    double high = 0, low = 0;
    for (std::size_t index = 0; index != count; ++index) {
        double const product = first[index] * second[index];
        double const product_error = std::fma(first[index], second[index], -product);
        double const sum = high + product, bent = sum - high;
        double const sum_error = (high - (sum - bent)) + (product - bent);
        high = sum, low += sum_error + product_error;
    }
    return high + low;
}

using expected_metric_t = double (*)(double const *, double const *, std::size_t) noexcept;

/** Which C entries a kernel writes, and so which ones its accuracy is measured on. */
enum class written_entries_t { full_k, upper_triangle_k, strict_upper_triangle_k };

inline double angular_compensated_f64(double const *first, double const *second, std::size_t count) noexcept {
    double const dot = dot_compensated_f64(first, second, count);
    double const first_norm = dot_compensated_f64(first, first, count);
    double const second_norm = dot_compensated_f64(second, second, count);
    if (!(first_norm > 0 && second_norm > 0)) return dot == 0 ? 0 : 1;
    return nk::max_of(0.0, 1 - dot / std::sqrt(first_norm) / std::sqrt(second_norm));
}

inline double euclidean_compensated_f64(double const *first, double const *second, std::size_t count) noexcept {
    double const dot = dot_compensated_f64(first, second, count);
    double const first_norm = dot_compensated_f64(first, first, count);
    double const second_norm = dot_compensated_f64(second, second, count);
    return std::sqrt(nk::max_of(0.0, first_norm + second_norm - 2 * dot));
}

/** Bits set in exactly one of two rows decoded to 0 and 1, as @c nk_hamming_u1 counts them. */
inline double hamming_f64(double const *first, double const *second, std::size_t count) noexcept {
    double differing = 0;
    for (std::size_t index = 0; index != count; ++index) differing += first[index] != second[index];
    return differing;
}

/** One minus the intersection over the union of two rows decoded to 0 and 1, and 0 for two empty
 *  rows, as @c nk_jaccard_u1 defines it. */
inline double jaccard_f64(double const *first, double const *second, std::size_t count) noexcept {
    double intersection = 0, either = 0;
    for (std::size_t index = 0; index != count; ++index) {
        bool const in_first = first[index] != 0, in_second = second[index] != 0;
        intersection += in_first && in_second, either += in_first || in_second;
    }
    return either != 0 ? 1 - intersection / either : 0;
}

/** Random A of @p rows and B of @p columns rows of @p depth dimensions under @p seed: A at @p
 *  backend_type_'s row stride and zero past each row's end, B dense. A matrix whose allocation
 *  failed comes back empty. */
template <nk_dtype_t input_dtype_, typename backend_type_>
std::array<nk::tensor<typename nk::type_for<input_dtype_>::type,
                      nk::heap_allocator<typename nk::type_for<input_dtype_>::type>, 2>,
           2>
random_matrices(std::uint64_t seed, std::size_t rows, std::size_t columns, std::size_t depth) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using matrix_t = nk::tensor<input_t, nk::heap_allocator<input_t>, 2>;
    std::size_t const dimensions_per_value = nk::dimensions_per_value<input_t>();
    std::size_t const row_values = nk::divide_round_up(depth, dimensions_per_value);
    std::size_t const a_stride_values = backend_type_::row_stride(row_values * sizeof(input_t)) / sizeof(input_t);
    std::array<matrix_t, 2> matrices {matrix_t::zeros({rows, a_stride_values * dimensions_per_value}).value,
                                      matrix_t::zeros({columns, row_values * dimensions_per_value}).value};
    split_mix_generator_t generator(seed);
    for (matrix_t &matrix : matrices) {
        if (matrix.empty()) continue;
        std::size_t const stride_values = matrix.stride_bytes(0) / sizeof(input_t);
        for (std::size_t row = 0; row != matrix.extent(0); ++row)
            nk::fill_uniform(generator, std::span(matrix.data() + row * stride_values, row_values));
    }
    return matrices;
}

/** Accuracy of @p c against the reference over its written entries, or 4096 sampled under @p seed:
 *  mean ULP in the output's precision for floats, share of exact matches for integers. */
template <nk_dtype_t input_dtype_, typename output_type_, typename backend_type_>
nk::expected<double> sampled_accuracy(
    backend_type_ &backend, nk::vector<output_type_, typename backend_type_::template allocator<output_type_>> const &c,
    nk::tensor_view<typename nk::type_for<input_dtype_>::type, 2> first,
    nk::tensor_view<typename nk::type_for<input_dtype_>::type, 2> second, std::size_t depth,
    expected_metric_t compute_expected, written_entries_t written, std::uint64_t seed) {
    using output_raw_t = typename output_type_::raw_t;
    std::size_t const entries = first.extent(0) * second.extent(0), samples = nk::min_of(entries, std::size_t(4096));
    std::vector<output_raw_t> result(entries);
    if (nk_status_t const status = backend.copy(result.data(), c.raw_values_data(), entries * sizeof(output_raw_t));
        status != nk_success_k)
        return {0, static_cast<nk::status_t>(status)};
    std::vector<double> first_decoded(depth), second_decoded(depth);
    split_mix_generator_t generator(seed);
    std::uniform_int_distribution<std::size_t> entry_distribution(0, entries - 1);
    double score_sum = 0;
    std::size_t measured = 0;
    for (std::size_t sample = 0; sample != samples; ++sample) {
        std::size_t const entry = samples == entries ? sample : entry_distribution(generator);
        std::size_t const row = entry / second.extent(0), column = entry % second.extent(0);
        if (written == written_entries_t::upper_triangle_k && column < row) continue;
        if (written == written_entries_t::strict_upper_triangle_k && column <= row) continue;
        if (nk_cast_serial(first.byte_data() + row * first.stride_bytes(0), input_dtype_, first_decoded.data(),
                           nk_f64_k, depth, nullptr) != nk_success_k ||
            nk_cast_serial(second.byte_data() + column * second.stride_bytes(0), input_dtype_, second_decoded.data(),
                           nk_f64_k, depth, nullptr) != nk_success_k)
            continue;
        double const expected = compute_expected(first_decoded.data(), second_decoded.data(), depth);
        if constexpr (std::is_integral_v<output_raw_t>) score_sum += double(double(result[entry]) == expected);
        else if constexpr (sizeof(output_raw_t) == 8) score_sum += double(ulp_distance_f64(result[entry], expected));
        else score_sum += double(ulp_distance_f32(result[entry], float(expected)));
        ++measured;
    }
    return {score_sum / double(nk::max_of(measured, std::size_t(1))), nk::status_t::success_k};
}

/** Fills `scalar-ops`, and @c exact for integer outputs or @c ulp for floats. */
template <typename output_type_>
void report_matrix(loop_t &loop, double scalar_ops_per_call, double score) {
    loop.rate("scalar-ops", scalar_ops_per_call);
    loop.counter(std::is_integral_v<typename output_type_::raw_t> ? "exact" : "ulp", score);
}

#pragma endregion Accuracy

#pragma region Matrices

/** A at the stride it was generated with, B as the pack kernel laid it out or dense rows, and C as
 *  the output, for one rotation slot in @p backend_type_ memory. */
template <typename backend_type_, typename output_type_>
struct matrix_set {

    /** Bytes in backend memory. */
    using bytes_t = nk::vector<std::byte, typename backend_type_::template allocator<std::byte>>;

    /** Outputs in backend memory. */
    using outputs_t = nk::vector<output_type_, typename backend_type_::template allocator<output_type_>>;

    bytes_t a;
    bytes_t b;
    outputs_t c;
};

template <typename input_type_>
struct cref_of_ {
    struct none {};
    using type = none;
};

template <typename input_type_>
    requires requires { typename input_type_::cref_t; }
struct cref_of_<input_type_> {
    using type = typename input_type_::cref_t;
};

/** The scales of one operand in @p backend_type_'s memory, all one with no tensor scale, so a
 *  block-scaled kernel multiplies the same values as its element dtype; @c operand wraps codes into
 *  what kernels take: the codes themselves for plain dtypes, else a reference holding the codes and
 *  their scales, as every kernel of the family expects. */
template <nk_dtype_t input_dtype_, typename backend_type_>
struct unit_block_scales {
    static constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(input_dtype_);
    using scalar_t = typename nk::type_for<input_dtype_>::type;
    using scale_t = typename nk::type_for<format.block_size ? format.scale_dtype : nk_u8_k>::type;
    using blocks_t = nk::tensor<scale_t, typename backend_type_::template allocator<scale_t>, 2>;
    using cref_t = typename cref_of_<scalar_t>::type;

    blocks_t blocks;
    cref_t reference {};

    nk_status_t initialize(backend_type_ &backend, std::size_t rows, std::size_t stride) {
        if constexpr (format.block_size) {
            std::size_t const scale_stride = stride / format.block_bytes;
            blocks = blocks_t::uninitialized({rows, scale_stride}, allocator_of<scale_t>(backend)).value;
            std::vector<scale_t> const host(rows * scale_stride, nk::cast<nk::f32_t, scale_t>(1.0f));
            if (blocks.empty()) return nk_bad_alloc_k;
            return backend.copy(blocks.data(), host.data(), host.size() * sizeof(scale_t));
        }
        return nk_success_k;
    }

    template <typename codes_pointer_type_>
    std::conditional_t<format.block_size != 0, cref_t const *, codes_pointer_type_> operand(
        codes_pointer_type_ codes) noexcept {
        if constexpr (!format.block_size) return codes;
        else {
            reference.elements = reinterpret_cast<typename scalar_t::element_t::raw_t const *>(codes);
            reference.scales = reinterpret_cast<typename scalar_t::scale_t::raw_t const *>(blocks.data());
            return &reference;
        }
    }
};

/** Times a packed-B kernel and checks its output through @p compute_expected. */
template <nk_dtype_t input_dtype_, typename output_type_, typename backend_type_, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void measure_packed(loop_t &loop, bench_settings_t const &env, backend_type_ backend,
                    expected_metric_t compute_expected, pack_size_kernel_type_ packed_size_fn,
                    pack_kernel_type_ pack_fn, kernel_type_ kernel, std::size_t rows, std::size_t columns,
                    std::size_t depth) {
    constexpr nk_dtype_t element_dtype_ = nk_block_scaled_format_of_dtype(input_dtype_).element_dtype;
    using input_t = typename nk::type_for<element_dtype_>::type;
    using set_t = matrix_set<backend_type_, output_type_>;
    auto const [a, b] = random_matrices<element_dtype_, backend_type_>(env.seed, rows, columns, depth);
    if (a.empty() || b.empty()) return loop.skip("input allocation failed");
    std::size_t const a_stride = a.stride_bytes(0), row_bytes = b.stride_bytes(0), a_bytes = rows * a_stride;
    unit_block_scales<input_dtype_, backend_type_> a_scales, b_scales;
    if (!succeeded(loop, a_scales.initialize(backend, rows, a_stride)) ||
        !succeeded(loop, b_scales.initialize(backend, columns, row_bytes)))
        return;
    nk_size_t scratch_bytes = 0;
    nk_workspace_t workspace {};
    if (!succeeded(loop, packed_size_fn(columns, depth, &workspace))) return;
    nk_size_t const packed_bytes = workspace.device.fastest_bytes;
    if (!workspace_size_bytes(loop, backend, scratch_bytes, kernel, rows, columns, depth)) return;
    auto const [b_uploaded, b_uploaded_status] = upload(backend, b.data(), b.numel());
    if (!nk::succeeded(b_uploaded_status)) return loop.skip(nk::status_name(b_uploaded_status));
    if (b_uploaded.empty()) return loop.skip("B allocation failed");
    auto scratch = set_t::bytes_t::uninitialized(scratch_bytes, allocator_of<std::byte>(backend)).value;
    if (scratch_bytes != 0 && scratch.empty()) return loop.skip("workspace allocation failed");

    // One B upload, packed into every set, since the sets differ only in where they live.
    std::vector<set_t> sets(
        backend.input_sets(bytes_t {a_bytes + packed_bytes + rows * columns * sizeof(output_type_)}));
    for (set_t &set : sets) {
        set = {set_t::bytes_t::uninitialized(a_bytes, allocator_of<std::byte>(backend)).value,
               set_t::bytes_t::uninitialized(packed_bytes, allocator_of<std::byte>(backend)).value,
               set_t::outputs_t::uninitialized(rows * columns, allocator_of<output_type_>(backend)).value};
        if (set.a.empty() || set.b.empty() || set.c.empty()) return loop.skip("set allocation failed");
        if (!succeeded(loop, backend.copy(set.a.raw_values_data(), a.data(), a_bytes))) return;
        if (!succeeded(loop, backend.zero(set.b.raw_values_data(), packed_bytes))) return;
        if (!succeeded(loop, backend.zero(set.c.raw_values_data(), set.c.size_bytes()))) return;
        nk_status_t const submission_status = backend.call(pack_fn, b_scales.operand(b_uploaded.raw_values_data()),
                                                           columns, depth, row_bytes, set.b.raw_values_data(),
                                                           std::size_t(0), columns);
        nk_status_t const completion_status = backend.synchronize();
        if (!succeeded(loop, submission_status) || !succeeded(loop, completion_status)) return;
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        set_t &set = sets[index];
        return backend.call(
            kernel_of(kernel),
            a_scales.operand(reinterpret_cast<typename input_t::raw_t const *>(set.a.raw_values_data())),
            static_cast<void const *>(set.b.raw_values_data()), set.c.raw_values_data(), rows, columns, depth, a_stride,
            columns * sizeof(output_type_), static_cast<void *>(scratch.raw_values_data()), scratch_bytes);
    });
    if (!timed) return;
    auto const [score, score_status] = sampled_accuracy<element_dtype_, output_type_>(
        backend, sets[0].c, a.view(), b.view(), depth, compute_expected, written_entries_t::full_k, env.seed);
    if (!nk::succeeded(score_status)) return loop.skip(nk::status_name(score_status));
    report_matrix<output_type_>(loop, 2.0 * rows * columns * depth, score);
}

/** Times a symmetric kernel over A × Aᵀ, judged on the upper triangle: with the diagonal for dots,
 *  without it for distances. `scalar-ops` counts the triangle's rows · (rows + 1) · depth. */
template <nk_dtype_t input_dtype_, typename output_type_, typename backend_type_, typename kernel_type_>
void measure_symmetric(loop_t &loop, bench_settings_t const &env, backend_type_ backend,
                       expected_metric_t compute_expected, written_entries_t written, kernel_type_ kernel,
                       std::size_t rows, std::size_t depth) {
    constexpr nk_dtype_t element_dtype_ = nk_block_scaled_format_of_dtype(input_dtype_).element_dtype;
    using input_t = typename nk::type_for<element_dtype_>::type;
    using set_t = matrix_set<backend_type_, output_type_>;
    auto const matrices = random_matrices<element_dtype_, backend_type_>(env.seed, rows, 0, depth);
    auto const &a = matrices[0];
    if (a.empty()) return loop.skip("input allocation failed");
    std::size_t const a_stride = a.stride_bytes(0), a_bytes = rows * a_stride;
    unit_block_scales<input_dtype_, backend_type_> scales;
    if (!succeeded(loop, scales.initialize(backend, rows, a_stride))) return;
    nk_size_t scratch_bytes = 0;
    if (!workspace_size_bytes(loop, backend, scratch_bytes, kernel, rows, depth, std::size_t(0), rows)) return;
    auto scratch = set_t::bytes_t::uninitialized(scratch_bytes, allocator_of<std::byte>(backend)).value;
    if (scratch_bytes != 0 && scratch.empty()) return loop.skip("workspace allocation failed");
    std::vector<set_t> sets(backend.input_sets(bytes_t {a_bytes + rows * rows * sizeof(output_type_)}));
    for (set_t &set : sets) {
        set.a = set_t::bytes_t::uninitialized(a_bytes, allocator_of<std::byte>(backend)).value;
        set.c = set_t::outputs_t::uninitialized(rows * rows, allocator_of<output_type_>(backend)).value;
        if (set.a.empty() || set.c.empty()) return loop.skip("set allocation failed");
        if (!succeeded(loop, backend.copy(set.a.raw_values_data(), a.data(), a_bytes))) return;
        if (!succeeded(loop, backend.zero(set.c.raw_values_data(), set.c.size_bytes()))) return;
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        set_t &set = sets[index];
        return backend.call(kernel_of(kernel),
                            scales.operand(reinterpret_cast<typename input_t::raw_t const *>(set.a.raw_values_data())),
                            rows, depth, a_stride, set.c.raw_values_data(), rows * sizeof(output_type_), std::size_t(0),
                            rows, static_cast<void *>(scratch.raw_values_data()), scratch_bytes);
    });
    if (!timed) return;
    auto const [score, score_status] = sampled_accuracy<element_dtype_, output_type_>(
        backend, sets[0].c, a.view(), a.view(), depth, compute_expected, written, env.seed);
    if (!nk::succeeded(score_status)) return loop.skip(nk::status_name(score_status));
    report_matrix<output_type_>(loop, 1.0 * rows * (rows + 1) * depth, score);
}

/** The `<rows x columns x depth>` suffix of a matrix row's name. */
inline std::string matrix_row_name(std::string_view name, std::size_t rows, std::size_t columns, std::size_t depth) {
    return fmt::format("{}<{}x{}x{}>", name, rows, columns, depth);
}

/** Runs a packed-B row over the configured matrix shape on @p backend. */
template <nk_dtype_t input_dtype_, typename output_type_, typename backend_type_, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void run_packed(bench_settings_t const &env, std::string const &name, expected_metric_t compute_expected,
                pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn, kernel_type_ kernel,
                backend_type_ backend) {
    std::size_t const rows = env.matrix_height, columns = env.matrix_width, depth = env.matrix_depth;
    run_benchmark(env, matrix_row_name(name, rows, columns, depth),
                  measure_packed<input_dtype_, output_type_, backend_type_, pack_size_kernel_type_, pack_kernel_type_,
                                 kernel_type_>,
                  backend, compute_expected, packed_size_fn, pack_fn, kernel, rows, columns, depth);
}

/** Runs a symmetric row over @c NUMWARS_DIMS_HEIGHT vectors of @c NUMWARS_DIMS_DEPTH dimensions on
 *  @p backend. */
template <nk_dtype_t input_dtype_, typename output_type_, typename backend_type_, typename kernel_type_>
void run_symmetric(bench_settings_t const &env, std::string const &name, expected_metric_t compute_expected,
                   written_entries_t written, kernel_type_ kernel, backend_type_ backend) {
    std::size_t const rows = env.matrix_height, depth = env.matrix_depth;
    std::string const row_name = fmt::format("{}<{}x{}>", name, rows, depth);
    run_benchmark(env, row_name, measure_symmetric<input_dtype_, output_type_, backend_type_, kernel_type_>, backend,
                  compute_expected, written, kernel, rows, depth);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void run_dots_packed(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                     pack_kernel_type_ pack_fn, kernel_type_ kernel, backend_type_ backend = {}) {
    run_packed<input_dtype_, typename nk::type_for<input_dtype_>::type::dot_output_t, backend_type_>(
        env, name, dot_compensated_f64, packed_size_fn, pack_fn, kernel, backend);
}

/** Times the gradient of a packed B, the transposed product of C's gradient and A, over the
 *  configured shape: @c NUMWARS_DIMS_HEIGHT rows summed over, @c NUMWARS_DIMS_WIDTH columns of C,
 *  and @c NUMWARS_DIMS_DEPTH of A; <tt>scalar-ops</tt> counts rows · columns · depth products. */
template <nk_dtype_t input_dtype_, typename kernel_type_>
void measure_dots_packed_gradients(loop_t &loop, bench_settings_t const &env, host_backend_t backend,
                                   kernel_type_ kernel, std::size_t rows, std::size_t columns, std::size_t depth) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using inputs_t = nk::vector<input_t, host_backend_t::allocator<input_t>>;
    using gradients_t = nk::vector<nk::f32_t, host_backend_t::allocator<nk::f32_t>>;
    std::size_t const set_bytes = rows * depth * sizeof(typename input_t::raw_t) +
                                  (rows + depth) * columns * sizeof(nk_f32_t);
    nk_size_t scratch_bytes = 0;
    if (!workspace_size_bytes(loop, backend, scratch_bytes, kernel, rows, columns, depth)) return;
    auto scratch = nk::vector<std::byte, host_backend_t::allocator<std::byte>>::uninitialized(
                       scratch_bytes, allocator_of<std::byte>(backend))
                       .value;
    if (scratch_bytes != 0 && scratch.empty()) return loop.skip("workspace allocation failed");
    std::vector<inputs_t> inputs(backend.input_sets(bytes_t {set_bytes}));
    std::vector<std::array<gradients_t, 2>> gradients(inputs.size());
    for (std::size_t set = 0; set != inputs.size(); ++set) {
        auto [a, a_status] = random_upload<input_dtype_>(backend, rows * depth, env.seed);
        auto [c_gradient, c_gradient_status] = random_upload<nk_f32_k>(backend, rows * columns, env.seed + 1);
        auto [b_gradient, b_gradient_status] = random_upload<nk_f32_k>(backend, columns * depth, env.seed + 2);
        if (!nk::succeeded(a_status) || !nk::succeeded(c_gradient_status) || !nk::succeeded(b_gradient_status))
            return loop.skip("set allocation failed");
        inputs[set] = std::move(a);
        gradients[set] = {std::move(c_gradient), std::move(b_gradient)};
    }
    bool const timed = time_rotating(loop, backend, inputs.size(), [&](std::size_t index) {
        return backend.call(kernel_of(kernel), gradients[index][0].raw_values_data(), inputs[index].raw_values_data(),
                            gradients[index][1].raw_values_data(), rows, columns, depth, columns * sizeof(nk_f32_t),
                            depth * sizeof(typename input_t::raw_t), depth * sizeof(nk_f32_t),
                            scratch.raw_values_data(), scratch_bytes);
    });
    if (timed) loop.rate("scalar-ops", 1.0 * rows * columns * depth);
}

template <nk_dtype_t input_dtype_, typename kernel_type_>
void run_dots_packed_gradients(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel) {
    std::size_t const rows = env.matrix_height, columns = env.matrix_width, depth = env.matrix_depth;
    run_benchmark(env, matrix_row_name(name, rows, columns, depth),
                  measure_dots_packed_gradients<input_dtype_, kernel_type_ *>, host_backend_t {}, kernel, rows, columns,
                  depth);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void run_angulars_packed(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                         pack_kernel_type_ pack_fn, kernel_type_ kernel, backend_type_ backend = {}) {
    run_packed<input_dtype_, typename nk::type_for<input_dtype_>::type::angular_output_t, backend_type_>(
        env, name, angular_compensated_f64, packed_size_fn, pack_fn, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void run_euclideans_packed(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                           pack_kernel_type_ pack_fn, kernel_type_ kernel, backend_type_ backend = {}) {
    run_packed<input_dtype_, typename nk::type_for<input_dtype_>::type::euclidean_output_t, backend_type_>(
        env, name, euclidean_compensated_f64, packed_size_fn, pack_fn, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_>
void run_dots_symmetric(bench_settings_t const &env, std::string const &name, kernel_type_ kernel,
                        backend_type_ backend = {}) {
    run_symmetric<input_dtype_, typename nk::type_for<input_dtype_>::type::dot_output_t, backend_type_>(
        env, name, dot_compensated_f64, written_entries_t::upper_triangle_k, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_>
void run_angulars_symmetric(bench_settings_t const &env, std::string const &name, kernel_type_ kernel,
                            backend_type_ backend = {}) {
    run_symmetric<input_dtype_, typename nk::type_for<input_dtype_>::type::angular_output_t, backend_type_>(
        env, name, angular_compensated_f64, written_entries_t::strict_upper_triangle_k, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_>
void run_euclideans_symmetric(bench_settings_t const &env, std::string const &name, kernel_type_ kernel,
                              backend_type_ backend = {}) {
    run_symmetric<input_dtype_, typename nk::type_for<input_dtype_>::type::euclidean_output_t, backend_type_>(
        env, name, euclidean_compensated_f64, written_entries_t::strict_upper_triangle_k, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void run_hammings_packed(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                         pack_kernel_type_ pack_fn, kernel_type_ kernel, backend_type_ backend = {}) {
    run_packed<input_dtype_, typename nk::type_for<input_dtype_>::type::hamming_output_t, backend_type_>(
        env, name, hamming_f64, packed_size_fn, pack_fn, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename kernel_type_>
void run_jaccards_packed(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                         pack_kernel_type_ pack_fn, kernel_type_ kernel, backend_type_ backend = {}) {
    run_packed<input_dtype_, typename nk::type_for<input_dtype_>::type::jaccard_output_t, backend_type_>(
        env, name, jaccard_f64, packed_size_fn, pack_fn, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_>
void run_hammings_symmetric(bench_settings_t const &env, std::string const &name, kernel_type_ kernel,
                            backend_type_ backend = {}) {
    run_symmetric<input_dtype_, typename nk::type_for<input_dtype_>::type::hamming_output_t, backend_type_>(
        env, name, hamming_f64, written_entries_t::upper_triangle_k, kernel, backend);
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_>
void run_jaccards_symmetric(bench_settings_t const &env, std::string const &name, kernel_type_ kernel,
                            backend_type_ backend = {}) {
    run_symmetric<input_dtype_, typename nk::type_for<input_dtype_>::type::jaccard_output_t, backend_type_>(
        env, name, jaccard_f64, written_entries_t::upper_triangle_k, kernel, backend);
}

#pragma endregion Matrices

#pragma region Attention

/** One timed attention segment: @c label appends to the row name when set, the rest are per-token
 *  counts, queries at the end of a cache of @c keys with heads grouped over K and V. */
struct attention_shape_t {
    char const *label;
    std::size_t head_count;
    std::size_t key_value_head_count;
    std::size_t depth;
    std::size_t queries;
    std::size_t keys;
};

/** The prefill and decode segments every backend times: @c NUMWARS_HEADS_QUERY heads over
 *  @c NUMWARS_HEADS_SHARED key-value heads of @c NUMWARS_DIMS_WIDTH dimensions,
 *  @c NUMWARS_DIMS_DEPTH queries or one, against @c NUMWARS_DIMS_HEIGHT keys. */
inline std::vector<attention_shape_t> attention_shapes(bench_settings_t const &env) {
    std::size_t const depth = env.matrix_width, keys = env.matrix_height;
    std::size_t const query = env.heads_query, shared = env.heads_shared;
    return {{"prefill", query, shared, depth, env.matrix_depth, keys}, {"decode", query, shared, depth, 1, keys}};
}

/** Attention visibility: every key, the keys up to the query's own position, or the last 1024 of
 *  those. */
enum class attention_visibility_t { bidirectional_k, causal_k, causal_window_1024_k };

/** Keys visible before each query's position, @c NUMKONG_SIZE_MAX when unbounded. */
inline nk_size_t attention_keys_before(attention_visibility_t visibility) noexcept {
    return visibility == attention_visibility_t::causal_window_1024_k ? 1023 : NUMKONG_SIZE_MAX;
}

/** Keys visible after each query's position, @c NUMKONG_SIZE_MAX when unbounded. */
inline nk_size_t attention_keys_after(attention_visibility_t visibility) noexcept {
    return visibility == attention_visibility_t::bidirectional_k ? NUMKONG_SIZE_MAX : 0;
}

/** Whether the 1024-key window hides keys a plain causal row of @p shape would see. */
inline bool attention_window_clips(attention_shape_t shape) noexcept { return shape.keys > 1024; }

/** A row's name: kernel, mask, shape label, then heads, queries, keys and depth. */
inline std::string attention_row_name(std::string const &name, attention_visibility_t visibility,
                                      attention_shape_t shape) {
    std::string row = name;
    if (visibility == attention_visibility_t::causal_k) row += "_causal";
    if (visibility == attention_visibility_t::causal_window_1024_k) row += "_window1024";
    if (*shape.label) row.append("_").append(shape.label);
    return fmt::format("{}<{}h_{}q_{}kv_{}d>", row, shape.head_count, shape.queries, shape.keys, shape.depth);
}

/** Query-key pairs per head that the queries at the end of the keys of @p shape see. */
inline double attention_visible_pairs(attention_visibility_t visibility, attention_shape_t shape) noexcept {
    if (visibility == attention_visibility_t::bidirectional_k) return double(shape.queries) * double(shape.keys);
    std::int64_t const first_position = std::int64_t(shape.keys) - std::int64_t(shape.queries);
    std::int64_t const before = std::int64_t(nk::min_of<nk_size_t>(attention_keys_before(visibility), shape.keys));
    double pairs = 0;
    for (std::size_t row = 0; row != shape.queries; ++row) {
        std::int64_t const position = std::int64_t(row) + first_position;
        std::int64_t const first = nk::max_of<std::int64_t>(0, position - before);
        pairs += double(nk::max_of<std::int64_t>(0, nk::min_of<std::int64_t>(position, shape.keys - 1) - first + 1));
    }
    return pairs;
}

/** Fills @c tokens with queries per second, and `scalar-ops` with the visible @p work · depth per
 *  pair and head: 4 for a forward's S and P · V, 10 for a backward's S, dP, dV, dK and dQ. */
inline void report_attention(loop_t &loop, attention_visibility_t visibility, attention_shape_t shape,
                             double work = 4.0) {
    double const scalar_ops_per_call = work * double(shape.depth * shape.head_count) *
                                       attention_visible_pairs(visibility, shape);
    loop.rate("tokens", double(shape.queries));
    loop.rate("scalar-ops", scalar_ops_per_call);
}

/** Queries, keys and values of @p shape in [-1, 1], or [-32, 32] for integers, identical for every
 *  backend under one @p seed. */
template <nk_dtype_t input_dtype_>
std::array<nk::vector<typename nk::type_for<input_dtype_>::type>, 3> random_attention(attention_shape_t shape,
                                                                                      std::uint64_t seed) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    split_mix_generator_t generator(seed);
    int const range = nk::is_integral_dtype<input_t>() ? 32 : 1;
    std::size_t const key_values = shape.keys * shape.key_value_head_count * shape.depth;
    std::array<nk::vector<input_t>, 3> inputs {make_vector<input_t>(shape.queries * shape.head_count * shape.depth),
                                               make_vector<input_t>(key_values), make_vector<input_t>(key_values)};
    for (nk::vector<input_t> &rows : inputs) nk::fill_uniform(generator, rows, -range, range);
    return inputs;
}

/** Bytes of a row of @p dimensions values of @p element_type_. */
template <typename element_type_>
constexpr std::size_t attention_row_bytes(std::size_t dimensions) noexcept {
    return dimensions / nk::dimensions_per_value<element_type_>() * sizeof(typename element_type_::raw_t);
}

/** Packs the keys and values of the one segment of @p shape, whose @p directory holds key offsets
 *  then query offsets, from rows of @p element_type_ codes wrapped as the kernel takes them. */
template <typename element_type_, typename backend_type_, typename pack_kernel_type_, typename operand_type_>
nk_status_t attention_pack(backend_type_ &backend, pack_kernel_type_ pack_fn, attention_shape_t shape,
                           operand_type_ keys, operand_type_ values, nk_u32_t const *directory, void *packed) {
    std::size_t const key_stride = attention_row_bytes<element_type_>(shape.key_value_head_count * shape.depth);
    return backend.call(pack_fn, shape.key_value_head_count, shape.depth, directory,
                        static_cast<nk_u32_t const *>(nullptr), std::size_t(1), keys, key_stride, values, key_stride,
                        packed, std::size_t(0), shape.key_value_head_count);
}

/** Runs @p attention_fn over the one segment of @p shape under @p visibility_, queries aligned to
 *  the keys' end, writing the log-sum-exps too unless @p log_sum_exp is null. */
template <attention_visibility_t visibility_, typename element_type_, typename backend_type_,
          typename attention_kernel_type_, typename operand_type_>
nk_status_t attend(backend_type_ &backend, attention_kernel_type_ attention_fn, attention_shape_t shape,
                   nk_u32_t const *directory, operand_type_ queries, void const *packed, nk_f32_t *output,
                   nk_f32_t *log_sum_exp, void *workspace, std::size_t workspace_bytes) {
    std::size_t const query_stride = attention_row_bytes<element_type_>(shape.head_count * shape.depth);
    std::size_t const output_stride = shape.head_count * shape.depth * sizeof(nk_f32_t);
    nk_f32_t const scale = 1.0f / std::sqrt(float(shape.depth));
    return backend.call(attention_fn, shape.head_count, shape.key_value_head_count, shape.depth, directory + 2,
                        shape.queries, scale, attention_keys_before(visibility_), attention_keys_after(visibility_),
                        queries, query_stride, packed, output, output_stride, log_sum_exp, std::size_t(0),
                        shape.queries * shape.head_count, workspace, workspace_bytes);
}

/** Queries, the packed key/value cache, and one F32-row-per-query output, for one rotation slot in
 *  @p backend_type_ memory. */
template <typename backend_type_, typename input_type_>
struct attention_set {

    /** Queries in backend memory. */
    using queries_t = nk::vector<input_type_, typename backend_type_::template allocator<input_type_>>;

    /** Bytes in backend memory. */
    using bytes_t = nk::vector<std::byte, typename backend_type_::template allocator<std::byte>>;

    /** Outputs in backend memory. */
    using outputs_t = nk::vector<nk::f32_t, typename backend_type_::template allocator<nk::f32_t>>;

    queries_t queries;
    bytes_t packed;
    outputs_t output;
};

/** Times one segment of @p shape under @p visibility_: pack once per set, then attention calls over
 *  rotating sets. */
template <nk_dtype_t input_dtype_, attention_visibility_t visibility_, typename backend_type_,
          typename pack_size_kernel_type_, typename pack_kernel_type_, typename attention_kernel_type_>
void measure_attention(loop_t &loop, bench_settings_t const &env, backend_type_ backend,
                       pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                       attention_kernel_type_ attention_fn, attention_shape_t shape) {
    constexpr nk_dtype_t element_dtype_ = nk_block_scaled_format_of_dtype(input_dtype_).element_dtype;
    using input_t = typename nk::type_for<element_dtype_>::type;
    using set_t = attention_set<backend_type_, input_t>;
    auto const [queries, keys, values] = random_attention<element_dtype_>(shape, env.seed);
    unit_block_scales<input_dtype_, backend_type_> query_scales, key_scales, value_scales;
    std::size_t const key_stride = attention_row_bytes<input_t>(shape.key_value_head_count * shape.depth);
    if (!succeeded(loop, query_scales.initialize(backend, shape.queries,
                                                 attention_row_bytes<input_t>(shape.head_count * shape.depth))) ||
        !succeeded(loop, key_scales.initialize(backend, shape.keys, key_stride)) ||
        !succeeded(loop, value_scales.initialize(backend, shape.keys, key_stride)))
        return;
    auto const [keys_uploaded, keys_uploaded_status] = upload(backend, keys.values_data(), keys.size());
    if (!nk::succeeded(keys_uploaded_status)) return loop.skip(nk::status_name(keys_uploaded_status));
    auto const [values_uploaded, values_uploaded_status] = upload(backend, values.values_data(), values.size());
    if (!nk::succeeded(values_uploaded_status)) return loop.skip(nk::status_name(values_uploaded_status));
    nk_u32_t const offsets[4] = {0, nk_u32_t(shape.keys), 0, nk_u32_t(shape.queries)};
    auto const [directory, directory_status] = upload(backend, offsets, 4);
    if (!nk::succeeded(directory_status)) return loop.skip(nk::status_name(directory_status));
    if (keys_uploaded.empty() || values_uploaded.empty() || directory.empty())
        return loop.skip("input allocation failed");
    nk_workspace_t pack_workspace {};
    if (!succeeded(loop, packed_size_fn(shape.key_value_head_count, shape.depth, shape.keys, 1, &pack_workspace)))
        return;
    nk_size_t const packed_bytes = pack_workspace.device.fastest_bytes;
    std::size_t workspace_bytes = 0;
    if constexpr (!std::is_same_v<backend_type_, host_backend_t>) {
        auto const [workspace, workspace_status] =
            nk::attention_packed_workspace<typename nk::type_for<input_dtype_>::type>(
                shape.head_count, shape.key_value_head_count, shape.depth, shape.queries,
                attention_keys_before(visibility_), attention_keys_after(visibility_),
                nk::stream<backend_type_::template allocator<char>::vendor_k>::from_raw(backend.capabilities,
                                                                                        backend.stream));
        if (!succeeded(loop, static_cast<nk_status_t>(workspace_status))) return;
        workspace_bytes = workspace.device.fastest_bytes;
    }
    // One workspace serves every set, as the calls run in the order of one stream
    auto [scratch, scratch_status] = set_t::bytes_t::uninitialized(workspace_bytes, allocator_of<std::byte>(backend));
    if (nk::failed(scratch_status)) return loop.skip("scratch allocation failed");
    std::size_t const output_count = shape.queries * shape.head_count * shape.depth;
    std::vector<set_t> sets(
        backend.input_sets(bytes_t {queries.size_bytes() + packed_bytes + output_count * sizeof(nk_f32_t)}));
    for (set_t &set : sets) {
        auto [uploaded, upload_status] = upload(backend, queries.values_data(), queries.size());
        if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
        set = {std::move(uploaded), set_t::bytes_t::uninitialized(packed_bytes, allocator_of<std::byte>(backend)).value,
               set_t::outputs_t::uninitialized(output_count, allocator_of<nk::f32_t>(backend)).value};
        if (set.queries.empty() || set.packed.empty() || set.output.empty()) return loop.skip("set allocation failed");
        if (!succeeded(loop, backend.zero(set.packed.raw_values_data(), packed_bytes))) return;
        if (!succeeded(loop, backend.zero(set.output.raw_values_data(), set.output.size_bytes()))) return;
        nk_status_t const submission_status = attention_pack<input_t>(
            backend, pack_fn, shape, key_scales.operand(keys_uploaded.raw_values_data()),
            value_scales.operand(values_uploaded.raw_values_data()), directory.raw_values_data(),
            set.packed.raw_values_data());
        nk_status_t const completion_status = backend.synchronize();
        if (!succeeded(loop, submission_status) || !succeeded(loop, completion_status)) return;
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        set_t &set = sets[index];
        return attend<visibility_, input_t>(backend, attention_fn, shape, directory.raw_values_data(),
                                            query_scales.operand(set.queries.raw_values_data()),
                                            set.packed.raw_values_data(), set.output.raw_values_data(), nullptr,
                                            scratch.raw_values_data(), workspace_bytes);
    });
    if (timed) report_attention(loop, visibility_, shape);
}

/** Runs one attention row of @p shape under @p visibility_ on @p backend. */
template <nk_dtype_t input_dtype_, attention_visibility_t visibility_, typename backend_type_,
          typename pack_size_kernel_type_, typename pack_kernel_type_, typename attention_kernel_type_>
void run_attention_row(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                       pack_kernel_type_ pack_fn, attention_kernel_type_ attention_fn, attention_shape_t shape,
                       backend_type_ backend) {
    run_benchmark(env, attention_row_name(name, visibility_, shape),
                  measure_attention<input_dtype_, visibility_, backend_type_, pack_size_kernel_type_, pack_kernel_type_,
                                    attention_kernel_type_>,
                  backend, packed_size_fn, pack_fn, attention_fn, shape);
}

/** Bidirectional and causal rows per @c attention_shapes entry, plus a 1024-key window where it
 *  hides keys. */
template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename attention_kernel_type_>
void run_attention(bench_settings_t const &env, std::string const &name, pack_size_kernel_type_ packed_size_fn,
                   pack_kernel_type_ pack_fn, attention_kernel_type_ attention_fn, backend_type_ backend = {}) {
    for (attention_shape_t const shape : attention_shapes(env)) {
        run_attention_row<input_dtype_, attention_visibility_t::bidirectional_k, backend_type_>(
            env, name, packed_size_fn, pack_fn, attention_fn, shape, backend);
        run_attention_row<input_dtype_, attention_visibility_t::causal_k, backend_type_>(
            env, name, packed_size_fn, pack_fn, attention_fn, shape, backend);
        if (attention_window_clips(shape))
            run_attention_row<input_dtype_, attention_visibility_t::causal_window_1024_k, backend_type_>(
                env, name, packed_size_fn, pack_fn, attention_fn, shape, backend);
    }
}

/** One rotation slot of the gradients: the forward's inputs and results, the output gradient, and
 *  the gradients written. */
template <typename backend_type_, typename input_type_>
struct attention_gradients_set {
    using queries_t = nk::vector<input_type_, typename backend_type_::template allocator<input_type_>>;
    using bytes_t = nk::vector<std::byte, typename backend_type_::template allocator<std::byte>>;
    using floats_t = nk::vector<nk::f32_t, typename backend_type_::template allocator<nk::f32_t>>;

    queries_t queries;
    bytes_t packed;
    floats_t output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient;
};

/** Times the gradients of one segment of @p shape under @p visibility_: pack and forward once per
 *  set for O and the log-sum-exps, then the gradients over rotating sets. */
template <nk_dtype_t input_dtype_, attention_visibility_t visibility_, typename backend_type_,
          typename pack_size_kernel_type_, typename pack_kernel_type_, typename attention_kernel_type_,
          typename gradients_kernel_type_>
void measure_attention_gradients(loop_t &loop, bench_settings_t const &env, backend_type_ backend,
                                 pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                 attention_kernel_type_ attention_fn, gradients_kernel_type_ gradients_fn,
                                 attention_shape_t shape) {
    constexpr nk_dtype_t element_dtype_ = nk_block_scaled_format_of_dtype(input_dtype_).element_dtype;
    using input_t = typename nk::type_for<element_dtype_>::type;
    using set_t = attention_gradients_set<backend_type_, input_t>;
    using floats_t = typename set_t::floats_t;
    auto const [queries, keys, values] = random_attention<element_dtype_>(shape, env.seed);
    unit_block_scales<input_dtype_, backend_type_> query_scales, key_scales, value_scales;
    std::size_t const query_stride = attention_row_bytes<input_t>(shape.head_count * shape.depth);
    std::size_t const key_stride = attention_row_bytes<input_t>(shape.key_value_head_count * shape.depth);
    if (!succeeded(loop, query_scales.initialize(backend, shape.queries, query_stride)) ||
        !succeeded(loop, key_scales.initialize(backend, shape.keys, key_stride)) ||
        !succeeded(loop, value_scales.initialize(backend, shape.keys, key_stride)))
        return;
    auto const [keys_uploaded, keys_uploaded_status] = upload(backend, keys.values_data(), keys.size());
    if (!nk::succeeded(keys_uploaded_status)) return loop.skip(nk::status_name(keys_uploaded_status));
    auto const [values_uploaded, values_uploaded_status] = upload(backend, values.values_data(), values.size());
    if (!nk::succeeded(values_uploaded_status)) return loop.skip(nk::status_name(values_uploaded_status));
    nk_u32_t const offsets[4] = {0, nk_u32_t(shape.keys), 0, nk_u32_t(shape.queries)};
    auto const [directory, directory_status] = upload(backend, offsets, 4);
    if (!nk::succeeded(directory_status)) return loop.skip(nk::status_name(directory_status));
    if (keys_uploaded.empty() || values_uploaded.empty() || directory.empty())
        return loop.skip("input allocation failed");
    nk_workspace_t pack_workspace {};
    if (!succeeded(loop, packed_size_fn(shape.key_value_head_count, shape.depth, shape.keys, 1, &pack_workspace)))
        return;
    nk_size_t const packed_bytes = pack_workspace.device.fastest_bytes;
    std::size_t workspace_bytes = 0;
    if constexpr (!std::is_same_v<backend_type_, host_backend_t>) {
        auto const [workspace, workspace_status] =
            nk::attention_packed_gradients_workspace<typename nk::type_for<input_dtype_>::type>(
                shape.head_count, shape.key_value_head_count, shape.depth, shape.queries,
                attention_keys_before(visibility_), attention_keys_after(visibility_),
                nk::stream<backend_type_::template allocator<char>::vendor_k>::from_raw(backend.capabilities,
                                                                                        backend.stream));
        if (!succeeded(loop, static_cast<nk_status_t>(workspace_status))) return;
        workspace_bytes = workspace.device.fastest_bytes;
    }
    // One workspace serves every set, as the calls run in the order of one stream
    auto [scratch, scratch_status] = set_t::bytes_t::uninitialized(workspace_bytes, allocator_of<std::byte>(backend));
    if (nk::failed(scratch_status)) return loop.skip("scratch allocation failed");
    std::size_t const output_count = shape.queries * shape.head_count * shape.depth;
    std::size_t const key_value_count = shape.keys * shape.key_value_head_count * shape.depth;
    std::size_t const float_count = 3 * output_count + shape.queries * shape.head_count + 2 * key_value_count;
    std::vector<set_t> sets(
        backend.input_sets(bytes_t {queries.size_bytes() + packed_bytes + float_count * sizeof(nk_f32_t)}));
    auto const floats = [&](std::size_t count) {
        return floats_t::uninitialized(count, allocator_of<nk::f32_t>(backend)).value;
    };
    for (set_t &set : sets) {
        auto [uploaded, upload_status] = upload(backend, queries.values_data(), queries.size());
        if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
        auto [output_gradient, gradient_status] = random_upload<nk_f32_k>(backend, output_count, env.seed);
        if (!nk::succeeded(gradient_status)) return loop.skip(nk::status_name(gradient_status));
        set = {std::move(uploaded),
               set_t::bytes_t::uninitialized(packed_bytes, allocator_of<std::byte>(backend)).value,
               floats(output_count),
               std::move(output_gradient),
               floats(shape.queries * shape.head_count),
               floats(output_count),
               floats(key_value_count),
               floats(key_value_count)};
        if (set.queries.empty() || set.packed.empty() || set.output.empty() || set.output_gradient.empty() ||
            set.log_sum_exp.empty() || set.query_gradient.empty() || set.key_gradient.empty() ||
            set.value_gradient.empty())
            return loop.skip("set allocation failed");
        if (!succeeded(loop, backend.zero(set.packed.raw_values_data(), packed_bytes))) return;
        nk_status_t submission_status = attention_pack<input_t>(
            backend, pack_fn, shape, key_scales.operand(keys_uploaded.raw_values_data()),
            value_scales.operand(values_uploaded.raw_values_data()), directory.raw_values_data(),
            set.packed.raw_values_data());
        if (submission_status == nk_success_k)
            submission_status = attend<visibility_, input_t>(backend, attention_fn, shape, directory.raw_values_data(),
                                                             query_scales.operand(set.queries.raw_values_data()),
                                                             set.packed.raw_values_data(), set.output.raw_values_data(),
                                                             set.log_sum_exp.raw_values_data(), nullptr, 0);
        nk_status_t const completion_status = backend.synchronize();
        if (!succeeded(loop, submission_status) || !succeeded(loop, completion_status)) return;
    }
    std::size_t const output_stride = shape.head_count * shape.depth * sizeof(nk_f32_t);
    std::size_t const gradient_stride = shape.key_value_head_count * shape.depth * sizeof(nk_f32_t);
    nk_f32_t const scale = 1.0f / std::sqrt(float(shape.depth));
    nk_u32_t const *key_offsets = directory.raw_values_data(), *query_offsets = key_offsets + 2;
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        set_t &set = sets[index];
        return backend.call(gradients_fn, shape.head_count, shape.key_value_head_count, shape.depth, query_offsets,
                            shape.queries, scale, attention_keys_before(visibility_), attention_keys_after(visibility_),
                            query_scales.operand(set.queries.raw_values_data()), query_stride,
                            set.packed.raw_values_data(), set.output.raw_values_data(),
                            set.output_gradient.raw_values_data(), output_stride, set.log_sum_exp.raw_values_data(),
                            set.query_gradient.raw_values_data(), output_stride, set.key_gradient.raw_values_data(),
                            set.value_gradient.raw_values_data(), gradient_stride, std::size_t(0),
                            shape.key_value_head_count, scratch.raw_values_data(), workspace_bytes);
    });
    if (timed) report_attention(loop, visibility_, shape, 10.0);
}

/** Runs one gradients row of @p shape under @p visibility_ on @p backend. */
template <nk_dtype_t input_dtype_, attention_visibility_t visibility_, typename backend_type_,
          typename pack_size_kernel_type_, typename pack_kernel_type_, typename attention_kernel_type_,
          typename gradients_kernel_type_>
void run_attention_gradients_row(bench_settings_t const &env, std::string const &name,
                                 pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                 attention_kernel_type_ attention_fn, gradients_kernel_type_ gradients_fn,
                                 attention_shape_t shape, backend_type_ backend) {
    run_benchmark(env, attention_row_name(name, visibility_, shape),
                  measure_attention_gradients<input_dtype_, visibility_, backend_type_, pack_size_kernel_type_,
                                              pack_kernel_type_, attention_kernel_type_, gradients_kernel_type_>,
                  backend, packed_size_fn, pack_fn, attention_fn, gradients_fn, shape);
}

/** Bidirectional and causal gradient rows per @c attention_shapes entry, plus a 1024-key window
 *  where it hides keys, the forward of the same mask providing O and the log-sum-exps. */
template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename pack_size_kernel_type_,
          typename pack_kernel_type_, typename attention_kernel_type_, typename gradients_kernel_type_>
void run_attention_gradients(bench_settings_t const &env, std::string const &name,
                             pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                             attention_kernel_type_ attention_fn, gradients_kernel_type_ gradients_fn,
                             backend_type_ backend = {}) {
    for (attention_shape_t const shape : attention_shapes(env)) {
        run_attention_gradients_row<input_dtype_, attention_visibility_t::bidirectional_k, backend_type_>(
            env, name, packed_size_fn, pack_fn, attention_fn, gradients_fn, shape, backend);
        run_attention_gradients_row<input_dtype_, attention_visibility_t::causal_k, backend_type_>(
            env, name, packed_size_fn, pack_fn, attention_fn, gradients_fn, shape, backend);
        if (attention_window_clips(shape))
            run_attention_gradients_row<input_dtype_, attention_visibility_t::causal_window_1024_k, backend_type_>(
                env, name, packed_size_fn, pack_fn, attention_fn, gradients_fn, shape, backend);
    }
}

/** Measures an in-place NeoX split-half RoPE kernel over @p rows single-head rows, all pairs
 *  rotated. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void measure_attention_rope(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                            std::size_t rows, std::size_t dimensions) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using values_t = nk::vector<input_t, typename backend_type_::template allocator<input_t>>;
    std::size_t const count = rows * dimensions, angles = rows * dimensions / 2;
    std::size_t const stride = dimensions * sizeof(typename input_t::raw_t);
    // An exact quarter-turn preserves values across repeated in-place rounds.
    std::vector<nk::f32_t> const cosines_host(angles, nk::f32_t(0)), sines_host(angles, nk::f32_t(1));
    auto const [cosines, cosines_status] = upload(backend, cosines_host.data(), angles);
    if (!nk::succeeded(cosines_status)) return loop.skip(nk::status_name(cosines_status));
    auto const [sines, sines_status] = upload(backend, sines_host.data(), angles);
    if (!nk::succeeded(sines_status)) return loop.skip(nk::status_name(sines_status));
    if (cosines.empty() || sines.empty()) return loop.skip("angle allocation failed");
    std::vector<values_t> sets(backend.input_sets(dtype_bytes(input_dtype_, count)));
    for (values_t &set : sets) {
        auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
        if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
        set = std::move(uploaded);
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        auto *tokens = sets[index].raw_values_data();
        return backend.call(kernel, tokens, cosines.raw_values_data(), sines.raw_values_data(), tokens, rows,
                            std::size_t(1), dimensions, stride, stride);
    });
    if (timed) loop.byte_rate(double(dtype_bytes(input_dtype_, count).value));
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_ = void>
void run_attention_rope(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel,
                        backend_type_ backend = {}) {
    std::size_t const rows = backend.token_rows(env), dimensions = env.dense_dimensions;
    run_benchmark(env, token_rows_name(name, rows, dimensions),
                  measure_attention_rope<input_dtype_, backend_type_, kernel_type_ *>, backend, kernel, rows,
                  dimensions);
}

#pragma endregion Attention

#pragma region Token Rows

/** Times the element-wise @p kernel_kind_, a sum, scale, blend or FMA, over @p count values with
 *  α = 0.2 and β = 0.3 in the input's @c scale_t, as real parts when it is complex; @c bytes
 *  counts the inputs. */
template <nk_dtype_t input_dtype_, nk_kernel_kind_t kernel_kind_, typename backend_type_, typename kernel_type_>
void measure_each(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                  std::size_t count) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using scale_t = typename input_t::scale_t;
    using values_t = nk::vector<input_t, typename backend_type_::template allocator<input_t>>;
    std::size_t const inputs = kernel_kind_ == nk_kernel_each_fma_k     ? 3
                               : kernel_kind_ == nk_kernel_each_scale_k ? 1
                                                                        : 2;
    scale_t const host_coefficients[2] = {{0.2f}, {0.3f}};
    auto const [coefficients, coefficients_status] = upload(backend, host_coefficients, 2);
    if (!nk::succeeded(coefficients_status)) return loop.skip(nk::status_name(coefficients_status));
    if (coefficients.empty()) return loop.skip("coefficient allocation failed");
    auto const *alpha = coefficients.raw_values_data(), *beta = alpha + 1;
    std::vector<std::array<values_t, 4>> sets(backend.input_sets(dtype_bytes(input_dtype_, (inputs + 1) * count)));
    for (std::array<values_t, 4> &set : sets) {
        for (std::size_t input = 0; input != inputs; ++input) {
            auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
            if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
            set[input] = std::move(uploaded);
        }
        set[3] = values_t::uninitialized(count, allocator_of<input_t>(backend)).value;
        if (set[3].empty()) return loop.skip("set allocation failed");
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        auto &set = sets[index];
        if constexpr (kernel_kind_ == nk_kernel_each_add_k)
            return backend.call(kernel, set[0].raw_values_data(), set[1].raw_values_data(), count,
                                set[3].raw_values_data());
        else if constexpr (kernel_kind_ == nk_kernel_each_scale_k)
            return backend.call(kernel, set[0].raw_values_data(), count, alpha, beta, set[3].raw_values_data());
        else if constexpr (kernel_kind_ == nk_kernel_each_blend_k)
            return backend.call(kernel, set[0].raw_values_data(), set[1].raw_values_data(), count, alpha, beta,
                                set[3].raw_values_data());
        else
            return backend.call(kernel, set[0].raw_values_data(), set[1].raw_values_data(), set[2].raw_values_data(),
                                count, alpha, beta, set[3].raw_values_data());
    });
    if (timed) loop.byte_rate(double(dtype_bytes(input_dtype_, inputs * count).value));
}

template <nk_dtype_t input_dtype_, nk_kernel_kind_t kernel_kind_ = nk_kernel_unknown_k,
          typename backend_type_ = host_backend_t, typename kernel_type_ = void>
void run_each(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel, backend_type_ backend = {}) {
    std::size_t const rows = backend.token_rows(env), columns = env.batch_per_core;
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_each<input_dtype_, kernel_kind_, backend_type_, kernel_type_ *>, backend, kernel,
                  rows * columns);
}

/** Times SwiGLU over @p rows rows of @p columns gate and up values; @c bytes counts both inputs. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void measure_swiglu(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                    std::size_t rows, std::size_t columns) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using values_t = nk::vector<input_t, typename backend_type_::template allocator<input_t>>;
    std::size_t const count = rows * columns, stride = columns * sizeof(typename input_t::raw_t);
    std::vector<std::array<values_t, 3>> sets(backend.input_sets(dtype_bytes(input_dtype_, 3 * count)));
    for (std::array<values_t, 3> &set : sets) {
        {
            auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
            if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
            set[0] = std::move(uploaded);
        }
        {
            auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
            if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
            set[1] = std::move(uploaded);
        }
        set[2] = values_t::uninitialized(count, allocator_of<input_t>(backend)).value;
        if (set[0].empty() || set[1].empty() || set[2].empty()) return loop.skip("set allocation failed");
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        auto &set = sets[index];
        return backend.call(kernel, set[0].raw_values_data(), set[1].raw_values_data(), set[2].raw_values_data(), rows,
                            columns, stride, stride, stride, 1.0f, 1.0f);
    });
    if (timed) loop.byte_rate(double(dtype_bytes(input_dtype_, 2 * count).value));
}

template <nk_dtype_t input_dtype_, typename backend_type_ = host_backend_t, typename kernel_type_ = void>
void run_swiglu(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel,
                backend_type_ backend = {}) {
    std::size_t const rows = backend.token_rows(env), columns = env.batch_per_core;
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_swiglu<input_dtype_, backend_type_, kernel_type_ *>, backend, kernel, rows, columns);
}

/** Times RMSNorm over @p rows rows of @p columns values into @p output_dtype_, one group with a
 *  unit γ each; @c bytes counts the input. */
template <nk_dtype_t input_dtype_, nk_dtype_t output_dtype_, typename backend_type_, typename kernel_type_>
void measure_rmsnorm(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                     std::size_t rows, std::size_t columns) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using output_t = typename nk::type_for<output_dtype_>::type;
    using inputs_t = nk::vector<input_t, typename backend_type_::template allocator<input_t>>;
    using outputs_t = nk::vector<output_t, typename backend_type_::template allocator<output_t>>;
    std::size_t const count = rows * columns, input_stride = columns * sizeof(typename input_t::raw_t);
    std::size_t const output_stride = columns * sizeof(typename output_t::raw_t);
    std::vector<nk::f32_t> const ones(columns, nk::f32_t(1.0f));
    auto const [gamma, gamma_status] = upload(backend, ones.data(), columns);
    if (!nk::succeeded(gamma_status)) return loop.skip(nk::status_name(gamma_status));
    if (gamma.empty()) return loop.skip("gamma allocation failed");
    bytes_t const per_set {dtype_bytes(input_dtype_, count).value + dtype_bytes(output_dtype_, count).value};
    std::size_t const sets_count = backend.input_sets(per_set);
    std::vector<inputs_t> inputs(sets_count);
    std::vector<outputs_t> outputs(sets_count);
    for (std::size_t set = 0; set != sets_count; ++set) {
        {
            auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
            if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
            inputs[set] = std::move(uploaded);
        }
        outputs[set] = outputs_t::uninitialized(count, allocator_of<output_t>(backend)).value;
        if (inputs[set].empty() || outputs[set].empty()) return loop.skip("set allocation failed");
    }
    bool const timed = time_rotating(loop, backend, sets_count, [&](std::size_t index) {
        return backend.call(kernel, inputs[index].raw_values_data(), gamma.raw_values_data(),
                            outputs[index].raw_values_data(), rows, std::size_t(1), columns, input_stride,
                            output_stride, 1e-6f);
    });
    if (timed) loop.byte_rate(double(dtype_bytes(input_dtype_, count).value));
}

template <nk_dtype_t input_dtype_, nk_dtype_t output_dtype_ = input_dtype_, typename backend_type_ = host_backend_t,
          typename kernel_type_ = void>
void run_rmsnorm(bench_settings_t const &env, std::string const &name, kernel_type_ *kernel,
                 backend_type_ backend = {}) {
    std::size_t const rows = backend.token_rows(env), columns = env.batch_per_core;
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_rmsnorm<input_dtype_, output_dtype_, backend_type_, kernel_type_ *>, backend, kernel, rows,
                  columns);
}

/** Times a bulk cast of @p count random @p from_dtype_ values into @p to_dtype_. @c bytes counts
 *  the input and the output once. */
template <nk_dtype_t from_dtype_, nk_dtype_t to_dtype_, typename backend_type_, typename kernel_type_>
void measure_cast_rows(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                       std::size_t count) {
    using from_t = typename nk::type_for<from_dtype_>::type;
    using to_t = typename nk::type_for<to_dtype_>::type;
    using sources_t = nk::vector<from_t, typename backend_type_::template allocator<from_t>>;
    using targets_t = nk::vector<to_t, typename backend_type_::template allocator<to_t>>;
    bytes_t const per_set {dtype_bytes(from_dtype_, count).value + dtype_bytes(to_dtype_, count).value};
    std::size_t const sets_count = backend.input_sets(per_set);
    std::vector<sources_t> sources(sets_count);
    std::vector<targets_t> targets(sets_count);
    for (std::size_t set = 0; set != sets_count; ++set) {
        {
            auto [uploaded, upload_status] = random_upload<from_dtype_>(backend, count, env.seed);
            if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
            sources[set] = std::move(uploaded);
        }
        targets[set] = targets_t::uninitialized(count, allocator_of<to_t>(backend)).value;
        if (sources[set].empty() || targets[set].empty()) return loop.skip("set allocation failed");
    }
    bool const timed = time_rotating(loop, backend, sets_count, [&](std::size_t index) {
        return backend.call(kernel, static_cast<void const *>(sources[index].raw_values_data()), from_dtype_,
                            static_cast<void *>(targets[index].raw_values_data()), to_dtype_, count);
    });
    if (timed) loop.byte_rate(double(per_set.value));
}

/** Whether a block-scaled row times encoding F32 into its format or decoding the format to F32. */
enum class block_scaled_direction_t { encode_k, decode_k };

/** Times encoding @p count random F32 values into @p dtype_, its tensor scale set to one, or
 *  decoding that encoding back. @c bytes counts the F32 values, elements and scales once. */
template <block_scaled_direction_t direction_, nk_dtype_t dtype_, typename backend_type_, typename kernel_type_>
void measure_block_scaled_rows(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                               std::size_t count) {
    using values_t = nk::vector<nk::f32_t, typename backend_type_::template allocator<nk::f32_t>>;
    using codes_t = nk::vector<std::byte, typename backend_type_::template allocator<std::byte>>;
    using block_t = typename nk::type_for<dtype_>::type;
    using cref_t = typename block_t::cref_t;
    using ref_t = typename block_t::ref_t;
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(dtype_);
    std::size_t const elements_bytes = nk_block_scaled_elements_size(count, format);
    std::size_t const scales_bytes = nk_block_scaled_scales_size(count, format);
    nk_f32_t const unit_scale = 1.0f;
    auto [tensor_scale_bytes, tensor_scale_bytes_status] = upload(backend, reinterpret_cast<char const *>(&unit_scale),
                                                                  sizeof(unit_scale));
    if (!nk::succeeded(tensor_scale_bytes_status)) return loop.skip(nk::status_name(tensor_scale_bytes_status));
    if (tensor_scale_bytes.empty()) return loop.skip("tensor scale allocation failed");
    auto *tensor_scale = reinterpret_cast<nk_f32_t *>(tensor_scale_bytes.raw_values_data());
    bytes_t const per_set {count * sizeof(nk_f32_t) + elements_bytes + scales_bytes};
    std::size_t const sets_count = backend.input_sets(per_set);
    std::vector<values_t> values(sets_count);
    std::vector<codes_t> elements(sets_count), scales(sets_count);
    std::vector<ref_t> refs(sets_count);
    std::vector<cref_t> crefs(sets_count);
    for (std::size_t set = 0; set != sets_count; ++set) {
        {
            auto [uploaded, upload_status] = random_upload<nk_f32_k>(backend, count, env.seed);
            if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
            values[set] = std::move(uploaded);
        }
        elements[set] = codes_t::uninitialized(elements_bytes, allocator_of<std::byte>(backend)).value;
        scales[set] = codes_t::uninitialized(scales_bytes, allocator_of<std::byte>(backend)).value;
        if (values[set].empty() || elements[set].empty() || scales[set].empty())
            return loop.skip("set allocation failed");
        refs[set].elements = reinterpret_cast<typename block_t::element_t::raw_t *>(elements[set].raw_values_data());
        refs[set].scales = reinterpret_cast<typename block_t::scale_t::raw_t *>(scales[set].raw_values_data());
        crefs[set].elements = refs[set].elements;
        crefs[set].scales = refs[set].scales;
        if constexpr (format.tensor_scale_dtype == nk_f32_k) refs[set].tensor_scale = tensor_scale;
        if constexpr (format.tensor_scale_dtype == nk_f32_k) crefs[set].tensor_scale = tensor_scale;
        nk_status_t const submission_status = backend.call(kernel,
                                                           static_cast<void const *>(values[set].raw_values_data()),
                                                           nk_f32_k, static_cast<void *>(&refs[set]), dtype_, count);
        nk_status_t const completion_status = backend.synchronize();
        if (!succeeded(loop, submission_status) || !succeeded(loop, completion_status)) return;
    }
    bool const timed = time_rotating(loop, backend, sets_count, [&](std::size_t index) {
        if constexpr (direction_ == block_scaled_direction_t::encode_k)
            return backend.call(kernel, static_cast<void const *>(values[index].raw_values_data()), nk_f32_k,
                                static_cast<void *>(&refs[index]), dtype_, count);
        else
            return backend.call(kernel, static_cast<void const *>(&crefs[index]), dtype_,
                                static_cast<void *>(values[index].raw_values_data()), nk_f32_k, count);
    });
    if (timed) loop.byte_rate(double(per_set.value));
}

/** Times the sum and sum of squares of @p count random @p input_dtype_ values. @c bytes counts the
 *  input once. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void measure_moments_rows(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                          std::size_t count) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using sum_t = typename input_t::reduce_moments_sum_t;
    using sumsq_t = typename input_t::reduce_moments_sumsq_t;
    using values_t = nk::vector<input_t, typename backend_type_::template allocator<input_t>>;
    auto sum = nk::vector<sum_t, typename backend_type_::template allocator<sum_t>>::uninitialized(
                   1, allocator_of<sum_t>(backend))
                   .value;
    auto sumsq = nk::vector<sumsq_t, typename backend_type_::template allocator<sumsq_t>>::uninitialized(
                     1, allocator_of<sumsq_t>(backend))
                     .value;
    if (sum.empty() || sumsq.empty()) return loop.skip("output allocation failed");
    std::vector<values_t> sets(backend.input_sets(dtype_bytes(input_dtype_, count)));
    for (values_t &set : sets) {
        auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
        if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
        set = std::move(uploaded);
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        return backend.call(kernel, sets[index].raw_values_data(), count, sizeof(typename input_t::raw_t),
                            sum.raw_values_data(), sumsq.raw_values_data());
    });
    if (timed) loop.byte_rate(double(dtype_bytes(input_dtype_, count).value));
}

/** Times the first minimum and maximum of @p count random @p input_dtype_ values with their
 *  indices. @c bytes counts the input once. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void measure_minmax_rows(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                         std::size_t count) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using value_t = typename input_t::reduce_minmax_value_t;
    using values_t = nk::vector<input_t, typename backend_type_::template allocator<input_t>>;
    auto extrema = nk::vector<value_t, typename backend_type_::template allocator<value_t>>::uninitialized(
                       2, allocator_of<value_t>(backend))
                       .value;
    auto indices = nk::vector<nk::u64_t, typename backend_type_::template allocator<nk::u64_t>>::uninitialized(
                       2, allocator_of<nk::u64_t>(backend))
                       .value;
    if (extrema.empty() || indices.empty()) return loop.skip("output allocation failed");
    auto *index_values = reinterpret_cast<nk_size_t *>(indices.raw_values_data());
    std::vector<values_t> sets(backend.input_sets(dtype_bytes(input_dtype_, count)));
    for (values_t &set : sets) {
        auto [uploaded, upload_status] = random_upload<input_dtype_>(backend, count, env.seed);
        if (!nk::succeeded(upload_status)) return loop.skip(nk::status_name(upload_status));
        set = std::move(uploaded);
    }
    bool const timed = time_rotating(loop, backend, sets.size(), [&](std::size_t index) {
        return backend.call(kernel, sets[index].raw_values_data(), count, sizeof(typename input_t::raw_t),
                            extrema.raw_values_data(), index_values, extrema.raw_values_data() + 1, index_values + 1);
    });
    if (timed) loop.byte_rate(double(dtype_bytes(input_dtype_, count).value));
}

template <nk_dtype_t from_dtype_, nk_dtype_t to_dtype_, typename backend_type_, typename kernel_type_>
void run_cast_rows(bench_settings_t const &env, std::string const &name, kernel_type_ kernel, std::size_t rows,
                   std::size_t columns, backend_type_ backend) {
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_cast_rows<from_dtype_, to_dtype_, backend_type_, kernel_type_>, backend, kernel,
                  rows * columns);
}

template <block_scaled_direction_t direction_, nk_dtype_t dtype_, typename backend_type_, typename kernel_type_>
void run_block_scaled_rows(bench_settings_t const &env, std::string const &name, kernel_type_ kernel, std::size_t rows,
                           std::size_t columns, backend_type_ backend) {
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_block_scaled_rows<direction_, dtype_, backend_type_, kernel_type_>, backend, kernel,
                  rows * columns);
}

template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void run_moments_rows(bench_settings_t const &env, std::string const &name, kernel_type_ kernel, std::size_t rows,
                      std::size_t columns, backend_type_ backend) {
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_moments_rows<input_dtype_, backend_type_, kernel_type_>, backend, kernel, rows * columns);
}

template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void run_minmax_rows(bench_settings_t const &env, std::string const &name, kernel_type_ kernel, std::size_t rows,
                     std::size_t columns, backend_type_ backend) {
    run_benchmark(env, token_rows_name(name, rows, columns),
                  measure_minmax_rows<input_dtype_, backend_type_, kernel_type_>, backend, kernel, rows * columns);
}

#pragma endregion Token Rows

#pragma region Shapes

/** One shape row's clouds: @p rows of @p row_points against @p columns of @p column_points. */
struct shapes_tile_t {
    std::size_t rows, columns, row_points, column_points;
};

/** The tiles that keep a data-center GPU busy on the kinds whose pairs finish in a pass. */
inline constexpr shapes_tile_t shapes_flips_tile_k {512, 512, 256, 256}, shapes_rmsds_tile_k {4096, 4096, 300, 300};

/** Launches a shape @p kernel, whichever kind the aliases of @p input_type_ say it is, over every
 *  row cloud, with no rotations and every pair scored in full. */
template <typename input_type_, typename backend_type_, typename kernel_type_>
nk_status_t call_shapes_packed(backend_type_ &backend, kernel_type_ kernel, void const *a_host, void const *a_device,
                               void const *b_host, void const *b_device, nk_size_t rows, nk_size_t columns,
                               typename input_type_::shapes_distance_t::raw_t *results, std::byte *workspace,
                               nk_size_t workspace_bytes) {
    using input_t = input_type_;
    using distance_t = typename input_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    nk_size_t const results_stride = columns * sizeof(raw_distance_t), first_row = 0;
    nk_f32_t *const no_rotations = nullptr;
    raw_distance_t const unbounded = distance_t::positive_infinity().raw_;
    if constexpr (std::is_same_v<kernel_type_, typename input_t::rmsds_packed_kernel_t>)
        return backend.call(kernel, a_host, a_device, b_host, b_device, results, results_stride, first_row, rows);
    else if constexpr (std::is_same_v<kernel_type_, typename input_t::hausdorffs_packed_kernel_t>)
        return backend.call(kernel, a_host, a_device, b_host, b_device, results, results_stride, first_row, rows,
                            no_rotations, &unbounded);
    else if constexpr (std::is_same_v<kernel_type_, typename input_t::chamfers_packed_kernel_t>)
        return backend.call(kernel, a_host, a_device, b_host, b_device, results, results_stride, first_row, rows,
                            no_rotations, &unbounded, workspace, workspace_bytes);
    else
        return backend.call(kernel, a_host, a_device, b_host, b_device, results, results_stride, first_row, rows,
                            no_rotations, workspace, workspace_bytes);
}

/** Times a shape @p kernel over one @p tile per rotating set. The serial routine every capability
 *  reads packs both sides on the host, which keeps the host blocks and uploads the device ones. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void measure_shapes_packed(loop_t &loop, bench_settings_t const &env, backend_type_ backend, kernel_type_ kernel,
                           shapes_tile_t tile) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using distance_t = typename input_t::shapes_distance_t;
    using blocks_t = nk::vector<std::byte, typename backend_type_::template allocator<std::byte>>;
    using outputs_t = nk::vector<distance_t, typename backend_type_::template allocator<distance_t>>;

    std::vector<nk_u32_t> row_offsets(tile.rows + 1), column_offsets(tile.columns + 1);
    for (std::size_t cloud = 0; cloud <= tile.rows; ++cloud) row_offsets[cloud] = nk_u32_t(cloud * tile.row_points);
    for (std::size_t cloud = 0; cloud <= tile.columns; ++cloud)
        column_offsets[cloud] = nk_u32_t(cloud * tile.column_points);
    nk_kernel_punned_t size = nullptr, pack = nullptr;
    nk_capability_t capability = 0;
    if (nk_find_kernel_punned(nk_kernel_shapes_pack_size_k, input_t::dtype(), nk_cap_serial_k, &size, &capability) !=
            nk_success_k ||
        nk_find_kernel_punned(nk_kernel_shapes_pack_k, input_t::dtype(), nk_cap_serial_k, &pack, &capability) !=
            nk_success_k)
        return loop.skip("no pack kernel");
    auto const pack_size = reinterpret_cast<typename input_t::shapes_pack_size_kernel_t>(size);
    auto const pack_clouds = reinterpret_cast<typename input_t::shapes_pack_kernel_t>(pack);
    nk_workspace_t row_workspace {}, column_workspace {};
    if (pack_size(row_offsets.data(), tile.rows, &row_workspace) != nk_success_k ||
        pack_size(column_offsets.data(), tile.columns, &column_workspace) != nk_success_k)
        return loop.skip("pack size failed");
    nk_size_t const row_host = row_workspace.host.fastest_bytes, row_device = row_workspace.device.fastest_bytes;
    nk_size_t const column_host = column_workspace.host.fastest_bytes,
                    column_device = column_workspace.device.fastest_bytes;
    nk_size_t workspace_bytes = 0;
    if (!workspace_size_bytes(loop, backend, workspace_bytes, kernel, tile.row_points, tile.column_points)) return;

    // Each set holds the row blocks, then the column blocks, the host ones on the host
    std::size_t const column_host_offset = nk_size_round_up_to_multiple_(row_host, nk_default_alignment_k);
    std::size_t const column_device_offset = nk_size_round_up_to_multiple_(row_device, nk_default_alignment_k);
    std::size_t const host_set_bytes = column_host_offset +
                                       nk_size_round_up_to_multiple_(column_host, nk_default_alignment_k);
    std::size_t const set_bytes = column_device_offset +
                                  nk_size_round_up_to_multiple_(column_device, nk_default_alignment_k);
    std::size_t const sets_count = backend.input_sets(bytes_t {set_bytes});

    auto [devices, devices_status] = blocks_t::uninitialized(sets_count * set_bytes, allocator_of<std::byte>(backend));
    auto [scratch, scratch_status] = blocks_t::uninitialized(workspace_bytes, allocator_of<std::byte>(backend));
    auto [results, results_status] = outputs_t::uninitialized(tile.rows * tile.columns,
                                                              allocator_of<distance_t>(backend));
    if (nk::failed(devices_status) || nk::failed(scratch_status) || nk::failed(results_status))
        return loop.skip("allocation failed");

    nk::vector<std::byte> hosts = make_vector<std::byte>(sets_count * host_set_bytes);
    nk::vector<std::byte> staged = make_vector<std::byte>(set_bytes);
    nk::vector<input_t> row_points = make_vector<input_t>(tile.rows * tile.row_points * 3);
    nk::vector<input_t> column_points = make_vector<input_t>(tile.columns * tile.column_points * 3);
    split_mix_generator_t generator(env.seed);
    for (std::size_t set = 0; set != sets_count; ++set) {
        std::byte *host = hosts.raw_values_data() + set * host_set_bytes;
        nk::fill_uniform(generator, std::span<input_t>(row_points));
        nk::fill_uniform(generator, std::span<input_t>(column_points));
        if (pack_clouds(row_points.raw_values_data(), row_offsets.data(), tile.rows, host, staged.raw_values_data(), 0,
                        tile.rows, nullptr) != nk_success_k ||
            pack_clouds(column_points.raw_values_data(), column_offsets.data(), tile.columns, host + column_host_offset,
                        staged.raw_values_data() + column_device_offset, 0, tile.columns, nullptr) != nk_success_k)
            return loop.skip("pack failed");
        if (!succeeded(loop,
                       backend.copy(devices.raw_values_data() + set * set_bytes, staged.raw_values_data(), set_bytes)))
            return;
    }

    bool const timed = time_rotating(loop, backend, sets_count, [&](std::size_t set) {
        std::byte const *host = hosts.raw_values_data() + set * host_set_bytes;
        std::byte const *device = devices.raw_values_data() + set * set_bytes;
        return call_shapes_packed<input_t>(backend, kernel_of(kernel), host, device, host + column_host_offset,
                                           device + column_device_offset, tile.rows, tile.columns,
                                           results.raw_values_data(), scratch.raw_values_data(), workspace_bytes);
    });
    if (timed) loop.rate("distances", static_cast<double>(tile.rows * tile.columns));
}

/** Runs @p kernel over each of @p tiles; a row names both cloud sizes only where they differ. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void run_shapes_packed(bench_settings_t const &env, std::string const &name, backend_type_ const &backend,
                       kernel_type_ kernel, std::initializer_list<shapes_tile_t> tiles) {
    for (shapes_tile_t const tile : tiles) {
        std::string const row_name = tile.row_points == tile.column_points
                                         ? fmt::format("{}<{}x{}x{}>", name, tile.rows, tile.columns, tile.row_points)
                                         : fmt::format("{}<{}x{}x{}x{}>", name, tile.rows, tile.columns,
                                                       tile.row_points, tile.column_points);
        run_benchmark(env, row_name, measure_shapes_packed<input_dtype_, backend_type_, kernel_type_>, backend, kernel,
                      tile);
    }
}

/** Runs @p kernel on one cloud against many and a square tile on the host, and on a device on the
 *  256 × 256 tile that keeps a GPU busy, or the 16 × 16 one a transport solver ends in a round. */
template <nk_dtype_t input_dtype_, typename backend_type_, typename kernel_type_>
void run_shapes_packed(bench_settings_t const &env, std::string const &name, backend_type_ const &backend,
                       kernel_type_ kernel) {
    using input_t = typename nk::type_for<input_dtype_>::type;
    using transport_t = scratch_kernel<typename input_t::wassersteinprocrustes_packed_kernel_t,
                                       typename input_t::shapes_packed_workspace_kernel_t>;
    std::size_t const points = env.shape_points;
    if constexpr (std::is_base_of_v<device_backend_t, backend_type_>) {
        std::size_t const side = std::is_same_v<kernel_type_, transport_t> ? 16 : 256;
        run_shapes_packed<input_dtype_>(env, name, backend, kernel, {{side, side, points, points}});
    }
    else run_shapes_packed<input_dtype_>(env, name, backend, kernel, {{1, 16, points, points}, {8, 8, points, points}});
}

#pragma endregion Shapes

} // namespace ashvardanian::numkong::bench

#endif // NUMKONG_BENCH_CROSS_HPP
