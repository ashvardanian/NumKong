/**
 *  @file test/harness.hpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief C++ test suite with precision analysis using double-double arithmetic.
 *
 *  This test suite compares NumKong operations against high-precision references, like our
 *  @c f118_t double-double type, and reports ULP, absolute, and relative error statistics. Every
 *  kernel is a case labelled @c family.dtype.capability , like @c dot.f32.haswell , skipped on a
 *  machine without that capability.
 *
 *  Environment Variables, each overridden by its flag, like <tt>--time-limit 200ms</tt>:
 *
 *  @verbatim
 *  Variable                     Flag                   Default    Meaning
 *  NUMKONG_SEED                 --seed                 42         Unsigned 64-bit seed for random inputs, or random
 *  NUMKONG_FILTER               --filter               none       Regex searched in case labels
 *  NUMKONG_SCALE                --scale                1          Multiplies each case's time limit, like 0.1 or 10
 *  NUMKONG_TRAP_ON_FAILURE      --trap-on-failure      0          Anything but 0 traps at the first failed check
 *  NUMKONG_NO_SKIPS             --no-skips             0          Anything but 0 exits 3 when a case skipped
 *  NUMKONG_DEVICES              --devices              auto       Comma-separated backend:ordinal, like cuda:0,rocm:1
 *  NUMKONG_TIME_LIMIT           --time-limit           1s         Randomized trials per case, like 200ms, 1s or 2m
 *  NUMKONG_DIMS                 --dims                 1536       Dot and spatial dimension, the first of a list
 *  NUMKONG_CURVED_DIMS          --curved-dims          64         Curved dimension, the first of a list
 *  NUMKONG_SPARSE_DIMS          --sparse-dims          256        Sparse dimension, the first of a list
 *  NUMKONG_SHAPE_POINTS         --shape-points         32         Points per cloud for shape tests
 *  NUMKONG_DIMS_HEIGHT          --dims-height          1024       GEMM M dimension, the first of a list
 *  NUMKONG_DIMS_WIDTH           --dims-width           128        GEMM N dimension, the first of a list
 *  NUMKONG_DIMS_DEPTH           --dims-depth           1536       GEMM K dimension, the first of a list
 *  NUMKONG_IN_QEMU              --in-qemu              0          Anything but 0 shrinks shapes for emulated runs
 *  NUMKONG_ASSERT               --assert               1          0 only reports a failed accuracy check
 *  NUMKONG_SCALE_THRESHOLD      --scale-threshold      0.02       Max error over the largest reference, in (0, 1]
 *  NUMKONG_MAX_COORD_ANGLE      --max-coord-angle      180        Max geospatial angular separation, in (0, 180]
 *  NUMKONG_RANDOM_DISTRIBUTION  --random-distribution  lognormal  uniform, lognormal or cauchy
 *  @endverbatim
 */

#pragma once
#ifndef NUMKONG_TEST_HARNESS_HPP
#define NUMKONG_TEST_HARNESS_HPP

#include <cctype>  // `std::tolower`
#include <cmath>   // `std::fabs`, `std::isnan`, `std::ldexp`, `std::ilogb`
#include <cstddef> // `std::ptrdiff_t`
#include <cfenv>   // `std::feclearexcept`, `std::fetestexcept`
#include <cstdint> // `std::uint64_t`, `std::int32_t`, `std::int64_t`
#include <cstdio>  // `std::FILE`, `std::fflush`, `stdout`, `stderr`
#include <cstdlib> // `std::abort`, `std::exit`, `std::getenv`, `std::strtod`
#include <cstring> // `std::memcpy`, `std::strcmp`

#include <algorithm>       // `std::equal`
#include <array>           // `std::array`
#include <atomic>          // `std::atomic`
#include <bit>             // `std::countr_zero`
#include <charconv>        // `std::from_chars`
#include <chrono>          // `std::chrono::steady_clock`, `std::chrono::milliseconds`
#include <complex>         // `std::complex`
#include <functional>      // `std::invoke`
#include <limits>          // `std::numeric_limits`
#include <new>             // `std::bad_alloc`
#include <optional>        // `std::optional`
#include <random>          // `std::random_device`
#include <regex>           // `std::regex`, `std::regex_search`
#include <source_location> // `std::source_location`
#include <span>            // `std::span`
#include <string>          // `std::string`
#include <string_view>     // `std::string_view`
#include <system_error>    // `std::errc`
#include <thread>          // `std::this_thread::yield`
#include <tuple>           // `std::tuple`, `std::get`
#include <type_traits>     // `std::is_same_v`, `std::type_identity_t`
#include <utility>         // `std::index_sequence`, `std::move`
#include <vector>          // `std::vector`

#include <fmt/chrono.h> // `std::chrono::milliseconds` through `{}`
#include <fmt/format.h> // `fmt::print`, `fmt::println`, enums with `format_as`

#ifndef NUMKONG_ALLOW_ISA_REDIRECT
#define NUMKONG_ALLOW_ISA_REDIRECT 0
#endif

/** Optional BLAS/MKL integration for precision comparison */
#ifndef NUMKONG_COMPARE_TO_BLAS
#define NUMKONG_COMPARE_TO_BLAS 0
#endif // NUMKONG_COMPARE_TO_BLAS
#ifndef NUMKONG_COMPARE_TO_MKL
#define NUMKONG_COMPARE_TO_MKL 0
#endif // NUMKONG_COMPARE_TO_MKL
#ifndef NUMKONG_COMPARE_TO_ACCELERATE
#define NUMKONG_COMPARE_TO_ACCELERATE 0
#endif // NUMKONG_COMPARE_TO_ACCELERATE

/* Include reference library headers - MKL, Accelerate, or generic CBLAS */
#if NUMKONG_COMPARE_TO_MKL
#include <mkl.h> // MKL includes its own CBLAS interface
#elif NUMKONG_COMPARE_TO_ACCELERATE
#include <Accelerate/Accelerate.h> // `cblas_sgemm`
#elif NUMKONG_COMPARE_TO_BLAS
#include <cblas.h> // `cblas_sgemm`
#endif             // NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE || NUMKONG_COMPARE_TO_BLAS

/* In tests we want to make sure our custom floating-point routines are used instead of
 * compiler-provided native types. */
#undef NUMKONG_NATIVE_F16
#define NUMKONG_NATIVE_F16 0
#undef NUMKONG_NATIVE_BF16
#define NUMKONG_NATIVE_BF16 0

#include "numkong/numkong.h"  // `nk_capability_t`, `nk_f64_t`
#include "numkong/types.hpp"  // `f118_t`
#include "numkong/tensor.hpp" // `values`
#include "numkong/vector.hpp" // `nk::vector`
#include "numkong/memory.hpp" // `nk::heap_allocator`

#include "block_scaled.hpp" // `fill_random_block_scaled`, `block_scaled_code_bytes`
#include "settings.hpp"     // `common_settings_t`, `split_mix_generator_t`, `read_*_setting`, `print_line`

#if NUMKONG_OS_WINDOWS_
#include <csignal> // `std::signal`, `std::raise`
#include <io.h>    // `_write`
#elif !NUMKONG_ARCH_WASM_
#include <csignal>  // `std::signal`, `std::raise`, `SIGTRAP`
#include <unistd.h> // `write`, `STDERR_FILENO`
#endif
#if (defined(__GLIBC__) || NUMKONG_OS_APPLE_) && __has_include(<execinfo.h>)
#include <execinfo.h> // `backtrace`, `backtrace_symbols_fd`
#endif

namespace nk = ashvardanian::numkong;

namespace ashvardanian::numkong::test {

using nk::bf16_t;
using nk::bf16c_t;
using nk::e2m1x2_t;
using nk::e2m3_t;
using nk::e3m2_t;
using nk::e4m3_t;
using nk::e5m2_t;
using nk::f118_t;
using nk::f118c_t;
using nk::f16_t;
using nk::f16c_t;
using nk::f32_t;
using nk::f32c_t;
using nk::f64_t;
using nk::f64c_t;
using nk::i16_t;
using nk::i32_t;
using nk::i4x2_t;
using nk::i64_t;
using nk::i8_t;
using nk::mxfp4_t;
using nk::mxfp8e4m3_t;
using nk::mxfp8e5m2_t;
using nk::nvfp4_t;
using nk::u16_t;
using nk::u1x8_t;
using nk::u32_t;
using nk::u4x2_t;
using nk::u64_t;
using nk::u8_t;
using nk::ue4m3_t;
using nk::ue8m0_t;

using nk::mxfp4_t;
using nk::mxfp6e2m3_t;
using nk::mxfp6e3m2_t;
using nk::mxfp8e4m3_t;
using nk::mxfp8e5m2_t;
using nk::mxint8_t;
using nk::nvfp4_t;

#pragma region Scalar References

/** Whether @p scalar_type_ is a narrow float whose type holds storage only, so its value is read
 *  through the dispatched scalar conversion exports, like @c nk_f16_to_f32_best. */
template <typename scalar_type_>
constexpr bool is_narrow_float() noexcept {
    return std::is_same_v<scalar_type_, f16_t> || std::is_same_v<scalar_type_, bf16_t> ||
           std::is_same_v<scalar_type_, e4m3_t> || std::is_same_v<scalar_type_, e5m2_t> ||
           std::is_same_v<scalar_type_, e2m3_t> || std::is_same_v<scalar_type_, e3m2_t> ||
           std::is_same_v<scalar_type_, ue8m0_t> || std::is_same_v<scalar_type_, ue4m3_t>;
}

/** The CPU's enabled mask, the default the dispatch points pick from in every suite. */
inline nk_capability_t enabled_capabilities() noexcept {
    static nk_capability_t const capabilities = [] {
        nk_capability_t enabled = 0;
        nk_unused_(nk_capabilities_enabled_cpu(&enabled));
        return enabled;
    }();
    return capabilities;
}

/** The value of one narrow float as a @c float, through its dispatched conversion export. */
template <typename scalar_type_>
float narrow_to_f32(scalar_type_ value) noexcept {
    nk_capability_t const capabilities = enabled_capabilities();
    float result;
    if constexpr (std::is_same_v<scalar_type_, f16_t>) nk_f16_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, bf16_t>) nk_bf16_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e4m3_t>) nk_e4m3_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e5m2_t>) nk_e5m2_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e2m3_t>) nk_e2m3_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e3m2_t>) nk_e3m2_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue8m0_t>) nk_ue8m0_to_f32_best(&value.raw_, &result, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue4m3_t>) nk_ue4m3_to_f32_best(&value.raw_, &result, capabilities);
    else static_assert(false, "not a narrow float");
    return result;
}

/** One @c float rounded into a narrow float, through its dispatched conversion export. */
template <typename scalar_type_>
scalar_type_ f32_to_narrow(float value) noexcept {
    nk_capability_t const capabilities = enabled_capabilities();
    scalar_type_ result;
    if constexpr (std::is_same_v<scalar_type_, f16_t>) nk_f32_to_f16_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, bf16_t>) nk_f32_to_bf16_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e4m3_t>) nk_f32_to_e4m3_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e5m2_t>) nk_f32_to_e5m2_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e2m3_t>) nk_f32_to_e2m3_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, e3m2_t>) nk_f32_to_e3m2_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue8m0_t>) nk_f32_to_ue8m0_best(&value, &result.raw_, capabilities);
    else if constexpr (std::is_same_v<scalar_type_, ue4m3_t>) nk_f32_to_ue4m3_best(&value, &result.raw_, capabilities);
    else static_assert(false, "not a narrow float");
    return result;
}

template <typename value_type_>
struct tracked;

/** Whether @p type_ is a @c tracked reference, which widens through the value it tracks. */
template <typename type_>
constexpr bool is_tracked = false;
template <typename value_type_>
constexpr bool is_tracked<tracked<value_type_>> = true;

/** @p value in @p target_type_: a narrow float through @c float, a half-precision complex part by
 *  part, an integer wrapper through its raw value, and anything else as cast. */
template <typename target_type_, typename scalar_type_>
target_type_ widen(scalar_type_ value) noexcept {
    if constexpr (std::is_same_v<target_type_, scalar_type_>) return value;
    else if constexpr (is_tracked<target_type_>) return target_type_(widen<typename target_type_::reference_t>(value));
    else if constexpr (is_narrow_float<scalar_type_>()) return target_type_(narrow_to_f32(value));
    else if constexpr (std::is_same_v<scalar_type_, f16c_t> || std::is_same_v<scalar_type_, bf16c_t>) {
        using component_t = typename target_type_::component_t;
        return target_type_(widen<component_t>(value.real()), widen<component_t>(value.imag()));
    }
    else if constexpr (!std::is_constructible_v<target_type_, scalar_type_>) return target_type_(value.raw_);
    else return static_cast<target_type_>(value);
}

/** @p value rounded into @p scalar_type_, the way a kernel's result is: a narrow float through
 *  @c float and its conversion export, anything else as cast. */
template <typename scalar_type_, typename value_type_>
scalar_type_ narrow(value_type_ value) noexcept;

/** Whether @p a sorts before @p b by value: narrow floats as the floats they widen to, the rest by
 *  their own comparison, which keeps 64-bit integers exact. */
template <typename scalar_type_>
bool sorts_before_reference(scalar_type_ a, scalar_type_ b) noexcept {
    if constexpr (is_narrow_float<scalar_type_>()) return narrow_to_f32(a) < narrow_to_f32(b);
    else return a < b;
}

/** The value of any real scalar as a @c double, for printing and tolerances. */
template <typename scalar_type_>
double to_double(scalar_type_ scalar) noexcept {
    if constexpr (std::is_arithmetic_v<scalar_type_>) return static_cast<double>(scalar);
    else if constexpr (is_narrow_float<scalar_type_>()) return narrow_to_f32(scalar);
    else if constexpr (is_tracked<scalar_type_>) return to_double(scalar.value);
    else if constexpr (!std::is_constructible_v<double, scalar_type_>) return static_cast<double>(scalar.raw_);
    else return static_cast<double>(scalar);
}

/** @p value rounded into @p scalar_type_, the way a kernel's result is: a narrow float through
 *  @c float and its conversion export, an integer to nearest even and saturated, through @c f118_t,
 *  and anything else as cast. */
template <typename scalar_type_, typename value_type_>
scalar_type_ narrow(value_type_ value) noexcept {
    if constexpr (std::is_same_v<scalar_type_, value_type_>) return value;
    else if constexpr (is_narrow_float<scalar_type_>())
        return f32_to_narrow<scalar_type_>(static_cast<float>(to_double(value)));
    else if constexpr (std::is_same_v<scalar_type_, f16c_t> || std::is_same_v<scalar_type_, bf16c_t>) {
        using component_t = typename scalar_type_::component_t;
        return scalar_type_(narrow<component_t>(value.real()), narrow<component_t>(value.imag()));
    }
    else if constexpr (is_narrow_float<value_type_>()) return narrow<scalar_type_>(narrow_to_f32(value));
    else if constexpr (std::is_same_v<value_type_, f118_t> || std::is_same_v<value_type_, f118c_t>)
        return value.template to<scalar_type_>();
    else if constexpr (nk::is_integral_dtype<scalar_type_>() && !nk::is_integral_dtype<value_type_>())
        return f118_t(to_double(value)).template to<scalar_type_>();
    else return static_cast<scalar_type_>(value);
}

/** FMA helper template for baseline dot-product implementations. */
template <typename in_type_, typename accumulator_type_>
    requires(dimensions_per_value<in_type_>() == 1)
inline accumulator_type_ fma_reference(in_type_ a, in_type_ b, accumulator_type_ accumulator) noexcept {
    return accumulator + widen<accumulator_type_>(a) * widen<accumulator_type_>(b);
}

/** FMA helper template for baseline conjugate complex dot-product implementations. */
template <typename in_type_, typename accumulator_type_>
    requires(dimensions_per_value<in_type_>() == 1)
inline accumulator_type_ fcma_reference(in_type_ a, in_type_ b, accumulator_type_ accumulator) noexcept {
    return accumulator + widen<accumulator_type_>(a.conj()) * widen<accumulator_type_>(b);
}

/** Fused addition of squared differences for baseline L2 implementations. */
template <typename in_type_, typename accumulator_type_>
    requires(dimensions_per_value<in_type_>() == 1)
inline accumulator_type_ fdsa_reference(in_type_ a, in_type_ b, accumulator_type_ accumulator) noexcept {
    accumulator_type_ const d = widen<accumulator_type_>(a) - widen<accumulator_type_>(b);
    return accumulator + d * d;
}

/** @p a + @p b clamped to an integer wrapper's range, in its own type without a wider one. */
template <typename integer_type_>
integer_type_ saturating_add_integers(integer_type_ a, integer_type_ b) noexcept {
    using raw_t = typename integer_type_::raw_t;
    using limits_t = std::numeric_limits<raw_t>;
    raw_t const x = a.raw_, y = b.raw_;
    if (y > 0 && x > (limits_t::max)() - y) return integer_type_::finite_max();
    if constexpr (limits_t::is_signed)
        if (y < 0 && x < (limits_t::min)() - y) return integer_type_::finite_min();
    return integer_type_::from_raw(static_cast<raw_t>(x + y));
}

/** @p a × @p b clamped to an integer wrapper's range, through 64-bit magnitudes. */
template <typename integer_type_>
integer_type_ saturating_mul_integers(integer_type_ a, integer_type_ b) noexcept {
    using raw_t = typename integer_type_::raw_t;
    using limits_t = std::numeric_limits<raw_t>;
    raw_t const x = a.raw_, y = b.raw_;
    auto const magnitude = [](raw_t value) noexcept {
        return value < 0 ? 0 - static_cast<std::uint64_t>(value) : static_cast<std::uint64_t>(value);
    };
    bool const negative = limits_t::is_signed && ((x < 0) != (y < 0));
    std::uint64_t const x_magnitude = magnitude(x), y_magnitude = magnitude(y);
    std::uint64_t const bound = static_cast<std::uint64_t>((limits_t::max)()) + (negative ? 1 : 0);
    if (x_magnitude != 0 && y_magnitude > bound / x_magnitude)
        return negative ? integer_type_::finite_min() : integer_type_::finite_max();
    std::uint64_t const product = x_magnitude * y_magnitude;
    return integer_type_::from_raw(static_cast<raw_t>(negative ? 0 - product : product));
}

/** Free-standing saturating addition for baseline implementations. */
template <typename accumulator_type_, typename in_type_>
    requires(std::is_same<accumulator_type_, in_type_>::value || dimensions_per_value<in_type_>() == 1)
accumulator_type_ saturating_add_reference(accumulator_type_ a, in_type_ b) noexcept {
    if constexpr (nk::is_integral_dtype<accumulator_type_>())
        return saturating_add_integers(a, widen<accumulator_type_>(b));
    else if constexpr (is_narrow_float<accumulator_type_>()) {
        double const sum = to_double(a) + to_double(b);
        double const limit = to_double(accumulator_type_::finite_max());
        return narrow<accumulator_type_>(sum > limit ? limit : sum < -limit ? -limit : sum);
    }
    else return a.saturating_add(widen<accumulator_type_>(b));
}

/** Free-standing saturating multiplication for baseline implementations. */
template <typename accumulator_type_, typename in_type_>
    requires(std::is_same<accumulator_type_, in_type_>::value || dimensions_per_value<in_type_>() == 1)
accumulator_type_ saturating_mul_reference(accumulator_type_ a, in_type_ b) noexcept {
    if constexpr (nk::is_integral_dtype<accumulator_type_>())
        return saturating_mul_integers(a, widen<accumulator_type_>(b));
    else return a.saturating_mul(widen<accumulator_type_>(b));
}

/** Operands of the free-standing FMA: scalars into any accumulator, packed values into their own
 *  type. */
template <typename in_type_, typename accumulator_type_>
concept an_fma_operand_pair = dimensions_per_value<in_type_>() == 1 || std::is_same_v<accumulator_type_, in_type_>;

/** Signed scalars into an unsigned integer accumulator, which a negative operand cannot be cast
 *  into. */
template <typename in_type_, typename accumulator_type_>
concept a_signed_into_unsigned_fma_operand_pair =
    an_fma_operand_pair<in_type_, accumulator_type_> && dimensions_per_value<in_type_>() == 1 &&
    is_signed_dtype<in_type_>() && is_integral_dtype<accumulator_type_>() && !is_signed_dtype<accumulator_type_>();

/** Free-standing saturating FMA, a*b + c, for baseline implementations. */
template <typename in_type_, typename accumulator_type_>
    requires an_fma_operand_pair<in_type_, accumulator_type_>
accumulator_type_ saturating_fma_reference(in_type_ a, in_type_ b, accumulator_type_ accumulator) noexcept {
    return saturating_add_reference(accumulator,
                                    saturating_mul_reference(widen<accumulator_type_>(a), widen<accumulator_type_>(b)));
}

/** Saturating FMA of signed operands into an unsigned integer accumulator, multiplied in @c i64_t
 *  first. */
template <typename in_type_, typename accumulator_type_>
    requires a_signed_into_unsigned_fma_operand_pair<in_type_, accumulator_type_>
accumulator_type_ saturating_fma_reference(in_type_ a, in_type_ b, accumulator_type_ accumulator) noexcept {
    std::int64_t const product = saturating_mul_integers(widen<i64_t>(a), widen<i64_t>(b));
    if (product >= 0)
        return saturating_add_integers(accumulator, accumulator_type_(static_cast<std::uint64_t>(product)));
    return accumulator.saturating_sub(accumulator_type_(0 - static_cast<std::uint64_t>(product)));
}

/** Add the products of corresponding logical dimensions in two packed storage values.
 *  Each dtype's subscript unpacks its own lanes, including signed nibbles and the two FP4
 *  values of @c e2m1x2_t. For @c u1x8_t the sum counts the set bits of the bitwise AND.
 *  Block-scaled operands need their scale planes and are decoded by their matrix views. */
template <nk::a_packed_dtype input_type_, typename accumulator_type_>
    requires(!nk::a_block_scaled_dtype<input_type_>)
inline accumulator_type_ fma_reference(input_type_ const a, input_type_ const b, accumulator_type_ sum) noexcept {
    for (unsigned i = 0; i < nk::dimensions_per_value<input_type_>(); ++i) sum = fma_reference(a[i], b[i], sum);
    return sum;
}

/** Count element-level differences. For scalar types, returns 1 if different, 0 if equal. */
template <typename scalar_type_>
constexpr unsigned count_differences(scalar_type_ a, scalar_type_ b) noexcept {
    return (a != b) ? 1 : 0;
}

/** Count bit-level differences for u1x8_t, 8 packed bits. Returns popcount of XOR. */
constexpr unsigned count_differences(u1x8_t a, u1x8_t b) noexcept { return a.hamming(b); }

/** Count element-level intersection. For scalar types, returns 1 if equal, 0 if different. */
template <typename scalar_type_>
constexpr unsigned count_intersection(scalar_type_ a, scalar_type_ b) noexcept {
    return (a == b) ? 1 : 0;
}

/** Count element-level union. For scalar types, always returns 1, one element per pair. */
template <typename scalar_type_>
constexpr unsigned count_union(scalar_type_ a, scalar_type_ b) noexcept {
    nk_unused_(a), nk_unused_(b);
    return 1;
}

/** Count bit-level intersection for u1x8_t, 8 packed bits. Returns popcount of AND. */
constexpr unsigned count_intersection(u1x8_t a, u1x8_t b) noexcept { return a.intersection(b); }

/** Count bit-level union for u1x8_t, 8 packed bits. Returns popcount of OR. */
constexpr unsigned count_union(u1x8_t a, u1x8_t b) noexcept { return a.union_size(b); }

/** Decodes @p count dimensions of @p values into @p decoded, bits and nibbles included. */
template <typename scalar_type_>
void decode_values(scalar_type_ const *values, std::size_t count, double *decoded) noexcept {
    constexpr std::size_t per_value = nk::dimensions_per_value<scalar_type_>();
    for (std::size_t i = 0; i != count; ++i) {
        if constexpr (per_value == 1) decoded[i] = to_double(values[i]);
        else decoded[i] = to_double(values[i / per_value][static_cast<unsigned>(i % per_value)]);
    }
}

/** The E2M1 code of @p value through its scalar conversion export, as the other narrow floats take
 *  theirs. */
inline std::uint8_t e2m1_code_reference(double value) noexcept {
    float const pair[2] = {static_cast<float>(value), 0.0f};
    nk_e2m1x2_t packed;
    nk_f32x2_to_e2m1x2_best(pair, &packed, enabled_capabilities());
    return static_cast<std::uint8_t>(packed & 0x0F);
}

/** Encodes @p count dimensions of @p decoded into @p values, rounding as @c narrow does; a bit or
 *  an integer nibble takes its nearest integer, and an E2M1 nibble its @c e2m1_code_reference. */
template <typename scalar_type_>
void encode_values(double const *decoded, std::size_t count, scalar_type_ *values) noexcept {
    constexpr std::size_t per_value = nk::dimensions_per_value<scalar_type_>();
    for (std::size_t i = 0; i != count; ++i) {
        if constexpr (per_value == 1) values[i] = narrow<scalar_type_>(decoded[i]);
        else if constexpr (std::is_same_v<scalar_type_, e2m1x2_t>)
            values[i / per_value][static_cast<unsigned>(i % per_value)] = e2m1_code_reference(decoded[i]);
        else if constexpr (std::is_same_v<scalar_type_, u1x8_t>)
            values[i / per_value][static_cast<unsigned>(i % per_value)] = decoded[i] != 0;
        else
            // Clamped first, as a value past int's range makes the conversion undefined
            values[i / per_value][static_cast<unsigned>(i % per_value)] =
                std::isnan(decoded[i]) ? 0 : static_cast<int>(std::nearbyint(std::clamp(decoded[i], -16.0, 16.0)));
    }
}

#pragma endregion Scalar References

using steady_clock_t = std::chrono::steady_clock;

/** The moment a kernel's randomized trials stop. */
struct deadline_t {
    steady_clock_t::time_point moment;

    /** Whether the clock, read on every call, has not reached @c moment yet. */
    bool ahead() const noexcept { return steady_clock_t::now() < moment; }
};

/** A positive whole number, like "64". */
inline std::optional<std::size_t> parse_count(std::string_view text) noexcept {
    std::size_t count = 0;
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
    if (error != std::errc {} || end != text.data() + text.size() || !count) return std::nullopt;
    return count;
}

/** Positive counts separated by commas, like "64,128". */
inline std::optional<std::vector<std::size_t>> parse_dims(std::string_view text) {
    std::vector<std::size_t> dims;
    for (std::size_t start = 0;;) {
        std::size_t const comma = text.find(',', start);
        std::optional<std::size_t> const dim = parse_count(text.substr(start, comma - start));
        if (!dim) return std::nullopt;
        dims.push_back(*dim);
        if (comma == std::string_view::npos) return dims;
        start = comma + 1;
    }
}

/**
 *  @brief Maps an input type to the type its reference results are computed in.
 *
 *  - f32/f64 input → f118_t (need full double-double precision)
 *  - Complex f32c/f64c input → f118c_t
 *  - Smaller complex (f16c, bf16c) → f64c_t (52-bit mantissa >> 7-10 bit mantissa)
 *  - Everything else (integers, bf16, f16, etc.) → f64_t
 */
template <typename input_type_>
using reference_for = std::conditional_t<
    std::is_same_v<input_type_, f32_t> || std::is_same_v<input_type_, f64_t>, f118_t,
    std::conditional_t<
        nk::is_complex_dtype<input_type_>(),
        std::conditional_t<std::is_same_v<input_type_, f32c_t> || std::is_same_v<input_type_, f64c_t>, f118c_t, f64c_t>,
        f64_t>>;

/** The distribution @c fill_random draws test inputs from. */
enum class distribution_t { uniform_k, lognormal_k, cauchy_k };

/** The name @c NUMKONG_RANDOM_DISTRIBUTION spells @p distribution with. */
inline std::string_view format_as(distribution_t distribution) noexcept {
    switch (distribution) {
    case distribution_t::uniform_k: return "uniform";
    case distribution_t::lognormal_k: return "lognormal";
    case distribution_t::cauchy_k: return "cauchy";
    }
    return "unknown";
}

/** The distribution named @p text, like "lognormal". */
inline std::optional<distribution_t> parse_distribution(std::string_view text) noexcept {
    for (distribution_t distribution :
         {distribution_t::uniform_k, distribution_t::lognormal_k, distribution_t::cauchy_k})
        if (format_as(distribution) == text) return distribution;
    return std::nullopt;
}

/** What a kernel failing its accuracy check does to the exit status. */
enum class on_failure_t : unsigned char { report_k, exit_k };

/** How a case's statistics are judged: @c exact_k fails any distance from the reference, and
 *  @c bounded_k fails any result past its bound. */
enum class comparison_family_t { exact_k, bounded_k };

/** The facts this binary and this machine report: the library version, and the capabilities
 *  compiled in and detected. */
struct machine_t {
    std::array<unsigned, 3> version {NUMKONG_VERSION_MAJOR, NUMKONG_VERSION_MINOR, NUMKONG_VERSION_PATCH};
    nk_capability_t compiled = 0;
    nk_capability_t detected = 0;
};

/** The capabilities this CPU runs, whether or not this binary holds them. */
inline nk_capability_t capabilities_detected_cpu() noexcept {
    nk_capability_t capabilities = 0;
    return nk_capabilities_detected_cpu(&capabilities) == nk_success_k ? capabilities : nk_cap_serial_k;
}

/** The CPU capabilities this binary holds, whether or not this CPU runs them. */
inline nk_capability_t capabilities_compiled_cpu() noexcept {
    nk_capability_t capabilities = 0;
    return nk_capabilities_compiled_cpu(&capabilities) == nk_success_k ? capabilities : nk_cap_serial_k;
}

/** Probes the capabilities @c machine_t reports. */
inline machine_t probe_machine() noexcept {
    machine_t machine;
    machine.compiled = capabilities_compiled_cpu();
    machine.detected = capabilities_detected_cpu();
    return machine;
}

/** A capability mask, formatted as the comma-separated names @c nk_capabilities_name spells. */
struct capability_names_t {
    nk_capability_t capabilities = 0;
};

} // namespace ashvardanian::numkong::test

/** Writes a @ref capability_names_t through @c nk_capabilities_name , its one staging buffer. */
template <>
struct fmt::formatter<ashvardanian::numkong::test::capability_names_t> {
    constexpr auto parse(fmt::format_parse_context &context) { return context.begin(); }
    template <typename context_type_>
    auto format(ashvardanian::numkong::test::capability_names_t const &names, context_type_ &context) const {
        char spelled[NUMKONG_CAPABILITIES_NAME_CAPACITY];
        std::size_t const length = nk_capabilities_name(names.capabilities, spelled, sizeof(spelled));
        return std::copy_n(spelled, length, context.out());
    }
};

namespace ashvardanian::numkong::test {

/** Prints the version line, then the capabilities as "- Compiled for:" and "- This machine:". */
inline void print(machine_t const &machine, std::FILE *stream = stdout) {
    fmt::println(stream, "NumKong {}.{}.{}", machine.version[0], machine.version[1], machine.version[2]);
    fmt::println(stream, "- Compiled for: {}", capability_names_t {machine.compiled});
    fmt::println(stream, "- This machine: {}", capability_names_t {machine.detected});
}

/** Stops in an attached debugger, or dumps core without one; SIGTRAP skips the crash handlers. */
inline void trap_into_debugger() noexcept {
#if NUMKONG_OS_WINDOWS_
    __debugbreak();
#elif NUMKONG_ARCH_WASM_
    __builtin_trap();
#else
    std::raise(SIGTRAP);
#endif
}

/** Arms the crash handlers, defined below the run whose case they name. */
inline void install_test_signal_handlers() noexcept;

/** Every test setting, with its default as the initializer, read once by @c read_test_settings . */
struct test_settings_t : common_settings_t {
    double scale = 1.0;
    bool trap_on_failure = false;
    bool refuse_skips = false;

    /** How long each case's randomized trials run, before @c NUMKONG_SCALE multiplies it. */
    std::chrono::milliseconds time_limit = std::chrono::seconds(1);

    /** Random distribution for test inputs. */
    distribution_t random_distribution = distribution_t::lognormal_k;

    /** What a failed accuracy check does to its case. */
    on_failure_t on_failure = on_failure_t::exit_k;

    /** Whether to shrink shapes for emulated SIMD. */
    bool in_qemu = false;

    /** Max absolute error over the largest reference magnitude, for attention outputs. */
    double scale_threshold = 0.02;

    /** For dot products, spatial metrics. */
    std::size_t dense_dimensions = 1536;

    /** GEMM M dimension. */
    std::size_t matrix_height = 1024;

    /** GEMM N dimension. */
    std::size_t matrix_width = 128;

    /** GEMM K dimension. */
    std::size_t matrix_depth = 1536;

    /** For curved metrics, quadratic in dimensions. */
    std::size_t curved_dimensions = 64;

    /** For sparse set intersection and sparse dot. */
    std::size_t sparse_dimensions = 256;

    /** Points per cloud for the many-to-many shape distances. */
    std::size_t shape_points = 32;

    /** Max geospatial angular separation. */
    float max_coord_angle_degrees = 180.0f;

    /** The vendor's ordinal of the GPU the device cases run on. */
    std::size_t device_ordinal = 0;

    /** What the cases in progress may run: this CPU's capabilities, then each device's ones. */
    nk_capability_t capabilities = 0;

    /** The deadline of trials starting now. */
    deadline_t deadline() const noexcept {
        return {steady_clock_t::now() + std::chrono::duration_cast<steady_clock_t::duration>(time_limit * scale)};
    }
};

inline test_settings_t read_test_settings(int argc, char **argv) noexcept;

#pragma region Shared Run

/** What a case reports beyond its checks: that it ran, or why it skipped. */
struct case_result_t {
    char const *skip_reason = nullptr;

    [[nodiscard]] static constexpr case_result_t skipped(char const *reason) noexcept { return {reason}; }
};

/**
 *  @brief The run in progress: the harness's one sanctioned mutable global.
 *
 *  Checks fire on worker threads and inside helpers as well as in a case's own body, so the run
 *  counts failed checks in one place and @ref run_test_case diffs that count around each case,
 *  rather than threading a tally through every call. After a crash, printing @c test_run from a
 *  core dump names the case in progress and the last failed check, and the signal handlers print
 *  the case too.
 */
struct test_run_t {
    test_settings_t settings {};
    char const *current_case = nullptr;
    std::atomic<std::size_t> failed_checks {0};
    std::atomic<char const *> last_failed_file {nullptr};
    std::atomic<std::uint_least32_t> last_failed_line {0};
    std::size_t passed_cases = 0;
    std::size_t failed_cases = 0;
    std::size_t skipped_cases = 0;
};

inline test_run_t test_run;

/** How long any wait in a test may take; a passing case never waits it out, so it bounds hangs. */
inline constexpr std::chrono::seconds wait_limit_k {120};

/** Yields until @p predicate holds; false when @ref wait_limit_k passed first. */
template <typename predicate_type_>
bool spin_until(predicate_type_ &&predicate) noexcept {
    auto const deadline = std::chrono::steady_clock::now() + wait_limit_k;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

/** @p baseline iterations under the @c SCALE setting, never fewer than one. */
inline std::size_t scaled_iterations(std::size_t baseline) noexcept {
    double const scaled = to_double(baseline) * test_run.settings.scale;
    return scaled < 1 ? 1 : static_cast<std::size_t>(std::llround(scaled));
}

/** The host kernel of @p kind for @p scalar_type_ among this machine's CPU capabilities, or null; a
 *  device case narrows the capabilities under test to its own. */
template <typename kernel_type_, typename scalar_type_>
kernel_type_ host_kernel(nk_kernel_kind_t kind) noexcept {
    nk_kernel_punned_t kernel = nullptr;
    nk_capability_t capability = 0;
    nk_status_t const status = nk_find_kernel_punned(kind, scalar_type_::dtype(), capabilities_detected_cpu(), &kernel,
                                                     &capability);
    return status == nk_success_k ? reinterpret_cast<kernel_type_>(kernel) : nullptr;
}

/** The @p index -th stream of the case in progress, so a filtered run draws what a full one did. */
inline std::uint64_t case_stream_key(std::uint64_t index = 0) noexcept {
    return stream_key(test_run.settings.seed, test_run.current_case ? test_run.current_case : "", index);
}

/** Line-buffers stdout, prints the machine, reads the settings, arms the crash handlers and
 *  prints the settings line, before the first case. */
inline void start_test_run(int argc, char **argv) noexcept {
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ); // before any output, or the C library keeps its buffering
    print(probe_machine());
    test_run.settings = read_test_settings(argc, argv);
    install_test_signal_handlers();
    print_line(stdout, "- Seed: {}, scale: {}", test_run.settings.seed, test_run.settings.scale);
    print_line(
        stdout, "- Filter: {}",
        test_run.settings.regex_filter.text.empty() ? std::string_view("none") : test_run.settings.regex_filter.text);
}

/** Counts one failed check at @p where , and traps when the run asked to stop at the first. */
inline void record_failed_check(std::source_location where) noexcept {
    std::fflush(stdout); // so a log that merges both streams keeps the failure under its case
    print_line(stderr, "  check failed at {}:{}", where.file_name(), where.line());
    test_run.last_failed_file.store(where.file_name(), std::memory_order_relaxed);
    test_run.last_failed_line.store(where.line(), std::memory_order_relaxed);
    test_run.failed_checks.fetch_add(1, std::memory_order_relaxed);
    if (test_run.settings.trap_on_failure) trap_into_debugger();
}

/** Holds when @p is_satisfied does; otherwise counts a failed check at the caller's line. */
inline bool expect_true(bool is_satisfied, std::source_location where = std::source_location::current()) noexcept {
    if (!is_satisfied) record_failed_check(where);
    return is_satisfied;
}

/** A case label spelled as a regex that matches only itself, every metacharacter escaped. */
struct regex_escaped_t {
    std::string_view label;
};

} // namespace ashvardanian::numkong::test

/** Writes a @ref regex_escaped_t straight to the output, a backslash before each metacharacter. */
template <>
struct fmt::formatter<ashvardanian::numkong::test::regex_escaped_t> {
    constexpr auto parse(fmt::format_parse_context &context) { return context.begin(); }
    template <typename context_type_>
    auto format(ashvardanian::numkong::test::regex_escaped_t const &escaped, context_type_ &context) const {
        auto output = context.out();
        for (char const character : escaped.label) {
            if (std::string_view {"\\^$.|?*+()[]{}"}.find(character) != std::string_view::npos) *output++ = '\\';
            *output++ = character;
        }
        return output;
    }
};

namespace ashvardanian::numkong::test {

/** Prints one case's verdict, and the line that reruns it alone when it failed. */
inline void report_test_case(char const *label, std::size_t failed_checks, char const *skip_reason,
                             double seconds) noexcept {
    if (skip_reason) {
        print_line(stdout, "- {} ... skipped: {}", label, skip_reason);
        return;
    }
    if (failed_checks == 0) {
        print_line(stdout, "- {} ... ok ({:.2f} s)", label, seconds);
        return;
    }
    std::fflush(stdout);
    print_line(stderr, "- {} ... FAILED: {} failed check(s)", label, failed_checks);
    print_line(stderr, "  rerun: {} --seed {} --filter '^{}$'", test_run.settings.program, test_run.settings.seed,
               regex_escaped_t {label});
}

/** Runs one case unless the filter leaves it out, and records whether it passed or skipped. */
template <typename case_function_type_, typename... argument_types_>
void run_test_case(char const *label, case_function_type_ &&case_function, argument_types_ &&...arguments) noexcept {
    if (!test_run.settings.regex_filter.selects(label)) return;
    test_run.current_case = label;
    std::size_t const failed_before = test_run.failed_checks.load();
    auto const started = std::chrono::steady_clock::now();
    case_result_t result {};
    using returned_type = std::invoke_result_t<case_function_type_, argument_types_...>;
    if constexpr (std::is_void_v<returned_type>)
        std::invoke(case_function, std::forward<argument_types_>(arguments)...);
    else result = std::invoke(case_function, std::forward<argument_types_>(arguments)...);
    std::chrono::duration<double> const elapsed = std::chrono::steady_clock::now() - started;
    std::size_t const failed_checks = test_run.failed_checks.load() - failed_before;
    if (result.skip_reason) ++test_run.skipped_cases;
    else if (failed_checks != 0) ++test_run.failed_cases;
    else ++test_run.passed_cases;
    report_test_case(label, failed_checks, result.skip_reason, elapsed.count());
    test_run.current_case = nullptr;
}

/** The exit code: 1 when a case or a check outside any case failed, or nothing ran; 3 when
 *  skips are refused and one happened; else 0. */
inline int finish_test_run() noexcept {
    print_line(stdout, "{} passed, {} failed, {} skipped, seed {}", test_run.passed_cases, test_run.failed_cases,
               test_run.skipped_cases, test_run.settings.seed);
    bool const failed = test_run.failed_cases != 0 || test_run.failed_checks.load() != 0;
    if (failed || test_run.passed_cases + test_run.skipped_cases == 0) return 1;
    if (test_run.skipped_cases != 0 && test_run.settings.refuse_skips) return 3;
    return 0;
}

#pragma endregion Shared Run

/** Reads every @c test_settings_t setting, shrinking the shapes under emulation. */
inline test_settings_t read_test_settings(int argc, char **argv) noexcept {
    test_settings_t settings;
    settings.seed = read_seed_setting(argc, argv, "NUMKONG_SEED", "--seed");
    settings.regex_filter = read_regex_filter_setting(argc, argv, "NUMKONG_FILTER", "--filter");
    settings.program = argc != 0 ? argv[0] : "";
    settings.scale = read_real_setting(argc, argv, "NUMKONG_SCALE", "--scale", 1.0);
    settings.trap_on_failure = read_flag_setting(argc, argv, "NUMKONG_TRAP_ON_FAILURE", "--trap-on-failure");
    settings.refuse_skips = read_flag_setting(argc, argv, "NUMKONG_NO_SKIPS", "--no-skips");
    // Python and JS take a comma list of dimensions, of which C++ runs the first
    auto const first_dim = [&](char const *variable, std::string_view flag, std::size_t fallback) noexcept {
        char const *text = setting_text(argc, argv, variable, flag);
        if (!text) return fallback;
        std::optional<std::vector<std::size_t>> const dims = parse_dims(text);
        if (!dims) exit_unparsed(variable, text, "positive counts like 64,128");
        return dims->front();
    };
    settings.time_limit = read_duration_setting(argc, argv, "NUMKONG_TIME_LIMIT", "--time-limit", settings.time_limit);
    if (char const *text = setting_text(argc, argv, "NUMKONG_RANDOM_DISTRIBUTION", "--random-distribution")) {
        std::optional<distribution_t> const distribution = parse_distribution(text);
        if (!distribution) exit_unparsed("NUMKONG_RANDOM_DISTRIBUTION", text, "uniform, lognormal or cauchy");
        settings.random_distribution = *distribution;
    }
    if (!read_flag_setting(argc, argv, "NUMKONG_ASSERT", "--assert", true))
        settings.on_failure = on_failure_t::report_k;
    settings.in_qemu = read_flag_setting(argc, argv, "NUMKONG_IN_QEMU", "--in-qemu");
    settings.scale_threshold = read_real_setting(argc, argv, "NUMKONG_SCALE_THRESHOLD", "--scale-threshold",
                                                 settings.scale_threshold);
    if (settings.scale_threshold > 1)
        exit_unparsed("NUMKONG_SCALE_THRESHOLD",
                      setting_text(argc, argv, "NUMKONG_SCALE_THRESHOLD", "--scale-threshold"), "a number in (0, 1]");
    settings.dense_dimensions = first_dim("NUMKONG_DIMS", "--dims", settings.dense_dimensions);
    settings.matrix_height = first_dim("NUMKONG_DIMS_HEIGHT", "--dims-height", settings.matrix_height);
    settings.matrix_width = first_dim("NUMKONG_DIMS_WIDTH", "--dims-width", settings.matrix_width);
    settings.matrix_depth = first_dim("NUMKONG_DIMS_DEPTH", "--dims-depth", settings.matrix_depth);
    settings.curved_dimensions = first_dim("NUMKONG_CURVED_DIMS", "--curved-dims", settings.curved_dimensions);
    settings.sparse_dimensions = first_dim("NUMKONG_SPARSE_DIMS", "--sparse-dims", settings.sparse_dimensions);
    settings.shape_points = read_count_setting(argc, argv, "NUMKONG_SHAPE_POINTS", "--shape-points",
                                               settings.shape_points);
    settings.max_coord_angle_degrees = static_cast<float>(read_real_setting(
        argc, argv, "NUMKONG_MAX_COORD_ANGLE", "--max-coord-angle", settings.max_coord_angle_degrees));
    if (settings.max_coord_angle_degrees > 180)
        exit_unparsed("NUMKONG_MAX_COORD_ANGLE",
                      setting_text(argc, argv, "NUMKONG_MAX_COORD_ANGLE", "--max-coord-angle"), "a number in (0, 180]");

    // Shrink dimensions for QEMU — divides whatever value is currently stored,
    // so explicit env-var overrides are proportionally reduced too.
    if (settings.in_qemu) {
        settings.dense_dimensions = nk::max_of<std::size_t>(1, settings.dense_dimensions / 4);
        settings.matrix_height = nk::max_of<std::size_t>(1, settings.matrix_height / 4);
        settings.matrix_width = nk::max_of<std::size_t>(1, settings.matrix_width / 4);
        settings.matrix_depth = nk::max_of<std::size_t>(1, settings.matrix_depth / 4);
        settings.shape_points = nk::max_of<std::size_t>(1, settings.shape_points / 4);
    }
    settings.capabilities = capabilities_detected_cpu();
    return settings;
}

/** Prints NumKong's own settings as "- Name: value", in the grammar each parses from. */
inline void print(test_settings_t const &settings) {
    fmt::println("- Time limit: {}", settings.time_limit);
    fmt::println("- Random distribution: {}", settings.random_distribution);
    fmt::println("- Assert: {}", settings.on_failure == on_failure_t::exit_k);
    fmt::println("- In QEMU: {}", settings.in_qemu);
    fmt::println("- Scale threshold: {}", settings.scale_threshold);
    fmt::println("- Dims: {}", settings.dense_dimensions);
    fmt::println("- Dims height: {}", settings.matrix_height);
    fmt::println("- Dims width: {}", settings.matrix_width);
    fmt::println("- Dims depth: {}", settings.matrix_depth);
    fmt::println("- Curved dims: {}", settings.curved_dimensions);
    fmt::println("- Sparse dims: {}", settings.sparse_dimensions);
    fmt::println("- Shape points: {}", settings.shape_points);
    fmt::println("- Max coord angle: {}", settings.max_coord_angle_degrees);
}

/** Names the signal and the case in progress through raw writes, which a crashing thread holding
 *  the stdio lock still gets out, then prints a backtrace where <tt>execinfo</tt> has one, and
 *  re-raises, so a core still dumps. */
#if !NUMKONG_ARCH_WASM_
inline void test_fatal_signal_handler(int signal_number) noexcept {
    char const *name = "a fatal signal";
    switch (signal_number) {
    case SIGSEGV: name = "SIGSEGV"; break;
    case SIGABRT: name = "SIGABRT"; break;
    case SIGILL: name = "SIGILL"; break;
    case SIGFPE: name = "SIGFPE"; break;
#if defined(SIGBUS)
    case SIGBUS: name = "SIGBUS"; break;
#endif
    }
    auto const emit = [](char const *text) noexcept {
#if NUMKONG_OS_WINDOWS_
        _write(2, text, static_cast<unsigned>(std::strlen(text)));
#else
        [[maybe_unused]] auto const written = write(STDERR_FILENO, text, std::strlen(text));
#endif
    };
    emit("\n*** "), emit(name), emit(" in case '"), emit(test_run.current_case ? test_run.current_case : "none");
    emit("' - backtrace follows ***\n");
#if (defined(__GLIBC__) || NUMKONG_OS_APPLE_) && __has_include(<execinfo.h>)
    void *frames[64];
    int const frames_count = backtrace(frames, static_cast<int>(sizeof(frames) / sizeof(frames[0])));
    // The `_fd` form writes without allocating, which is what makes it usable from a handler
    backtrace_symbols_fd(frames, frames_count, STDERR_FILENO);
#endif
    std::signal(signal_number, SIG_DFL);
    std::raise(signal_number);
}
#endif

/** Routes every fatal signal but SIGTRAP through @c test_fatal_signal_handler ; WebAssembly has
 *  none. */
inline void install_test_signal_handlers() noexcept {
#if !NUMKONG_ARCH_WASM_
    std::signal(SIGSEGV, test_fatal_signal_handler);
    std::signal(SIGABRT, test_fatal_signal_handler);
    std::signal(SIGILL, test_fatal_signal_handler);
    std::signal(SIGFPE, test_fatal_signal_handler);
#if defined(SIGBUS) // Windows has no bus error to catch
    std::signal(SIGBUS, test_fatal_signal_handler);
#endif
#endif
}

/** Whether the CPU, or the device the cases run on, has @p capability : <tt>#if NUMKONG_TARGET_X</tt>
 *  says built, this says runnable. */
inline bool capable(nk_capability_t capability) noexcept { return (test_run.settings.capabilities & capability) != 0; }

/** Why a case skips without @p capability : <tt>needs</tt> and the constant of its lowest one, as
 *  <tt>nk_cap_haswell_k</tt>. */
inline char const *needs_capability(nk_capability_t capability) noexcept {
    using reason_t = std::array<char, NUMKONG_CAPABILITIES_NAME_CAPACITY>;
    static std::array<reason_t, 64> const reasons = [] {
        std::array<reason_t, 64> spelled {};
        for (std::size_t bit = 0; bit != spelled.size(); ++bit)
            fmt::format_to_n(spelled[bit].data(), spelled[bit].size() - 1, "needs nk_cap_{}_k",
                             capability_names_t {nk_capability_t {1} << bit});
        return spelled;
    }();
    return reasons[static_cast<std::size_t>(std::countr_zero(capability))].data();
}

/**
 *  @brief A format string bundled with the @c std::source_location of the call that spelled it.
 *
 *  The implicit conversion from a string literal captures the caller's line behind the variadic
 *  arguments of a check's context, where a defaulted trailing parameter cannot go, and checks the
 *  pattern against those arguments at compile time, as @c fmt::format_string does.
 */
template <typename... args_types_>
struct located_format {
    fmt::format_string<args_types_...> format;
    std::source_location location;

    template <typename text_type_>
    consteval located_format(text_type_ const &text,
                             std::source_location location = std::source_location::current()) noexcept
        : format(text), location(location) {}
};

/** Prints @p context formatted with @p args , indented under a failed check's location line. */
template <typename... args_types_>
void print_context_(located_format<std::type_identity_t<args_types_>...> context, args_types_ const &...args) noexcept {
    fmt::print(stderr, "    ");
    fmt::vprint(stderr, context.format.get(), fmt::make_format_args(args...));
    fmt::print(stderr, "\n");
}

/** Holds when @p is_satisfied does; otherwise counts a failed check at the caller's line and prints
 *  @p context formatted with @p args beneath it. */
template <typename... args_types_>
bool expect_true(bool is_satisfied, located_format<std::type_identity_t<args_types_>...> context,
                 args_types_ const &...args) noexcept {
    if (is_satisfied) return true;
    record_failed_check(context.location);
    print_context_<args_types_...>(context, args...);
    return false;
}

/** A value as a failed check prints it: as {fmt} spells it, or else as the @c double it converts
 *  to. */
template <typename value_type_>
auto printable_(value_type_ const &value) noexcept {
    if constexpr (fmt::is_formattable<value_type_>::value) return value;
    else return to_double(value);
}

/** Holds when @p actual equals @p wanted ; otherwise counts a failed check at the caller's line and
 *  prints both. */
template <typename actual_type_, typename wanted_type_>
bool expect_equal(actual_type_ const &actual, wanted_type_ const &wanted,
                  std::source_location where = std::source_location::current()) {
    if (actual == wanted) return true;
    record_failed_check(where);
    fmt::println(stderr, "    expected {}, got {}", printable_(wanted), printable_(actual));
    return false;
}

/** The same, printing @p context formatted with @p args under both values. */
template <typename actual_type_, typename wanted_type_, typename... args_types_>
bool expect_equal(actual_type_ const &actual, wanted_type_ const &wanted,
                  located_format<std::type_identity_t<args_types_>...> context, args_types_ const &...args) {
    if (actual == wanted) return true;
    record_failed_check(context.location);
    fmt::println(stderr, "    expected {}, got {}", printable_(wanted), printable_(actual));
    print_context_<args_types_...>(context, args...);
    return false;
}

/** Whether @p actual is within @p tolerance of @p wanted , relative to the largest of 1 and both
 *  magnitudes. */
template <typename actual_type_, typename wanted_type_>
bool near_(actual_type_ const &actual, wanted_type_ const &wanted, double tolerance) noexcept {
    double const actual_value = to_double(actual), wanted_value = to_double(wanted);
    double const magnitude = std::fmax(1.0, std::fmax(std::fabs(actual_value), std::fabs(wanted_value)));
    return std::fabs(actual_value - wanted_value) <= tolerance * magnitude;
}

/** Holds when @p actual is within @p tolerance of @p wanted , relative to the largest of 1 and both
 *  magnitudes; otherwise counts a failed check at the caller's line and prints both. */
template <typename actual_type_, typename wanted_type_>
bool expect_near(actual_type_ const &actual, wanted_type_ const &wanted, double tolerance,
                 std::source_location where = std::source_location::current()) {
    if (near_(actual, wanted, tolerance)) return true;
    record_failed_check(where);
    fmt::println(stderr, "    expected {} within {}, got {}", printable_(wanted), tolerance, printable_(actual));
    return false;
}

/** The same, printing @p context formatted with @p args under both values. */
template <typename actual_type_, typename wanted_type_, typename... args_types_>
bool expect_near(actual_type_ const &actual, wanted_type_ const &wanted, double tolerance,
                 located_format<std::type_identity_t<args_types_>...> context, args_types_ const &...args) {
    if (near_(actual, wanted, tolerance)) return true;
    record_failed_check(context.location);
    fmt::println(stderr, "    expected {} within {}, got {}", printable_(wanted), tolerance, printable_(actual));
    print_context_<args_types_...>(context, args...);
    return false;
}

/** Calls the dispatch point @p best_ over @p capabilities with the arguments of its capability
 *  kernels, whose stream follows the mask, while a pack size has none. */
template <auto best_, typename... arguments_types_>
nk_status_t call_best(nk_capability_t capabilities, arguments_types_... arguments) noexcept {
    if constexpr (std::is_invocable_v<decltype(best_), arguments_types_..., nk_capability_t>)
        return best_(arguments..., capabilities);
    else {
        std::tuple<arguments_types_...> const tuple {arguments...};
        return [&]<std::size_t... indices_>(std::index_sequence<indices_...>) {
            return best_(std::get<indices_>(tuple)..., capabilities, std::get<sizeof...(indices_)>(tuple));
        }(std::make_index_sequence<sizeof...(arguments_types_) - 1> {});
    }
}

/** The dispatch point @p best_ in the shape of its capability kernels, over the CPU capabilities
 *  this process enables: callable like them, and convertible to their function pointers. */
template <auto best_>
inline constexpr auto cpu_best =
    [](auto... arguments) noexcept { return call_best<best_>(enabled_capabilities(), arguments...); };

/**
 *  @brief Compute the ULP, Units in Last Place, distance between two floating-point values.
 *
 *  ULP distance is the number of representable floating-point numbers between a and b.
 *  This is the gold standard for comparing floating-point implementations.
 *
 *  Uses the XOR transformation from Bruce Dawson's algorithm to handle all sign combinations.
 *
 *  @see https://randomascii.wordpress.com/2012/02/25/comparing-floating-point-numbers-2012-edition/
 *  @see https://en.wikipedia.org/wiki/Unit_in_the_last_place
 */
template <typename scalar_type_>
std::uint64_t ulp_distance(scalar_type_ a, scalar_type_ b) noexcept {
    // Handle special cases - skip float checks for integer types
    if constexpr (!nk::is_integral_dtype<scalar_type_>()) {
        if (std::isnan(static_cast<double>(a)) || std::isnan(static_cast<double>(b)))
            return (std::numeric_limits<std::uint64_t>::max)();
    }
    if (a == b) return 0; // Also handles +0 == -0

    // Use the XOR transformation from Bruce Dawson's "Comparing Floating Point Numbers"
    // This transforms float bit patterns to an ordered integer representation where
    // the integer difference equals the ULP distance.
    if constexpr (sizeof(scalar_type_) == 4) {
        std::int32_t ia, ib;
        std::memcpy(&ia, &a, sizeof(ia));
        std::memcpy(&ib, &b, sizeof(ib));

        // Transform negative floats: flip all bits except sign to reverse their ordering
        // This makes the integer representation monotonically ordered with float value
        if (ia < 0) ia ^= 0x7FFFFFFF;
        if (ib < 0) ib ^= 0x7FFFFFFF;

        // Compute absolute difference using 64-bit arithmetic to avoid overflow
        std::int64_t diff = static_cast<std::int64_t>(ia) - static_cast<std::int64_t>(ib);
        return static_cast<std::uint64_t>(diff < 0 ? -diff : diff);
    }
    else if constexpr (sizeof(scalar_type_) == 8) {
        std::int64_t ia, ib;
        std::memcpy(&ia, &a, sizeof(ia));
        std::memcpy(&ib, &b, sizeof(ib));

        if (ia < 0) ia ^= 0x7FFFFFFFFFFFFFFFLL;
        if (ib < 0) ib ^= 0x7FFFFFFFFFFFFFFFLL;

        // For 64-bit, handle potential overflow in subtraction when signs differ
        if ((ia >= 0) != (ib >= 0)) {
            // Different signs after transformation: distance = |ia| + |ib|
            // Safe negation that handles INT64_MIN
            auto safe_abs = [](std::int64_t x) -> std::uint64_t {
                return x < 0 ? static_cast<std::uint64_t>(~x) + 1 : static_cast<std::uint64_t>(x);
            };
            return safe_abs(ia) + safe_abs(ib);
        }
        // Same sign: simple subtraction (no overflow possible)
        return ia >= ib ? static_cast<std::uint64_t>(ia - ib) : static_cast<std::uint64_t>(ib - ia);
    }
    else {
        // For f16/bf16, convert to f32 and compute there
        return ulp_distance(static_cast<float>(a), static_cast<float>(b));
    }
}

/** @copydoc ulp_distance, for narrow floats as the floats they widen to. */
template <typename scalar_type_>
    requires(is_narrow_float<scalar_type_>())
std::uint64_t ulp_distance(scalar_type_ a, scalar_type_ b) noexcept {
    return ulp_distance(narrow_to_f32(a), narrow_to_f32(b));
}

template <typename scalar_type_>
std::uint64_t integer_distance(scalar_type_ a, scalar_type_ b) noexcept {
    auto ordered = [](scalar_type_ value) noexcept -> std::uint64_t {
        if constexpr (nk::is_signed_dtype<scalar_type_>())
            return static_cast<std::uint64_t>(static_cast<std::int64_t>(value)) ^ (1ull << 63);
        else return static_cast<std::uint64_t>(value);
    };
    std::uint64_t a_ordered = ordered(a), b_ordered = ordered(b);
    return a_ordered >= b_ordered ? a_ordered - b_ordered : b_ordered - a_ordered;
}

#pragma region Tracked References

/** The square root of @p value in a reference type: @c f118_t and complex ones by their own
 *  arithmetic, @c f64_t and @c f32_t by @c std::sqrt, as a reference never runs a kernel. */
template <typename value_type_>
value_type_ square_root_reference(value_type_ value) noexcept {
    if constexpr (std::is_same_v<value_type_, f64_t> || std::is_same_v<value_type_, f32_t>)
        return value_type_(std::sqrt(value.raw_));
    else return value.sqrt();
}

/** The reciprocal square root of @p value in a reference type, like @c square_root_reference. */
template <typename value_type_>
value_type_ reciprocal_square_root_reference(value_type_ value) noexcept {
    if constexpr (std::is_same_v<value_type_, f64_t> || std::is_same_v<value_type_, f32_t>)
        return value_type_(1 / std::sqrt(value.raw_));
    else return value.rsqrt();
}

/**
 *  @brief A reference value that also carries the scale of any correct kernel's rounding error.
 *
 *  The arithmetic computing @c value also sums the magnitudes of the terms it combines, which the
 *  @c magnitude of an @c nk_error_bound_t scales. Complex values take their modulus, which bounds
 *  both parts of their sums and products.
 */
template <typename value_type_>
struct tracked {
    using reference_t = value_type_;

    value_type_ value {};
    double magnitude = 0;

    static constexpr nk_dtype_t dtype() noexcept { return value_type_::dtype(); }
    static constexpr unsigned bits_per_word() noexcept { return value_type_::bits_per_word(); }
    static constexpr unsigned bits_per_dimension() noexcept { return value_type_::bits_per_dimension(); }
    static constexpr unsigned bits_per_value() noexcept { return value_type_::bits_per_value(); }
    static constexpr bool is_integer() noexcept { return false; }
    static tracked finite_max() noexcept { return tracked(value_type_::finite_max()); }

    tracked() = default;
    tracked(value_type_ value, double magnitude) noexcept : value(value), magnitude(magnitude) {}

    /** An input, exact in the reference type and not rounded yet. */
    template <typename input_type_>
    explicit tracked(input_type_ input) noexcept
        : value(widen<value_type_>(input)), magnitude(to_double(value.abs())) {}

    friend tracked operator+(tracked const &a, tracked const &b) noexcept {
        return {a.value + b.value, a.magnitude + b.magnitude};
    }
    friend tracked operator-(tracked const &a, tracked const &b) noexcept {
        return {a.value - b.value, a.magnitude + b.magnitude};
    }
    friend tracked operator*(tracked const &a, tracked const &b) noexcept {
        return {a.value * b.value, a.magnitude * b.magnitude};
    }

    /** Relative errors add in a quotient as in a product. */
    friend tracked operator/(tracked const &a, tracked const &b) noexcept {
        double const divisor = to_double(b.value.abs());
        return {a.value / b.value, a.magnitude * b.magnitude / (divisor * divisor)};
    }
    friend bool operator>(tracked const &a, tracked const &b) noexcept { return a.value > b.value; }
    friend bool operator<(tracked const &a, tracked const &b) noexcept { return a.value < b.value; }
    friend bool operator==(tracked const &a, tracked const &b) noexcept { return a.value == b.value; }
    tracked saturating_add(tracked const &other) const noexcept { return *this + other; }
    tracked saturating_mul(tracked const &other) const noexcept { return *this * other; }

    /** The radicand's error shrinks by the derivative 1 / (2√v). */
    tracked sqrt() const noexcept {
        value_type_ const root = square_root_reference(value);
        double const root_magnitude = to_double(root);
        return {root, nk::max_of(magnitude / (2 * root_magnitude), root_magnitude)};
    }

    /** The argument's error shrinks by the derivative 1 / v. */
    tracked log() const noexcept {
        value_type_ const logarithm = value.log();
        double const argument = to_double(value.abs());
        return {logarithm, nk::max_of(magnitude / argument, to_double(logarithm.abs()))};
    }
};

/** The reference a sum over @p input_type_ is checked against: integer results exact in their own
 *  type, floating ones tracked. */
template <typename input_type_, typename result_type_>
using bounded_reference_for =
    std::conditional_t<nk::is_integral_dtype<result_type_>(), result_type_, tracked<reference_for<input_type_>>>;

/** ⟨a,b⟩ tracked in the reference of @p scalar_type_, exact for integers, the oracle of the dot
 *  kernels. */
template <typename scalar_type_>
bounded_reference_for<scalar_type_, typename scalar_type_::dot_output_t> dot_reference(
    nk::vector_view<scalar_type_> a, nk::vector_view<scalar_type_> b) noexcept {
    bounded_reference_for<scalar_type_, typename scalar_type_::dot_output_t> sum {};
    for (std::size_t i = 0; i < a.size(); ++i) sum = fma_reference(a[i], b[i], sum);
    return sum;
}

/** Conjugated ⟨a,b⟩, Σᵢ conj(aᵢ) · bᵢ, tracked in the reference of @p scalar_type_, the oracle of
 *  the vdot kernels. */
template <typename scalar_type_>
bounded_reference_for<scalar_type_, typename scalar_type_::vdot_output_t> vdot_reference(
    nk::vector_view<scalar_type_> a, nk::vector_view<scalar_type_> b) noexcept {
    bounded_reference_for<scalar_type_, typename scalar_type_::vdot_output_t> sum {};
    for (std::size_t i = 0; i < a.size(); ++i) sum = fcma_reference(a[i], b[i], sum);
    return sum;
}

/** Half a unit in the last place of @p scalar_type_ at @p value, subnormals included: what rounding
 *  a result into that type adds. Integers step by one everywhere. */
template <typename scalar_type_>
double half_ulp(double value) noexcept {
    if constexpr (nk::is_integral_dtype<scalar_type_>()) return 0.5;
    else {
        using component_t = typename scalar_type_::component_t;
        int const smallest_normal_exponent = std::ilogb(to_double(component_t::positive_min()));
        int const exponent = nk::max_of(std::ilogb(value), smallest_normal_exponent);
        return std::ldexp(1.0, exponent - static_cast<int>(component_t::mantissa_bits()) - 1);
    }
}

/** How far @p result strays from @p expected as a share of @p bound plus the rounding into
 *  @p result_type_: 0 for the value the reference rounds to, or a finite extreme standing for a
 *  reference past the overflow midpoint while the reference less @p bound stays under it; infinity
 *  across the midpoint or for a number against a NaN. A NaN reference takes a NaN, or the cast in
 *  a type without one. A zero reference takes either zero, whose sign only
 *  @c error_stats_t::expect_signed_zero checks. */
template <typename result_type_, typename reference_type_>
nk_f64_t bound_ratio(result_type_ result, reference_type_ expected, nk_f64_t bound) noexcept {
    nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity();
    nk_f64_t const observed = to_double(result), reference = to_double(expected);
    nk_f64_t const rounded = to_double(narrow<result_type_>(expected));
    if (std::isnan(reference))
        return std::isnan(observed) || (!result_type_::has_nan() && observed == rounded) ? 0 : infinity;
    if (observed == rounded) return 0;
    nk_f64_t const limit = to_double(nk::finite_max<result_type_>());
    if (std::isinf(rounded) && std::fabs(observed) == limit && std::signbit(observed) == std::signbit(reference) &&
        std::isfinite(bound) && std::fabs(reference) - bound < limit + half_ulp<result_type_>(limit))
        return 0;
    if (std::isnan(observed) || std::isinf(observed) != std::isinf(rounded)) return infinity;
    nk_f64_t const tolerance = bound + half_ulp<result_type_>(reference);
    return std::isfinite(tolerance) ? std::fabs(observed - reference) / tolerance : infinity;
}

#pragma endregion Tracked References

/** Accumulator for error statistics across multiple test trials. */
struct error_stats_t {
    comparison_family_t family = comparison_family_t::bounded_k;
    nk_error_bound_t error_bound {};

    nk_f64_t max_absolute_error = 0;
    nk_f64_t max_relative_error = 0;
    nk_f64_t max_reference = 0;
    std::uint64_t max_ulp = 0;
    f118_t sum_ulp = f118_t();

    nk_f64_t max_bound_ratio = 0;

    std::size_t count = 0;
    std::size_t exact_matches = 0;
    std::size_t failed_expectations = 0;
    char const *first_failure = nullptr;

    /** The case row and trial a rotating loop is checking, as @c format_as spells the row. */
    std::string row;

    /** The @c row of the first property or result to fail. */
    std::string first_failing_row;

    explicit error_stats_t(comparison_family_t family = comparison_family_t::bounded_k) noexcept : family(family) {}

    /** Judges results against tracked references within @p error_bound, as the error bound helpers
     *  of each family return it; all zeros demand exact results. */
    explicit error_stats_t(nk_error_bound_t error_bound) noexcept
        : family(comparison_family_t::bounded_k), error_bound(error_bound) {}

    /** Records a boolean property, which @p property names when it does not hold. Only the first
     *  property to fail records a failed check at @p where , as a property can fail on every trial,
     *  and none does under @c NUMKONG_ASSERT=0. */
    bool expect_true(bool is_met, char const *property,
                     std::source_location where = std::source_location::current()) noexcept {
        if (!is_met && !first_failure) {
            first_failure = property;
            if (first_failing_row.empty()) first_failing_row = row;
            if (test_run.settings.on_failure == on_failure_t::exit_k) {
                record_failed_check(where);
                fmt::println(stderr, "    {}", property);
                if (!row.empty()) fmt::println(stderr, "    at {}", row);
            }
        }
        failed_expectations += !is_met;
        accumulate(static_cast<int>(is_met), 1);
        return is_met;
    }

    /** Records a kernel's @p status, failing it by the status's name when it wrote no result, and
     *  returns whether it succeeded. */
    bool expect_status(nk_status_t status, std::source_location where = std::source_location::current()) noexcept {
        return expect_true(status == nk_success_k, nk_status_name(status), where);
    }

    /** Records a C++ wrapper's @p status, like the C one. */
    bool expect_status(nk::status_t status, std::source_location where = std::source_location::current()) noexcept {
        return expect_status(static_cast<nk_status_t>(status), where);
    }

    /** Records one result against its reference within @p bound, per @c bound_ratio. */
    template <typename actual_type_, typename expected_type_>
    void accumulate_bounded(actual_type_ actual, expected_type_ expected, nk_f64_t bound,
                            std::source_location where = std::source_location::current()) noexcept {
        nk_f64_t const ratio = bound_ratio(actual, expected, bound), reference = to_double(expected);
        if (!std::isfinite(reference)) expect_true(ratio == 0, "a non-finite reference gave another result", where);
        if (!(ratio <= 1) && first_failing_row.empty()) first_failing_row = row;
        max_bound_ratio = std::isnan(ratio) ? std::numeric_limits<nk_f64_t>::infinity()
                                            : nk::max_of(max_bound_ratio, ratio);
        // An integer may round from anywhere within the bound, as the tracked overload allows
        if constexpr (nk::is_integral_dtype<actual_type_>() && !std::is_integral_v<actual_type_>) {
            actual_type_ const low = narrow<actual_type_>(reference - bound),
                               high = narrow<actual_type_>(reference + bound);
            accumulate_scalar(actual, actual_type_::from_raw(nk::max_of(low.raw_, nk::min_of(actual.raw_, high.raw_))));
        }
        else accumulate_scalar(actual, reference);
    }

    /** Records a zero whose sign a contract defines, like RMSNorm's zero row or SiLU at −∞:
     *  @p actual must be a zero of @p expected 's sign, which @p property names when it is not. */
    template <typename actual_type_>
    bool expect_signed_zero(actual_type_ actual, nk_f64_t expected, char const *property,
                            std::source_location where = std::source_location::current()) noexcept {
        nk_f64_t const result = to_double(actual);
        return expect_true(result == 0 && std::signbit(result) == std::signbit(expected), property, where);
    }

    /** Records a result against an untracked reference: integers exactly, floats under a bounded
     *  family within @c error_bound of the reference, and under the others by their ULPs. */
    template <typename actual_type_, typename expected_type_>
    void accumulate(actual_type_ actual, expected_type_ expected) noexcept {
        if constexpr (nk::is_complex_dtype<actual_type_>())
            accumulate(actual.real(), expected.real()), accumulate(actual.imag(), expected.imag());
        else if constexpr (nk::is_integral_dtype<actual_type_>() || !nk::is_numeric_dtype<actual_type_>())
            accumulate_scalar(actual, expected);
        else if (family == comparison_family_t::bounded_k) {
            // A zero coefficient bounds nothing, even an infinite reference
            nk_f64_t const relative = error_bound.relative == 0 ? 0
                                                                : error_bound.relative * std::fabs(to_double(expected));
            accumulate_bounded(actual, expected, relative + error_bound.absolute);
        }
        else accumulate_scalar(actual, expected);
    }

    /** Records a result against a tracked reference: within @c error_bound of the reference and its
     *  magnitude, integers rounded from anywhere in it, non-finite ones by IEEE. */
    template <typename actual_type_, typename value_type_>
    void accumulate(actual_type_ actual, tracked<value_type_> const &expected) noexcept {
        // A complex modulus scales its parts first, so a finite one near the range doesn't overflow
        nk_f64_t relative = 0;
        if constexpr (nk::is_complex_dtype<actual_type_>())
            relative = std::hypot(error_bound.relative * to_double(expected.value.real()),
                                  error_bound.relative * to_double(expected.value.imag()));
        else relative = error_bound.relative * std::fabs(to_double(expected.value));
        // A zero coefficient bounds nothing, even an infinite reference or magnitude
        if (error_bound.relative == 0) relative = 0;
        nk_f64_t const magnitude = error_bound.magnitude == 0 ? 0 : error_bound.magnitude * expected.magnitude;
        nk_f64_t const bound = relative + magnitude + error_bound.absolute;
        if constexpr (nk::is_integral_dtype<actual_type_>()) {
            // An integer may round from anywhere within the bound
            actual_type_ const low = narrow<actual_type_>(expected.value - value_type_(bound)),
                               high = narrow<actual_type_>(expected.value + value_type_(bound));
            accumulate_scalar(actual, actual_type_::from_raw(nk::max_of(low.raw_, nk::min_of(actual.raw_, high.raw_))));
        }
        else if constexpr (nk::is_complex_dtype<actual_type_>())
            accumulate_bounded(actual.real(), expected.value.real(), bound),
                accumulate_bounded(actual.imag(), expected.value.imag(), bound);
        else accumulate_bounded(actual, expected.value, bound);
    }

    template <typename actual_type_, typename expected_type_>
    void accumulate_scalar(actual_type_ actual, expected_type_ expected) noexcept {
        actual_type_ expected_as_actual;
        if constexpr (std::is_same_v<expected_type_, f118_t> || std::is_same_v<expected_type_, f118c_t>)
            expected_as_actual = narrow<actual_type_>(expected);
        else if constexpr (nk::is_integral_dtype<expected_type_>() && nk::is_integral_dtype<actual_type_>())
            expected_as_actual = actual_type_(expected);
        else expected_as_actual = narrow<actual_type_>(to_double(expected));

        std::uint64_t ulps;
        if constexpr (nk::is_integral_dtype<actual_type_>()) {
            ulps = integer_distance(actual, expected_as_actual);
            // Integers are exact under every family, so any distance breaks a bound
            if (ulps) max_bound_ratio = std::numeric_limits<nk_f64_t>::infinity();
        }
        else ulps = ulp_distance(actual, expected_as_actual);
        if (ulps && (family == comparison_family_t::exact_k || nk::is_integral_dtype<actual_type_>()) &&
            first_failing_row.empty())
            first_failing_row = row;

        // A NaN reference makes the distance meaningless; a NaN result against a number fails
        if constexpr (!nk::is_integral_dtype<actual_type_>())
            if (ulps == (std::numeric_limits<std::uint64_t>::max)()) {
                if (!std::isnan(to_double(expected_as_actual))) expect_true(false, "NaN result for a number");
                return;
            }

        if constexpr (!nk::is_integral_dtype<actual_type_>() || std::is_integral_v<actual_type_>) {
            nk_f64_t exp_f64 = to_double(expected_as_actual);
            nk_f64_t act_f64 = to_double(actual);

            nk_f64_t absolute_error = std::fabs(exp_f64 - act_f64);
            nk_f64_t relative_error = exp_f64 != 0 ? absolute_error / std::fabs(exp_f64) : absolute_error;

            max_absolute_error = nk::max_of(max_absolute_error, absolute_error);
            max_relative_error = nk::max_of(max_relative_error, relative_error);
            max_reference = nk::max_of(max_reference, std::fabs(exp_f64));
        }

        // Always update ULP metrics (works for both integer and float)
        max_ulp = nk::max_of(max_ulp, ulps);
        sum_ulp += f118_t(ulps);

        count++;
        if (ulps == 0) exact_matches++;
    }

    nk_f64_t mean_ulp() const noexcept {
        // On 32-bit WASM we need this ugly casting sequence to avoid adding more `f118_t` constructors
        return count > 0 ? to_double(sum_ulp / f118_t(to_double(count))) : 0;
    }
    std::size_t mismatches() const noexcept { return count - exact_matches; }

    void reset() noexcept {
        error_stats_t fresh {family};
        fresh.error_bound = error_bound;
        *this = fresh;
    }

    void merge(error_stats_t const &other) noexcept {
        if (other.count == 0) return;
        if (count == 0) family = other.family, error_bound = other.error_bound;
        else expect_true(family == other.family, "merged stats of another comparison family");
        max_absolute_error = nk::max_of(max_absolute_error, other.max_absolute_error);
        max_relative_error = nk::max_of(max_relative_error, other.max_relative_error);
        max_reference = nk::max_of(max_reference, other.max_reference);
        max_ulp = nk::max_of(max_ulp, other.max_ulp);
        sum_ulp += other.sum_ulp;
        max_bound_ratio = nk::max_of(max_bound_ratio, other.max_bound_ratio);
        count += other.count;
        exact_matches += other.exact_matches;
        failed_expectations += other.failed_expectations;
        if (first_failing_row.empty()) first_failing_row = other.first_failing_row;
    }
};

/** Whether @p stats break their family's bound, or a property they recorded failed. */
inline bool should_fail(error_stats_t const &stats) noexcept {
    if (stats.failed_expectations) return true;
    if (stats.family == comparison_family_t::exact_k) return stats.max_ulp > 0;
    return !(stats.max_bound_ratio <= 1);
}

/** Prints @p stats under their case's verdict, each figure after the name of its column. */
inline void print_stats_row(error_stats_t const &stats) noexcept {
    if (stats.family == comparison_family_t::exact_k)
        fmt::println("    max_dist {}, mean_dist {:.1f}, max_abs {:.2e}, mismatch {}, exact {}", stats.max_ulp,
                     stats.mean_ulp(), stats.max_absolute_error, stats.mismatches(), stats.exact_matches);
    else
        fmt::println("    max_abs {:.2e}, max_rel {:.2e}, max_bound {:.2e}, max_ulp {}, exact {}",
                     stats.max_absolute_error, stats.max_relative_error, stats.max_bound_ratio, stats.max_ulp,
                     stats.exact_matches);
    // The counters say how many properties failed; this says which one.
    if (stats.first_failure && (stats.mismatches() || stats.failed_expectations))
        fmt::println("    first failure: {}", stats.first_failure);
    if (should_fail(stats) && !stats.first_failing_row.empty())
        fmt::println("    first failing row: {}", stats.first_failing_row);
    if (test_run.settings.on_failure == on_failure_t::report_k && should_fail(stats))
        fmt::println("    fails its accuracy check, which NUMKONG_ASSERT=0 only reports");
    std::fflush(stdout);
}

/**
 *  @brief Runs @p test_fn over @p arguments as the case @p label , skipped without @p capability ,
 *      and prints the statistics it returns beneath the case's verdict.
 *
 *  Statistics past their family's bound fail the case unless @c NUMKONG_ASSERT=0.
 */
template <typename test_function_type_, typename... arguments_types_>
void run_kernel_case(char const *label, test_function_type_ test_fn, nk_capability_t capability,
                     arguments_types_ &&...arguments) {
    std::optional<error_stats_t> stats;
    run_test_case(label, [&]() -> case_result_t {
        if (!capable(capability)) return case_result_t::skipped(needs_capability(capability));
        std::size_t const failed_before = test_run.failed_checks.load();
        stats = test_fn(std::forward<arguments_types_>(arguments)...);
        // A kernel failing only its statistics still records a check, so a trap stops after it too
        if (test_run.failed_checks.load() == failed_before && test_run.settings.on_failure == on_failure_t::exit_k)
            expect_true(!should_fail(*stats), "the statistics below break their family's bound");
        return {};
    });
    if (stats) print_stats_row(*stats);
}

/** The same for a test templated or overloaded on its kernels' types, which @p kernels pick. */
template <typename stats_type_ = error_stats_t,
          typename... kernels_types_> // ! `stats_type_` makes this the more specialized
void run_kernel_case(char const *label, std::type_identity_t<stats_type_ (*)(kernels_types_...)> test_fn,
                     nk_capability_t capability, kernels_types_... kernels) {
    run_kernel_case(label, [&] { return test_fn(kernels...); }, capability);
}

/** Factory function to allocate vectors, potentially raising bad-allocs. */
template <typename type_>
[[nodiscard]] nk::vector<type_> make_vector(std::size_t n) {
    auto result = nk::vector<type_>::zeros(n);
#if defined(__cpp_exceptions) && __cpp_exceptions
    if (!result) throw std::bad_alloc();
#else
    if (!result) std::abort();
#endif
    return std::move(result.value);
}

/** One cloud of a pack, as the shape readers and unpackers take it. */
struct shapes_cloud_t {
    void const *host;
    void const *device;
    std::size_t index;
};

/** Clouds packed by the exact kernel under test into its two blocks, including device packers,
 *  which write the poses into a host block of the same allocator. */
template <typename scalar_type_, typename allocator_type_ = nk::heap_allocator<nk::byte_t>>
struct tier_clouds {
    using points_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<scalar_type_>;
    nk::vector<nk::byte_t, allocator_type_> host_block;
    nk::vector<nk::byte_t, allocator_type_> device_block;

    /** The points a device packer may still read from its stream. */
    nk::vector<scalar_type_, points_allocator_t> points_block;
    std::size_t clouds = 0;
    std::size_t largest = 0;

    template <typename pack_size_type_, typename pack_type_>
    static nk::expected<tier_clouds> make(std::span<std::span<scalar_type_ const> const> clouds, allocator_type_ alloc,
                                          pack_size_type_ pack_size, pack_type_ pack, nk_stream_t stream = nullptr) {
        std::vector<std::uint32_t> offsets(clouds.size() + 1, 0);
        tier_clouds result;
        result.clouds = clouds.size();
        for (std::size_t cloud = 0; cloud != clouds.size(); ++cloud) {
            offsets[cloud + 1] = offsets[cloud] + static_cast<std::uint32_t>(clouds[cloud].size() / 3);
            result.largest = nk::max_of<std::size_t>(result.largest, clouds[cloud].size() / 3);
        }
        auto [points, points_status] = nk::vector<scalar_type_, points_allocator_t>::uninitialized(
            std::size_t(offsets.back()) * 3, points_allocator_t(alloc));
        if (nk::failed(points_status)) return {{}, points_status};
        for (std::size_t cloud = 0; cloud != clouds.size(); ++cloud)
            std::copy(clouds[cloud].begin(), clouds[cloud].end(),
                      points.values_data() + std::size_t(offsets[cloud]) * 3);
        nk_workspace_t workspace {};
        if (nk_status_t status = pack_size(offsets.data(), clouds.size(), &workspace); status != nk_success_k)
            return {{}, static_cast<nk::status_t>(status)};
        auto [host, host_status] = nk::vector<nk::byte_t, allocator_type_>::uninitialized(workspace.host.fastest_bytes,
                                                                                          alloc);
        if (nk::failed(host_status)) return {{}, host_status};
        auto [device, device_status] = nk::vector<nk::byte_t, allocator_type_>::uninitialized(
            workspace.device.fastest_bytes, alloc);
        if (nk::failed(device_status)) return {{}, device_status};
        typename scalar_type_::raw_t const *input = reinterpret_cast<typename scalar_type_::raw_t const *>(
            points.values_data());
        if (nk_status_t status = pack(input, offsets.data(), clouds.size(), host.data(), device.data(), 0,
                                      clouds.size(), stream);
            status != nk_success_k)
            return {{}, static_cast<nk::status_t>(status)};
        result.host_block = std::move(host), result.device_block = std::move(device);
        result.points_block = std::move(points);
        return {std::move(result), nk::status_t::success_k};
    }

    std::size_t size() const noexcept { return clouds; }
    std::size_t largest_cloud_points() const noexcept { return largest; }
    void const *host() const noexcept { return host_block.data(); }
    void const *device() const noexcept { return device_block.data(); }
    shapes_cloud_t operator[](std::size_t index) const noexcept { return {host(), device(), index}; }
};

/** Calls a many-to-many shape @p kernel over all clouds of @p rows against all of @p columns. */
template <typename kernel_type_, typename clouds_type_, typename results_type_, typename... tail_types_>
nk_status_t shapes_verb(kernel_type_ kernel, clouds_type_ const &rows, clouds_type_ const &columns,
                        results_type_ *results, std::size_t results_stride, tail_types_... tail) {
    return kernel(rows.host(), rows.device(), columns.host(), columns.device(), results, results_stride, 0, rows.size(),
                  tail...);
}

/** Shapes @p vector to @p count values, growing its storage only when a case needs more. */
template <typename value_type_, typename allocator_type_>
void resize_vector(nk::vector<value_type_, allocator_type_> &vector, std::size_t count) {
    if (nk::failed(vector.reserve(count)) || nk::failed(vector.resize(count))) std::abort();
}

/** A matrix with @p stride storage values per row, excluding padding from its logical columns. */
template <typename value_type_>
nk::matrix_span<value_type_> strided_matrix(value_type_ *data, std::size_t rows, std::size_t columns,
                                            std::size_t stride) noexcept {
    return {
        data, std::array {rows, columns},
        std::array<std::ptrdiff_t, 2> {static_cast<std::ptrdiff_t>(stride * sizeof(value_type_)), sizeof(value_type_)}};
}

/** Shapes @p matrix to @p rows × @p columns, growing its storage only when a case needs more. */
template <typename value_type_>
nk::matrix_span<value_type_> resize_matrix(nk::matrix<value_type_> &matrix, std::size_t rows, std::size_t columns) {
    if (nk::failed(matrix.reserve(rows * columns)) || nk::failed(matrix.resize({rows, columns}))) std::abort();
    return matrix.span();
}

/** The value of element @p code of a block-scaled format, only its low nibble for 4-bit codes. */
template <typename scalar_type_>
double block_scaled_code_value(nk_u8_t code) noexcept {
    using element_t = typename scalar_type_::element_t;
    element_t const element = element_t::from_raw(code);
    double value;
    decode_values(&element, 1, &value);
    return value;
}

/** Dimension @p index of a planar block-scaled row in @p codes_bytes and @p scales_bytes: its code
 *  times its block scale and @p tensor_scale, whose product rounds to F32 as the formats do. */
template <typename scalar_type_>
double block_scaled_value_at(void const *codes_bytes, void const *scales_bytes, float tensor_scale,
                             std::size_t index) noexcept {
    nk_u8_t const *const codes = static_cast<nk_u8_t const *>(codes_bytes);
    nk_u8_t const code = scalar_type_::bits_per_dimension() == 4
                             ? static_cast<nk_u8_t>((codes[index / 2] >> (index & 1 ? 4 : 0)) & 0x0F)
                             : codes[index];
    nk_u8_t const *const scales = static_cast<nk_u8_t const *>(scales_bytes);
    std::size_t const block = index / scalar_type_::dimensions_per_value();
    double const block_scale = to_double(scalar_type_::scale_t::from_raw(scales[block]));
    return block_scaled_code_value<scalar_type_>(code) * static_cast<float>(block_scale * tensor_scale);
}

/** Dimension @p index of a planar block-scaled @p row, under its tensor scale where it has one. */
template <typename scalar_type_>
double block_scaled_value_at(typename scalar_type_::cref_t row, std::size_t index) noexcept {
    float tensor_scale = 1;
    if constexpr (scalar_type_::has_tensor_scale())
        if (row.tensor_scale) tensor_scale = *row.tensor_scale;
    return block_scaled_value_at<scalar_type_>(row.elements, row.scales, tensor_scale, index);
}

/** Sets element @p index of a planar block-scaled row's @p codes to @p code. */
template <typename scalar_type_>
void set_block_scaled_code(nk_u8_t *codes, std::size_t index, nk_u8_t code) noexcept {
    if constexpr (scalar_type_::bits_per_dimension() == 4) {
        unsigned const shift = index & 1 ? 4 : 0;
        codes[index / 2] = static_cast<nk_u8_t>((codes[index / 2] & ~(0x0F << shift)) | code << shift);
    }
    else codes[index] = code;
}

/** The OCP MX shared scale of a block of largest magnitude @p largest, whose elements reach
 *  @p element_max: 2 to the difference of their binary exponents, 0xFF for a NaN block, 0xFE for
 *  an infinite one, and 0 for a block of zeros and subnormals. */
inline nk_u8_t mx_scale_reference(float largest, float element_max) noexcept {
    if (std::isnan(largest)) return 0xFF;
    if (std::isinf(largest)) return 0xFE;
    if (largest < (std::numeric_limits<float>::min)()) return 0;
    return static_cast<nk_u8_t>(std::clamp(std::ilogb(largest) - std::ilogb(element_max) + 127, 0, 0xFE));
}

/** The code an element of @p element_type_ takes for @p value, which its block scale already
 *  divided and clamped: E2M1 through @c e2m1_code_reference, the rest by their scalar casts. */
template <typename element_type_>
nk_u8_t element_code_reference(float value) noexcept {
    if constexpr (std::is_same_v<element_type_, e2m1x2_t>) return e2m1_code_reference(value);
    else if constexpr (std::is_same_v<element_type_, i8_t>)
        return static_cast<nk_u8_t>(std::isnan(value) ? 0 : narrow<i8_t>(value).raw_);
    else return static_cast<nk_u8_t>(narrow<element_type_>(value).raw_);
}

/** Encodes @p count F32 @p values into a planar block-scaled row as its format specifies, element
 *  by element through the scalar conversions: each block's scale from its largest magnitude, then
 *  each element over that scale, clamped to the element's largest finite magnitude. A zero tensor
 *  scale is first derived as the largest finite magnitude over the largest element times the
 *  largest block scale, 6 × 448 for NVFP4, and a null one as 1. */
template <typename scalar_type_>
void block_scaled_encode_reference(float const *values, std::size_t count, void *codes_bytes, void *scales_bytes,
                                   float *tensor_scale) noexcept {
    using element_t = typename scalar_type_::element_t;
    using scale_t = typename scalar_type_::scale_t;
    constexpr std::size_t block = scalar_type_::dimensions_per_value();
    float const element_max = static_cast<float>(to_double(scalar_type_::component_max()));
    auto *const codes = static_cast<nk_u8_t *>(codes_bytes);
    auto *const scales = static_cast<nk_u8_t *>(scales_bytes);
    float multiplier_scale = 1.0f;
    if constexpr (scalar_type_::has_tensor_scale()) {
        if (tensor_scale && *tensor_scale == 0.0f) {
            float largest = 0.0f;
            for (std::size_t index = 0; index != count; ++index) largest = std::fmax(largest, std::fabs(values[index]));
            *tensor_scale = largest > 0.0f
                                ? largest / (element_max * static_cast<float>(to_double(scale_t::finite_max())))
                                : 1.0f;
        }
        multiplier_scale = tensor_scale ? *tensor_scale : 1.0f;
    }
    for (std::size_t first = 0; first < count; first += block) {
        float largest = 0.0f;
        for (std::size_t index = first; index != first + block; ++index) {
            float const magnitude = std::fabs(values[index]);
            if (std::isnan(magnitude)) {
                largest = magnitude;
                break;
            }
            largest = std::fmax(largest, magnitude);
        }
        float effective = 0.0f;
        if constexpr (scalar_type_::has_tensor_scale()) {
            scale_t const scale = narrow<scale_t>(largest / element_max / multiplier_scale);
            scales[first / block] = scale.raw_;
            effective = static_cast<float>(to_double(scale)) * multiplier_scale;
        }
        else {
            scales[first / block] = mx_scale_reference(largest, element_max);
            effective = static_cast<float>(to_double(scale_t::from_raw(scales[first / block])));
        }
        float const multiplier = effective > 0.0f ? 1.0f / effective : 0.0f;
        for (std::size_t index = first; index != first + block; ++index) {
            float scaled = values[index] * multiplier;
            if (!std::isinf(scaled)) scaled = std::clamp(scaled, -element_max, element_max);
            set_block_scaled_code<scalar_type_>(codes, index, element_code_reference<element_t>(scaled));
        }
    }
}

/** Codes for a narrow float's largest finite value, smallest positive value, and one. */
struct narrow_codes_t {
    nk_u8_t largest = 0, smallest = 0, one = 0;
};

/** The @c narrow_codes_t of a narrow float, decoding its @p bits wide codes through @p decode. */
template <typename decode_type_>
narrow_codes_t find_narrow_codes(unsigned bits, decode_type_ decode) noexcept {
    narrow_codes_t codes;
    double largest = 0, smallest = std::numeric_limits<double>::infinity();
    for (unsigned code = 0; code != 1u << bits; ++code) {
        double const value = decode(static_cast<nk_u8_t>(code));
        if (std::isfinite(value) && value > largest) largest = value, codes.largest = static_cast<nk_u8_t>(code);
        if (value > 0 && value < smallest) smallest = value, codes.smallest = static_cast<nk_u8_t>(code);
        if (value == 1) codes.one = static_cast<nk_u8_t>(code);
    }
    return codes;
}

/**
 *  @brief Fill buffer with random values, respecting the distribution setting.
 *
 *  Draws like the SDK's @c nk::fill_uniform, @c nk::fill_lognormal and @c nk::fill_cauchy with
 *  their default bounds, per @c NUMKONG_RANDOM_DISTRIBUTION, rounding into narrow floats through
 *  their conversion exports, so header-only suites draw the same inputs.
 */
template <typename scalar_type_, typename allocator_type_, typename generator_type_>
void fill_random(generator_type_ &generator, nk::vector<scalar_type_, allocator_type_> &vector) {
    scalar_type_ *values = vector.values_data();
    std::size_t const count = vector.size_values();
    distribution_t const distribution = test_run.settings.random_distribution;
    auto const clamp = [](auto value, auto low, auto high) noexcept {
        return value < low ? low : value > high ? high : value;
    };
    if constexpr (nk::dimensions_per_value<scalar_type_>() > 1) {
        // Packed bits and nibbles take random bytes, or the clamped draws of their nibbles
        if (distribution == distribution_t::uniform_k) {
            std::uniform_int_distribution<std::uint32_t> bytes(0, 255);
            for (std::size_t i = 0; i < count; ++i)
                values[i] = scalar_type_::from_raw(static_cast<typename scalar_type_::raw_t>(bytes(generator)));
        }
        else {
            std::lognormal_distribution<float> lognormal(0.0f, 0.5f);
            std::cauchy_distribution<float> cauchy(0.0f, 1.0f);
            for (std::size_t i = 0; i < count; ++i)
                for (std::size_t j = 0; j < nk::dimensions_per_value<scalar_type_>(); ++j) {
                    float const draw = distribution == distribution_t::lognormal_k ? lognormal(generator)
                                                                                   : cauchy(generator);
                    values[i][j] = static_cast<std::uint8_t>(clamp(draw, 0.0f, 255.0f));
                }
        }
    }
    else if constexpr (nk::is_integral_dtype<scalar_type_>()) {
        using small_t = std::conditional_t<nk::is_signed_dtype<scalar_type_>(), std::int32_t, std::uint32_t>;
        using large_t = std::conditional_t<nk::is_signed_dtype<scalar_type_>(), std::int64_t, std::uint64_t>;
        using draw_t = std::conditional_t<sizeof(scalar_type_) <= 4, small_t, large_t>;
        using float_t = std::conditional_t<sizeof(scalar_type_) <= 4, float, double>;
        float_t const low = static_cast<float_t>(to_double(nk::finite_min<scalar_type_>())),
                      high = static_cast<float_t>(to_double(nk::finite_max<scalar_type_>()));
        if (distribution == distribution_t::uniform_k) {
            std::uniform_int_distribution<draw_t> uniform(nk::finite_min<scalar_type_>(),
                                                          nk::finite_max<scalar_type_>());
            for (std::size_t i = 0; i < count; ++i) values[i] = static_cast<scalar_type_>(uniform(generator));
        }
        else if (distribution == distribution_t::lognormal_k) {
            std::lognormal_distribution<float_t> lognormal(0, float_t(0.5));
            std::bernoulli_distribution sign(0.5);
            constexpr float_t signs[] = {1, -1};
            for (std::size_t i = 0; i < count; ++i) {
                float_t draw = lognormal(generator);
                if constexpr (nk::is_signed_dtype<scalar_type_>()) draw *= signs[sign(generator)];
                values[i] = static_cast<scalar_type_>(clamp(draw, low, high));
            }
        }
        else {
            std::cauchy_distribution<float_t> cauchy(0, 1);
            for (std::size_t i = 0; i < count; ++i)
                values[i] = static_cast<scalar_type_>(clamp(cauchy(generator), low, high));
        }
    }
    else if constexpr (nk::is_complex_dtype<scalar_type_>()) {
        using component_t = typename scalar_type_::component_t;
        using float_t = std::conditional_t<sizeof(component_t) <= 4, float, double>;
        float_t const high = static_cast<float_t>(to_double(nk::finite_max<component_t>())),
                      low = static_cast<float_t>(to_double(nk::finite_min<component_t>()));
        std::uniform_real_distribution<float_t> uniform(-10, 10);
        std::lognormal_distribution<float_t> lognormal(0, float_t(0.5));
        std::cauchy_distribution<float_t> cauchy(0, 1);
        std::bernoulli_distribution sign(0.5);
        constexpr float_t signs[] = {1, -1};
        auto const draw = [&]() noexcept -> float_t {
            if (distribution == distribution_t::uniform_k) return uniform(generator);
            if (distribution == distribution_t::lognormal_k)
                return clamp(lognormal(generator) * signs[sign(generator)], low, high);
            return clamp(cauchy(generator), low, high);
        };
        for (std::size_t i = 0; i < count; ++i) {
            float_t const real = draw(), imag = draw();
            values[i] = scalar_type_(narrow<component_t>(real), narrow<component_t>(imag));
        }
    }
    else {
        using float_t = std::conditional_t<sizeof(scalar_type_) <= 4, float, double>;
        float_t const high = static_cast<float_t>(to_double(nk::finite_max<scalar_type_>())),
                      low = static_cast<float_t>(to_double(nk::finite_min<scalar_type_>()));
        if (distribution == distribution_t::uniform_k) {
            std::uniform_real_distribution<float_t> uniform(-10, 10);
            for (std::size_t i = 0; i < count; ++i) values[i] = narrow<scalar_type_>(uniform(generator));
        }
        else if (distribution == distribution_t::lognormal_k) {
            std::lognormal_distribution<float_t> lognormal(0, float_t(0.5));
            std::bernoulli_distribution sign(0.5);
            constexpr float_t signs[] = {1, -1};
            for (std::size_t i = 0; i < count; ++i) {
                float_t draw = lognormal(generator);
                if constexpr (nk::is_signed_dtype<scalar_type_>()) draw *= signs[sign(generator)];
                values[i] = narrow<scalar_type_>(clamp(draw, low, high));
            }
        }
        else {
            std::cauchy_distribution<float_t> cauchy(0, 1);
            for (std::size_t i = 0; i < count; ++i)
                values[i] = narrow<scalar_type_>(clamp(cauchy(generator), low, high));
        }
    }
}

/** Fills @p vector with uniformly random bits, reaching every NaN, infinity, subnormal and
 *  out-of-range value its type can hold. */
template <typename scalar_type_, typename allocator_type_, typename generator_type_>
void fill_random_bits(generator_type_ &generator, nk::vector<scalar_type_, allocator_type_> &vector) {
    std::uniform_int_distribution<unsigned> byte(0, 255);
    auto *bytes = reinterpret_cast<std::uint8_t *>(vector.raw_values_data());
    for (std::size_t index = 0; index < vector.size_bytes(); index++)
        bytes[index] = static_cast<std::uint8_t>(byte(generator));
}

#pragma region Special Values

/** The magnitudes of the special-values lattice: zero, the smallest subnormal and normal, one, 2⁶⁰,
 *  2¹⁰⁰, the largest finite value of the operand's type, infinity, and NaN. */
enum class special_magnitude_t : std::uint8_t {
    zero_k,
    subnormal_k,
    normal_k,
    one_k,
    large_k,
    huge_k,
    largest_k,
    infinity_k,
    nan_k,
};

/** One lattice value: a magnitude and its sign. */
struct special_value_t {
    special_magnitude_t magnitude;
    bool negative;
};

/** Where a sweep places its values: where every output sees them, where a mask or an ignored row
 *  hides them, in padding past what a call reads, or last in a tail of the case's width. */
enum class special_position_t : std::uint8_t {
    visible_k,
    masked_k,
    padded_k,
    tail_k,
};

/** How a sweep places its value: alone, twice in one reduction, or beside its own negation. */
enum class special_placement_t : std::uint8_t {
    single_k,
    pair_k,
    opposing_k,
};

/** One case of a special-values sweep; @c index tells cases apart, so families rotate the
 *  operand and the width by it instead of crossing every one. */
struct special_case_t {
    special_value_t value;
    special_placement_t placement;
    special_position_t position;
    std::size_t index;
};

/** The spelling a failed sweep case prints a lattice value in. */
inline std::string format_as(special_value_t value) {
    constexpr char const *names[] = {"0", "subnormal", "normal", "1", "2^60", "2^100", "max", "inf", "NaN"};
    return fmt::format("{}{}", value.negative ? "-" : "+", names[static_cast<std::size_t>(value.magnitude)]);
}

/** The spelling a failed sweep case prints a position in. */
inline std::string_view format_as(special_position_t position) {
    constexpr std::string_view names[] = {"visible", "masked", "padded", "tail"};
    return names[static_cast<std::size_t>(position)];
}

/** The spelling a failed sweep case prints a placement in. */
inline std::string_view format_as(special_placement_t placement) {
    constexpr std::string_view names[] = {"single", "pair", "opposing"};
    return names[static_cast<std::size_t>(placement)];
}

/** The spelling a failed case prints a sweep case in, like "sweep -inf pair at a tail position". */
inline std::string format_as(special_case_t const &sweep) {
    return fmt::format("sweep {} {} at a {} position", sweep.value, sweep.placement, sweep.position);
}

/** Every lattice value alone at every position, then each in a pair and, for non-negative ones,
 *  beside its negation, at positions that rotate with the case. */
inline std::vector<special_case_t> special_cases() {
    constexpr special_position_t positions[] = {special_position_t::visible_k, special_position_t::masked_k,
                                                special_position_t::padded_k, special_position_t::tail_k};
    std::vector<special_case_t> cases;
    for (std::size_t magnitude = 0; magnitude <= static_cast<std::size_t>(special_magnitude_t::nan_k); magnitude++)
        for (bool const negative : {false, true}) {
            special_value_t const value {static_cast<special_magnitude_t>(magnitude), negative};
            if (negative && value.magnitude == special_magnitude_t::nan_k) continue;
            for (special_position_t const position : positions)
                cases.push_back({value, special_placement_t::single_k, position, cases.size()});
            cases.push_back({value, special_placement_t::pair_k, positions[cases.size() % 4], cases.size()});
            if (!negative)
                cases.push_back({value, special_placement_t::opposing_k, positions[cases.size() % 4], cases.size()});
        }
    return cases;
}

/** Whether @p scalar_type_ holds lattice values one per element: real floats, not packed codes. */
template <typename scalar_type_>
constexpr bool holds_special_values() noexcept {
    if constexpr (nk::is_integral_dtype<scalar_type_>() || nk::is_complex_dtype<scalar_type_>()) return false;
    else if constexpr (nk::dimensions_per_value<scalar_type_>() != 1) return false;
    else return requires { scalar_type_::positive_min(); };
}

/** @p value in @p scalar_type_, or nothing when the type holds it only rounded, saturated, or not
 *  at all, as F16 holds no 2¹⁰⁰ and E4M3 no infinity. */
template <typename scalar_type_>
std::optional<double> special_value_in(special_value_t value) noexcept {
    if constexpr (!holds_special_values<scalar_type_>()) return std::nullopt;
    else {
        double magnitude = 0;
        switch (value.magnitude) {
        case special_magnitude_t::zero_k: magnitude = 0; break;
        case special_magnitude_t::subnormal_k:
            if constexpr (requires { scalar_type_::subnormal_min(); })
                magnitude = to_double(scalar_type_::subnormal_min());
            else return std::nullopt;
            break;
        case special_magnitude_t::normal_k: magnitude = to_double(scalar_type_::positive_min()); break;
        case special_magnitude_t::one_k: magnitude = 1; break;
        case special_magnitude_t::large_k: magnitude = 0x1p60; break;
        case special_magnitude_t::huge_k: magnitude = 0x1p100; break;
        case special_magnitude_t::largest_k: magnitude = to_double(nk::finite_max<scalar_type_>()); break;
        case special_magnitude_t::infinity_k: magnitude = std::numeric_limits<double>::infinity(); break;
        case special_magnitude_t::nan_k: magnitude = std::numeric_limits<double>::quiet_NaN(); break;
        }
        double const signed_value = value.negative ? -magnitude : magnitude;
        double const held = to_double(narrow<scalar_type_>(signed_value));
        bool const same = std::isnan(signed_value)
                              ? std::isnan(held)
                              : held == signed_value && std::signbit(held) == std::signbit(signed_value);
        if (!same) return std::nullopt;
        return signed_value;
    }
}

/** Places sweep case @p sweep in @p vector, rows of @p width values @p stride_values apart, of
 *  which a call reads the first @p rows and the next stays past it: in the row and element its
 *  index picks when visible, in that row past the call when masked, in the stride padding when
 *  padded, and in the last element when in a tail. A pair repeats the value on the next element,
 *  opposing it negated. Returns whether the type holds the value. */
template <typename vector_type_>
bool place_special(special_case_t const &sweep, vector_type_ &vector, std::size_t rows, std::size_t width,
                   std::size_t stride_values) {
    using value_t = typename vector_type_::value_type;
    if constexpr (!holds_special_values<value_t>()) return false;
    else {
        std::optional<double> const value = special_value_in<value_t>(sweep.value);
        if (!value) return false;
        std::size_t row = sweep.index % rows, element = sweep.index % width, next = (sweep.index + 1) % width;
        switch (sweep.position) {
        case special_position_t::visible_k: break;
        case special_position_t::masked_k: row = rows; break;
        case special_position_t::padded_k: element = width, next = stride_values - 1; break;
        case special_position_t::tail_k: element = width - 1, next = width - 2; break;
        }
        vector[row * stride_values + element] = narrow<value_t>(*value);
        if (sweep.placement != special_placement_t::single_k)
            vector[row * stride_values + next] = narrow<value_t>(
                sweep.placement == special_placement_t::opposing_k ? -*value : *value);
        return true;
    }
}

/** The width of a sweep case's rows: 64, of full vectors, or a tail of 1 to 31 past it. */
inline std::size_t special_width(special_case_t const &sweep) noexcept {
    return sweep.position == special_position_t::tail_k ? 65 + sweep.index % 31 : 64;
}

/** Whether @p result keeps the special-values contract of its F64 @p reference, per @c bound_ratio
 *  within @p bound and one step of the subnormals of @p result_type_. */
template <typename result_type_>
bool special_value_holds(result_type_ result, double reference, double bound) noexcept {
    // A result below the normals rounds there once more for each intermediate that does
    return bound_ratio(result, reference, bound + 2 * half_ulp<result_type_>(0)) <= 1;
}

/** Fails the case in progress for sweep case @p sweep of @p operation, printing its value,
 *  placement and position, and its first element @p index that broke the contract, @p observed
 *  against @p expected. */
inline void report_special_failure(char const *operation, special_case_t const &sweep, std::size_t index,
                                   double observed, double expected) noexcept {
    expect_true(false, "{}, {}, element {}: observed {} expected {}", operation, sweep, index, observed, expected);
}

/** Clears @c FE_INVALID before a kernel call, where WebAssembly keeps no exception flags. */
inline void clear_invalid_flag() noexcept {
#if defined(FE_INVALID)
    std::feclearexcept(FE_INVALID);
#endif
}

/** Whether a kernel raised @c FE_INVALID since @ref clear_invalid_flag; never without flags. */
inline bool raised_invalid_flag() noexcept {
#if defined(FE_INVALID)
    return std::fetestexcept(FE_INVALID) != 0;
#else
    return false;
#endif
}

#pragma endregion Special Values

/** Launches at the bounds @p workspace accepts and one byte past its fastest, which @p scratch
 *  holds, running @p check after each, and expects the sizes just below its bounds refused; false
 *  once an accepted size fails. */
template <typename launch_type_, typename check_type_>
bool expect_workspace_sizes(error_stats_t &stats, nk_workspace_t workspace, std::span<nk::byte_t> scratch,
                            launch_type_ launch, check_type_ check) noexcept {
    if (!stats.expect_true(workspace.device.smallest_bytes <= workspace.device.fastest_bytes,
                           "smallest workspace exceeds fastest workspace"))
        return false;
    if (workspace.device.fastest_bytes && !stats.expect_true(scratch.size() > workspace.device.fastest_bytes,
                                                             "workspace lacks the extra byte for the upper bound test"))
        return false;
    auto const launch_with = [&](std::size_t bytes) {
        return launch(bytes ? scratch.first(bytes) : std::span<nk::byte_t> {});
    };
    auto const expect_refused = [&](std::size_t bytes) {
        stats.expect_true(launch_with(bytes) == nk_unexpected_dimensions_k, "a short workspace was accepted");
    };
    auto const expect_runs = [&](std::size_t bytes) {
        if (!stats.expect_status(launch_with(bytes))) return false;
        check();
        return true;
    };
    std::size_t const span = workspace.device.fastest_bytes - workspace.device.smallest_bytes;
    if (workspace.device.smallest_bytes != 0) // just below the least it accepts
        expect_refused(workspace.device.smallest_bytes - 1);
    if (span > 1 && workspace.device.bytes_per_slot == 0) expect_refused(workspace.device.fastest_bytes - 1);
    if (!expect_runs(workspace.device.smallest_bytes)) return false;
    if (workspace.device.bytes_per_slot) {
        if (span > workspace.device.bytes_per_slot &&
            !expect_runs(workspace.device.smallest_bytes + workspace.device.bytes_per_slot))
            return false;
        if (span > 1 && !expect_runs(workspace.device.fastest_bytes - 1)) return false;
    }
    if (span != 0 && !expect_runs(workspace.device.fastest_bytes)) return false;
    return workspace.device.fastest_bytes == 0 || expect_runs(workspace.device.fastest_bytes + 1);
}

/** The band an alignment case restricts its rows to. */
enum class alignments_band_t {

    /** No band: every cell is reachable. */
    full_k,

    /** A run of columns around the diagonal of each row. */
    banded_k,

    /** The same band with the middle row emptied, so no path exists. */
    disconnected_k,

    /** The band of the middle row reaches a column past the matrix, which a CPU refuses and a
     *  device answers with NaN. */
    invalid_k,
};

/** The gap penalties of an alignment case, before any scaling. */
enum class alignments_gaps_t {

    /** Opening and extending both cost 0.375, so the affine recurrence is the linear one. */
    linear_k,

    /** Opening costs 0.6 and extending is free, as the chain metrics need. */
    open_only_k,

    /** Opening costs 0.6 and extending 0.125. */
    wide_affine_k,

    /** Opening costs 0.5 and extending 0.125. */
    affine_k,
};

inline std::string_view format_as(alignments_band_t band) noexcept {
    constexpr std::string_view names[] = {"full", "banded", "disconnected", "invalid"};
    return names[static_cast<std::size_t>(band)];
}

inline std::string_view format_as(alignments_gaps_t gaps) noexcept {
    constexpr std::string_view names[] = {"linear", "open-only", "wide affine", "affine"};
    return names[static_cast<std::size_t>(gaps)];
}

/** The cost of opening a gap under @p gaps. */
inline nk_f64_t alignments_gap_open(alignments_gaps_t gaps) noexcept {
    constexpr nk_f64_t opens[] = {0.375, 0.6, 0.6, 0.5};
    return opens[static_cast<std::size_t>(gaps)];
}

/** The cost of extending a gap by one more cell under @p gaps. */
inline nk_f64_t alignments_gap_extend(alignments_gaps_t gaps) noexcept {
    constexpr nk_f64_t extends[] = {0.375, 0, 0.125, 0.125};
    return extends[static_cast<std::size_t>(gaps)];
}

#pragma region Backends

/** Runs CPU kernels in place: operands in host memory, direct calls, results readable at once,
 *  keeping the first failed status. */
struct host_backend_t {

    /** The allocator every kernel operand comes from. */
    template <typename value_type_>
    using allocator = heap_allocator<value_type_>;

    /** The first failed call's status since the last @c synchronize, which skips later calls. */
    nk_status_t failure = nk_success_k;

    /** Row stride for @p row_bytes: exactly one row, keeping the tightest stride covered. */
    static constexpr std::size_t row_stride(std::size_t row_bytes) noexcept { return row_bytes; }

    /** Use an odd output pitch to catch stores that assume alignment. */
    static constexpr std::size_t output_padding(std::size_t) noexcept { return 1; }

    /** Calls @p kernel with @p arguments and the null stream of the CPU, unless a call failed. */
    template <typename kernel_type_, typename... arguments_types_>
    void call(kernel_type_ kernel, arguments_types_... arguments) noexcept {
        if (failure == nk_success_k) failure = kernel(arguments..., nullptr);
    }

    /** Returns and clears the first failure since the last call to it. */
    nk_status_t synchronize() noexcept { return std::exchange(failure, nk_success_k); }
};

/** Checks a guarantee made only by CPU kernels. */
template <typename check_type_>
void check_host_contract(host_backend_t &, check_type_ check) {
    check();
}

template <typename backend_type_>
backend_type_ make_backend() {
    return {};
}

/** The allocator @p backend hands out @p value_type_ from: stateless, unless the backend's memory
 *  belongs to a context it holds and it overloads this. */
template <typename value_type_, typename backend_type_>
typename backend_type_::template allocator<value_type_> allocator_of(backend_type_ const &) noexcept {
    return {};
}

/** A vector of @p value_type_ in the memory the kernels of @p backend_type_ read and write. */
template <typename value_type_, typename backend_type_>
using backend_vector = nk::vector<value_type_, typename backend_type_::template allocator<value_type_>>;

/** A zeroed vector of @p count values in @p backend memory, aborting on exhaustion. */
template <typename value_type_, typename backend_type_>
[[nodiscard]] backend_vector<value_type_, backend_type_> make_vector(backend_type_ const &backend, std::size_t count) {
    auto [vector, status] = backend_vector<value_type_, backend_type_>::zeros(count,
                                                                              allocator_of<value_type_>(backend));
    if (nk::failed(status)) std::abort();
    return std::move(vector);
}

#pragma endregion Backends

/** The cases of each test module, which register them through @c run_kernel_case . */
void run_cast_cases();
void run_reduce_cases();
void run_dot_cases();
void run_spatial_cases();
void run_set_cases();
void run_curved_cases();
void run_probability_cases();
void run_each_cases();
void run_trigonometry_cases();
void run_geospatial_cases();
void run_shapes_cases();
void run_shapes_fast_math_cases();
void run_alignments_cases();
void run_sparse_cases();
void run_vector_cases();
void run_tensor_cases();
void run_maxsim_cases();
void run_each_cuda_cases();
void run_each_rocm_cases();
void run_each_metal_cases();
void run_cast_cuda_cases();
void run_cast_rocm_cases();
void run_cast_metal_cases();
void run_reduce_cuda_cases();
void run_reduce_metal_cases();
void run_shapes_cuda_cases();
void run_shapes_rocm_cases();
void run_alignments_cuda_cases();
void run_alignments_rocm_cases();
void run_shapes_metal_cases();
void run_alignments_metal_cases();
void run_tensor_cuda_cases();

/** The cross/batch cases, one ISA-family file each. */
void run_cross_serial_cases();
void run_cross_runtime_cases();
void run_cross_x8664_cases();
void run_cross_x8664amx_cases();
void run_cross_arm64_cases();
void run_cross_blas_cases();
void run_cross_riscv64_cases();
void run_cross_ppc64_cases();
void run_cross_loongarch64_cases();
void run_cross_wasm_cases();
void run_cross_cuda_cases();
void run_cross_rocm_cases();
void run_cross_metal_cases();

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_HARNESS_HPP
