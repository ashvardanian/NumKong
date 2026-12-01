/**
 *  @file test/alignments.cpp
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignment, warping, superposition and Warping-Procrustes tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <numeric> // `std::iota`

#include "harness.hpp"
#include "numkong/alignments.h"
#include "numkong/shapes.h"

namespace ashvardanian::numkong::test {

template <typename raw_type_>
using alignment_kernel_t = nk_status_t (*)(raw_type_ const *, nk_size_t, nk_size_t, nk_size_t, nk_u32_t const *,
                                           nk_u32_t const *, nk_f64_t, nk_f64_t, nk_u32_t *, nk_u32_t *, nk_size_t,
                                           nk_size_t *, nk_f64_t *, void *, nk_size_t, nk_stream_t);
template <typename raw_type_>
using warping_kernel_t = nk_status_t (*)(raw_type_ const *, nk_size_t, nk_size_t, nk_size_t, nk_u32_t const *,
                                         nk_u32_t const *, nk_u32_t *, nk_u32_t *, nk_size_t, nk_size_t *, nk_f64_t *,
                                         void *, nk_size_t, nk_stream_t);
template <typename raw_type_>
using superposition_kernel_t = nk_status_t (*)(raw_type_ const *, nk_size_t, raw_type_ const *, nk_size_t,
                                               nk_u32_t const *, nk_u32_t const *, nk_size_t, nk_f64_t *, nk_f64_t *,
                                               nk_f64_t *, nk_stream_t);
using alignments_workspace_kernel_t = nk_status_t (*)(nk_size_t, nk_size_t, nk_workspace_t *, nk_stream_t);
template <typename raw_type_>
using shapes_pack_kernel_t = nk_status_t (*)(raw_type_ const *, nk_size_t, void *, nk_stream_t);
using shapes_pack_size_kernel_t = nk_status_t (*)(nk_size_t, nk_size_t *);
template <typename result_type_>
using warpingprocrustes_kernel_t = nk_status_t (*)(void const *const *, nk_size_t, void const *const *, nk_size_t,
                                                   nk_size_t, nk_size_t, result_type_ *, nk_size_t, nk_f32_t *, void *,
                                                   nk_size_t, nk_stream_t);

/** A long double kept with its rounding error by TwoSum, so the references below stay exact past
 *  the kernels' compensated @c f64 even where long double is double, as on Apple silicon. */
struct reference_sum_t {
    long double high = 0, low = 0;
    reference_sum_t() = default;
    reference_sum_t(long double value) : high(value) {}
    long double total() const noexcept { return high + low; }
    friend reference_sum_t operator+(reference_sum_t sum, long double addend) noexcept {
        long double const running = sum.high + addend;
        if (!std::isfinite(running)) return reference_sum_t(running);
        long double const recovered = running - sum.high;
        reference_sum_t result(running);
        result.low = sum.low + ((sum.high - (running - recovered)) + (addend - recovered));
        return result;
    }
    friend bool operator<(reference_sum_t const &left, reference_sum_t const &right) noexcept {
        return left.total() < right.total();
    }
};

inline reference_sum_t min_of(reference_sum_t first, reference_sum_t second) noexcept {
    return second < first ? second : first;
}

inline reference_sum_t max_of(reference_sum_t first, reference_sum_t second) noexcept {
    return first < second ? second : first;
}

/** Whether a reference program skips the cells outside the bands. */
enum class band_t { full_k, banded_k };

/** Which recurrence @c alignments_reference runs. */
enum class recurrence_t { alignment_k, warping_k };

/** The textbook dynamic program over the full matrix, with cells outside the bands unreachable:
 *  max-plus with free end gaps for an alignment, and anchored min-plus for warping. */
inline long double alignments_reference(std::vector<long double> const &matrix, std::size_t rows, std::size_t columns,
                                        std::vector<nk_u32_t> const &begins, std::vector<nk_u32_t> const &ends,
                                        band_t band, recurrence_t recurrence, long double gap) {
    bool const banded = band == band_t::banded_k, warping = recurrence == recurrence_t::warping_k;
    reference_sum_t const outside(warping ? INFINITY : -INFINITY);
    std::vector<reference_sum_t> values((rows + 1) * (columns + 1), outside);
    auto at = [&](std::size_t row, std::size_t column) -> reference_sum_t & {
        return values[row * (columns + 1) + column];
    };
    if (warping) at(0, 0) = 0;
    else {
        for (std::size_t row = 0; row <= rows; ++row) at(row, 0) = 0;
        for (std::size_t column = 0; column <= columns; ++column) at(0, column) = 0;
    }
    reference_sum_t best = 0;
    for (std::size_t row = 1; row <= rows; ++row)
        for (std::size_t column = 1; column <= columns; ++column) {
            if (banded && (column - 1 < begins[row - 1] || column - 1 >= ends[row - 1])) continue;
            long double const cell = matrix[(row - 1) * columns + column - 1];
            reference_sum_t const diagonal = at(row - 1, column - 1), left = at(row, column - 1);
            reference_sum_t const up = at(row - 1, column);
            if (warping) at(row, column) = min_of(min_of(diagonal, left), up) + cell;
            else {
                reference_sum_t const matched = diagonal.high == -INFINITY ? diagonal : diagonal + cell;
                at(row, column) = max_of(max_of(matched, left + -gap), up + -gap);
                if ((row == rows || column == columns) && best < at(row, column)) best = at(row, column);
            }
        }
    return warping ? at(rows, columns).total() : best.total();
}

/** Gotoh's affine program over the full matrix, as @c nk_alignment_f64_best documents it, with
 *  cells outside the bands unreachable. */
inline long double alignment_affine_reference(std::vector<long double> const &matrix, std::size_t rows,
                                              std::size_t columns, std::vector<nk_u32_t> const &begins,
                                              std::vector<nk_u32_t> const &ends, band_t band, long double gap_open,
                                              long double gap_extend) {
    std::size_t const width = columns + 1;
    std::vector<reference_sum_t> h((rows + 1) * width, reference_sum_t(-INFINITY)), e(h), f(h);
    for (std::size_t row = 0; row <= rows; ++row) h[row * width] = 0;
    for (std::size_t column = 0; column <= columns; ++column) h[column] = 0;
    reference_sum_t best = 0;
    for (std::size_t row = 1; row <= rows; ++row)
        for (std::size_t column = 1; column <= columns; ++column) {
            if (band == band_t::banded_k && (column - 1 < begins[row - 1] || column - 1 >= ends[row - 1])) continue;
            std::size_t const cell = row * width + column;
            e[cell] = max_of(h[cell - 1] + -gap_open, e[cell - 1] + -gap_extend);
            f[cell] = max_of(h[cell - width] + -gap_open, f[cell - width] + -gap_extend);
            reference_sum_t const diagonal = h[cell - width - 1];
            reference_sum_t const matched = diagonal.high == -INFINITY
                                                ? diagonal
                                                : diagonal + matrix[(row - 1) * columns + column - 1];
            h[cell] = max_of(max_of(matched, e[cell]), f[cell]);
            if ((row == rows || column == columns) && best < h[cell]) best = h[cell];
        }
    return best.total();
}

/** The cost of the gaps between consecutive matched pairs of a path, by the affine rule. */
inline long double alignment_gaps_cost(std::vector<nk_u32_t> const &path_rows,
                                       std::vector<nk_u32_t> const &path_columns, std::size_t count,
                                       long double gap_open, long double gap_extend) {
    long double cost = 0;
    for (std::size_t index = 1; index < count; ++index)
        for (std::size_t length : {(std::size_t)(path_rows[index] - path_rows[index - 1] - 1),
                                   (std::size_t)(path_columns[index] - path_columns[index - 1] - 1)})
            if (length) cost += gap_open + (long double)(length - 1) * gap_extend;
    return cost;
}

/** Alignment and warping against the long double program over random, banded, disconnected, NaN,
 *  empty, short-path and ±2⁶⁰⁰ matrices. */
template <typename scalar_type_>
error_stats_t test_alignments(alignments_workspace_kernel_t workspace_kernel,
                              alignment_kernel_t<typename scalar_type_::raw_t> alignment,
                              warping_kernel_t<typename scalar_type_::raw_t> warping) {
    using raw_t = typename scalar_type_::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    std::size_t const largest = 24;
    nk_workspace_t record;
    stats.expect_status(workspace_kernel(largest, largest, &record, nullptr));
    auto workspace = make_vector<nk_u8_t>(record.fastest_bytes + nk_default_alignment_k);
    void *aligned = (void *)(((std::uintptr_t)workspace.data() + nk_default_alignment_k - 1) &
                             ~(std::uintptr_t)(nk_default_alignment_k - 1));
    std::vector<raw_t> matrix(largest * largest);
    std::vector<long double> wide(largest * largest);
    std::vector<nk_u32_t> begins(largest), ends(largest), path_rows(2 * largest), path_columns(2 * largest);
    // Linear gaps pin the plain recurrence, open-only gaps the chain metrics, and the rest
    nk_f64_t const gap_opens[3] = {0.375, 0.6, 0.5}, gap_extends[3] = {0.375, 0.0, 0.125};
    nk_f64_t const gap = 0.375;
    for (std::size_t trial = 0; trial != 256; ++trial) {
        std::size_t const rows = 1 + generator() % largest, columns = 1 + generator() % largest;
        bool const banded = trial % 3 == 1, disconnected = trial % 9 == 4 && rows > 2;
        nk_f64_t const scale = !std::is_same_v<raw_t, nk_f64_t> ? 1
                               : trial % 8 == 3                 ? 0x1p600
                               : trial % 8 == 7                 ? 1e165
                                                                : 1;
        long double magnitude = 0;
        for (std::size_t cell = 0; cell != rows * columns; ++cell) {
            nk_f64_t const value = uniform(generator) * scale;
            matrix[cell] = (raw_t)value, wide[cell] = (long double)matrix[cell];
            magnitude += std::fabs(wide[cell]);
        }
        for (std::size_t row = 0; row != rows; ++row) {
            std::size_t const center = row * columns / rows;
            begins[row] = (nk_u32_t)(center > 3 ? center - 3 : 0);
            ends[row] = (nk_u32_t)nk::min_of<std::size_t>(center + 4, columns);
        }
        if (disconnected) begins[rows / 2] = ends[rows / 2] = 0;
        nk_u32_t const *band_begins = banded || disconnected ? begins.data() : nullptr;
        nk_u32_t const *band_ends = banded || disconnected ? ends.data() : nullptr;
        nk_error_bound_t const bound = nk_alignments_error_bound(scalar_type_::dtype(), rows, columns);
        nk_f64_t const gap_open = gap_opens[trial % 3] * scale, gap_extend = gap_extends[trial % 3] * scale;
        for (bool const is_warping : {false, true}) {
            // Warping sums the magnitudes of non-negative costs
            if (is_warping)
                for (std::size_t cell = 0; cell != rows * columns; ++cell)
                    matrix[cell] = (raw_t)std::fabs((nk_f64_t)matrix[cell]), wide[cell] = std::fabs(wide[cell]);
            band_t const band = banded || disconnected ? band_t::banded_k : band_t::full_k;
            long double const expected =
                is_warping ? alignments_reference(wide, rows, columns, begins, ends, band, recurrence_t::warping_k, 0)
                           : alignment_affine_reference(wide, rows, columns, begins, ends, band, gap_open, gap_extend);
            // Equal penalties are the linear gap exactly
            if (!is_warping && gap_open == gap_extend)
                stats.expect_true(expected == alignments_reference(wide, rows, columns, begins, ends, band,
                                                                   recurrence_t::alignment_k, gap_open),
                                  "an affine gap with equal penalties left the linear one");
            nk_size_t count = 0;
            nk_f64_t result = 0;
            nk_status_t const status = is_warping
                                           ? warping(matrix.data(), rows, columns, columns * sizeof(raw_t), band_begins,
                                                     band_ends, path_rows.data(), path_columns.data(), rows + columns,
                                                     &count, &result, aligned, record.fastest_bytes, nullptr)
                                           : alignment(matrix.data(), rows, columns, columns * sizeof(raw_t),
                                                       band_begins, band_ends, gap_open, gap_extend, path_rows.data(),
                                                       path_columns.data(), rows + columns, &count, &result, aligned,
                                                       record.fastest_bytes, nullptr);
            stats.expect_status(status);
            stats.accumulate_bounded(
                f64_t(result), (nk_f64_t)expected,
                bound.relative * std::fabs((nk_f64_t)expected) + bound.magnitude * (nk_f64_t)magnitude);
            // The path walks the result's cells: each for warping, the matches for an alignment
            // The path's own cells, summed exactly, as long double is only double on some targets
            reference_sum_t path_sum = 0;
            for (std::size_t index = 0; index != count; ++index) {
                path_sum = path_sum + wide[path_rows[index] * columns + path_columns[index]];
                if (!index) continue;
                std::size_t const row_step = path_rows[index] - path_rows[index - 1];
                std::size_t const column_step = path_columns[index] - path_columns[index - 1];
                stats.expect_true(is_warping ? row_step <= 1 && column_step <= 1 && row_step + column_step
                                             : path_rows[index] > path_rows[index - 1] &&
                                                   path_columns[index] > path_columns[index - 1],
                                  "a path stepped backwards or skipped");
            }
            if (is_warping) {
                stats.expect_true(std::isinf((nk_f64_t)expected) == (count == 0), "warping's path broke its band");
                if (count)
                    stats.expect_true(path_rows[0] == 0 && path_columns[0] == 0 && path_rows[count - 1] == rows - 1 &&
                                          path_columns[count - 1] == columns - 1,
                                      "warping's path left its anchors"),
                        stats.accumulate_bounded(
                            f64_t((nk_f64_t)path_sum.total()), result,
                            bound.relative * std::fabs(result) + bound.magnitude * (nk_f64_t)magnitude);
            }
            // An alignment's matches and inner gaps score the result, short of a trailing gap
            else
                stats.expect_true(path_sum.total() -
                                          alignment_gaps_cost(path_rows, path_columns, count, gap_open, gap_extend) +
                                          1e-9L * (magnitude + 1) >=
                                      result,
                                  "the matches and their gaps score below the result");
        }
    }
    nk_size_t count = 7;
    nk_f64_t result = 0;
    raw_t specials[4] = {1, 2, 3, 4};
    // A short path, or a band past the columns, is refused before anything runs
    stats.expect_true(
        warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(), path_columns.data(), 3, &count,
                &result, aligned, record.fastest_bytes, nullptr) == nk_unexpected_dimensions_k,
        "a short path was accepted");
    nk_u32_t const wide_begins[2] = {0, 0}, wide_ends[2] = {2, 3};
    stats.expect_true(alignment(specials, 2, 2, 2 * sizeof(raw_t), wide_begins, wide_ends, gap, gap, path_rows.data(),
                                path_columns.data(), 4, &count, &result, aligned, record.fastest_bytes,
                                nullptr) == nk_unexpected_dimensions_k,
                      "a band past the columns was accepted");
    stats.expect_true(
        warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(), path_columns.data(), 4, &count,
                &result, aligned, 0, nullptr) == nk_unexpected_dimensions_k,
        "a short workspace was accepted");
    // Empty sides: warping is infinite and an alignment scores zero, both without a path
    stats.expect_status(warping(specials, 0, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, aligned, record.fastest_bytes, nullptr));
    stats.expect_true(result == INFINITY && count == 0, "an empty warping was finite");
    stats.expect_status(alignment(specials, 2, 0, 0, nullptr, nullptr, gap, gap, path_rows.data(), path_columns.data(),
                                  4, &count, &result, aligned, record.fastest_bytes, nullptr));
    stats.expect_true(result == 0 && count == 0, "an empty alignment scored");
    // NaN wins over every case, an infinite cost stays infinite, and subnormals keep their sums
    specials[3] = (raw_t)NAN;
    for (bool const is_warping : {false, true}) {
        nk_status_t const status = is_warping ? warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr,
                                                        path_rows.data(), path_columns.data(), 4, &count, &result,
                                                        aligned, record.fastest_bytes, nullptr)
                                              : alignment(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, gap, gap,
                                                          path_rows.data(), path_columns.data(), 4, &count, &result,
                                                          aligned, record.fastest_bytes, nullptr);
        stats.expect_status(status);
        stats.expect_true(std::isnan(result) && count == 0, "a NaN cell gave a number");
    }
    specials[3] = (raw_t)INFINITY;
    stats.expect_status(warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, aligned, record.fastest_bytes, nullptr));
    stats.expect_true(result == INFINITY && count == 0, "an infinite last cost gave a finite warp");
    raw_t const tiny = std::numeric_limits<raw_t>::denorm_min();
    raw_t const subnormals[4] = {tiny, 0, 0, tiny};
    stats.expect_status(warping(subnormals, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, aligned, record.fastest_bytes, nullptr));
    stats.expect_true(result == 2 * (nk_f64_t)tiny && count == 2, "subnormal costs lost their sum");
    return stats;
}

/** Superposition recovers a random proper rotation and translation of its own chain, at unit and
 *  ±2⁶⁰⁰ scales, and keeps the NaN, identity and index contracts. */
template <typename scalar_type_>
error_stats_t test_superposition(superposition_kernel_t<typename scalar_type_::raw_t> superposition) {
    using raw_t = typename scalar_type_::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::size_t const points = 32;
    std::vector<raw_t> a(points * 3), b(points * 3);
    std::vector<nk_u32_t> order(points);
    std::iota(order.begin(), order.end(), 0u);
    nk_f64_t rotation[9], translation[3], rmsd;
    for (std::size_t trial = 0; trial != 64; ++trial) {
        nk_f64_t quaternion[4], norm = 0;
        for (nk_f64_t &value : quaternion) value = normal(generator), norm += value * value;
        for (nk_f64_t &value : quaternion) value /= std::sqrt(norm);
        nk_f64_t const w = quaternion[0], x = quaternion[1], y = quaternion[2], z = quaternion[3];
        nk_f64_t const expected[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
                                      2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                                      2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
        nk_f64_t const scale = std::is_same_v<raw_t, nk_f64_t> && trial % 2 ? 0x1p600 : 1;
        nk_f64_t shift[3];
        for (nk_f64_t &value : shift) value = normal(generator) * 4 * scale;
        std::size_t const pairs = trial == 0 ? 3 : points;
        for (std::size_t point = 0; point != points; ++point)
            for (std::size_t axis = 0; axis != 3; ++axis) a[point * 3 + axis] = (raw_t)(normal(generator) * scale);
        for (std::size_t point = 0; point != points; ++point)
            for (std::size_t axis = 0; axis != 3; ++axis)
                b[point * 3 + axis] = (raw_t)(expected[axis * 3] * (nk_f64_t)a[point * 3] +
                                              expected[axis * 3 + 1] * (nk_f64_t)a[point * 3 + 1] +
                                              expected[axis * 3 + 2] * (nk_f64_t)a[point * 3 + 2] + shift[axis]);
        stats.expect_status(superposition(a.data(), points, b.data(), points, order.data(), order.data(), pairs,
                                          rotation, translation, &rmsd, nullptr));
        // Inputs rounded into their type move the fit by about their own precision
        nk_f64_t const input_unit = std::is_same_v<raw_t, nk_f64_t> ? 0x1p-50 : 0x1p-20;
        nk_f64_t const entry_bound = nk_superposition_error_bound(scalar_type_::dtype(), pairs).magnitude +
                                     64 * input_unit;
        for (std::size_t cell = 0; cell != 9; ++cell)
            stats.accumulate_bounded(f64_t(rotation[cell]), expected[cell], entry_bound);
        for (std::size_t axis = 0; axis != 3; ++axis)
            stats.accumulate_bounded(f64_t(translation[axis]), shift[axis], entry_bound * 64 * scale);
        stats.accumulate_bounded(f64_t(rmsd), 0.0, entry_bound * 16 * scale);
    }
    stats.expect_true(superposition(a.data(), points, b.data(), points - 1, order.data(), order.data(), points,
                                    rotation, translation, &rmsd, nullptr) == nk_unexpected_dimensions_k,
                      "a pair index past its count was accepted");
    stats.expect_status(
        superposition(a.data(), points, b.data(), points, nullptr, nullptr, 0, rotation, translation, &rmsd, nullptr));
    stats.expect_true(rotation[0] == 1 && rotation[1] == 0 && rotation[4] == 1 && translation[0] == 0 && rmsd == 0,
                      "no pairs moved the identity");
    a[4] = (raw_t)NAN;
    stats.expect_status(superposition(a.data(), points, b.data(), points, order.data(), order.data(), 2, rotation,
                                      translation, &rmsd, nullptr));
    stats.expect_true(std::isnan(rotation[0]) && std::isnan(translation[2]) && std::isnan(rmsd),
                      "a NaN point gave a number");
    a[4] = (raw_t)INFINITY;
    stats.expect_status(superposition(a.data(), points, b.data(), points, order.data(), order.data(), points, rotation,
                                      translation, &rmsd, nullptr));
    stats.expect_true(std::isnan(rmsd), "an infinite point gave a number");
    return stats;
}

/** Warping-Procrustes is zero between rigid copies of a chain, symmetric, NaN for a NaN pack,
 *  zero or infinite for empty chains, and refuses short workspaces and oversized packs. */
template <typename scalar_type_>
error_stats_t test_warpingprocrustes_packed(
    shapes_pack_size_kernel_t pack_size, shapes_pack_kernel_t<typename scalar_type_::raw_t> pack,
    alignments_workspace_kernel_t workspace_kernel,
    warpingprocrustes_kernel_t<typename scalar_type_::shapes_distance_t::raw_t> warpingprocrustes) {
    using raw_type_ = typename scalar_type_::raw_t;
    using result_type_ = typename scalar_type_::shapes_distance_t::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<nk_f64_t> angle(0, 6.283185307179586), noise(-0.5, 0.5);
    std::size_t const counts[4] = {24, 24, 17, 0};
    std::size_t const chains = 4, largest = 24;
    nk_size_t pack_bytes = 0;
    stats.expect_status(pack_size(largest, &pack_bytes));
    pack_bytes = nk::divide_round_up(pack_bytes, nk_default_alignment_k) * nk_default_alignment_k;
    auto packs_memory = make_vector<nk_u8_t>(chains * pack_bytes + nk_default_alignment_k);
    nk_u8_t *packs_base = (nk_u8_t *)(((std::uintptr_t)packs_memory.data() + nk_default_alignment_k - 1) &
                                      ~(std::uintptr_t)(nk_default_alignment_k - 1));
    std::vector<scalar_type_> points(largest * 3);
    std::vector<nk_f64_t> curve(largest * 3);
    for (std::size_t index = 0; index != largest; ++index)
        curve[index * 3] = (nk_f64_t)index, curve[index * 3 + 1] = 3 * std::sin(index * 0.5) + noise(generator),
                      curve[index * 3 + 2] = 2 * std::cos(index * 0.3) + noise(generator);
    void const *packs[chains];
    nk_f64_t const turn = angle(generator), cosine = std::cos(turn), sine = std::sin(turn);
    for (std::size_t chain = 0; chain != chains; ++chain) {
        for (std::size_t index = 0; index != counts[chain]; ++index) {
            nk_f64_t const *point = &curve[index * 3];
            bool const rotate = chain == 1;
            points[index * 3] = narrow<scalar_type_>(rotate ? cosine * point[0] - sine * point[1] + 5 : point[0]);
            points[index * 3 + 1] = narrow<scalar_type_>(rotate ? sine * point[0] + cosine * point[1] - 1 : point[1]);
            points[index * 3 + 2] = narrow<scalar_type_>(rotate ? point[2] + 2 : point[2]);
        }
        packs[chain] = packs_base + chain * pack_bytes;
        stats.expect_status(
            pack(reinterpret_cast<raw_type_ const *>(points.data()), counts[chain], (void *)packs[chain], nullptr));
    }
    nk_workspace_t record;
    stats.expect_status(workspace_kernel(largest, largest, &record, nullptr));
    auto workspace = make_vector<nk_u8_t>(record.fastest_bytes + nk_default_alignment_k);
    void *aligned = (void *)(((std::uintptr_t)workspace.data() + nk_default_alignment_k - 1) &
                             ~(std::uintptr_t)(nk_default_alignment_k - 1));
    result_type_ results[chains * chains];
    nk_f32_t rotations[chains * chains * 9];
    stats.expect_status(warpingprocrustes(packs, chains, packs, chains, largest, largest, results,
                                          chains * sizeof(result_type_), rotations, aligned, record.fastest_bytes,
                                          nullptr));
    nk_f64_t const spread = 24;
    nk_f64_t const bound = std::is_same_v<scalar_type_, f64_t>   ? 1e-9 * spread
                           : std::is_same_v<scalar_type_, f32_t> ? 1e-4 * spread
                                                                 : 5e-2 * spread;
    stats.accumulate_bounded(f64_t((nk_f64_t)results[0 * chains + 1]), 0.0, bound);
    stats.accumulate_bounded(f64_t((nk_f64_t)results[1 * chains + 0]), 0.0, bound);
    stats.accumulate_bounded(f64_t((nk_f64_t)results[0 * chains + 0]), 0.0, bound);
    for (std::size_t row = 0; row != chains; ++row)
        for (std::size_t column = 0; column != chains; ++column)
            stats.expect_true(results[row * chains + column] == results[column * chains + row],
                              "Warping-Procrustes was asymmetric");
    stats.expect_true(results[3 * chains + 3] == 0 && std::isinf((nk_f64_t)results[2 * chains + 3]),
                      "empty chains broke their zero and infinity");
    stats.expect_true(results[0 * chains + 2] > 0, "different chains scored zero");
    // The rotation of chain 1 onto chain 0 undoes the turn about z
    // Rotations come out in f32 for every input type
    nk_f64_t const rotation_bound = nk::max_of<nk_f64_t>(bound / spread, 0x1p-22);
    stats.accumulate_bounded(f64_t(rotations[(0 * chains + 1) * 9 + 0]), cosine, rotation_bound);
    stats.accumulate_bounded(f64_t(rotations[(0 * chains + 1) * 9 + 1]), sine, rotation_bound);
    stats.expect_true(
        warpingprocrustes(packs, chains, packs, chains, largest, largest, results, chains * sizeof(result_type_),
                          rotations, aligned, record.fastest_bytes - 1, nullptr) == nk_unexpected_dimensions_k,
        "a short workspace was accepted");
    stats.expect_true(
        warpingprocrustes(packs, chains, packs, chains, 16, largest, results, chains * sizeof(result_type_), rotations,
                          aligned, record.fastest_bytes, nullptr) == nk_unexpected_dimensions_k,
        "a pack above its side's largest was accepted");
    points[5] = narrow<scalar_type_>(NAN);
    stats.expect_status(pack(reinterpret_cast<raw_type_ const *>(points.data()), counts[2], (void *)packs[2], nullptr));
    stats.expect_status(warpingprocrustes(packs, chains, packs, chains, largest, largest, results,
                                          chains * sizeof(result_type_), rotations, aligned, record.fastest_bytes,
                                          nullptr));
    stats.expect_true(std::isnan((nk_f64_t)results[0 * chains + 2]) && std::isnan(rotations[(0 * chains + 2) * 9]),
                      "a NaN chain gave a number");
    return stats;
}

/** The dispatch point @p best_ over capability @p capability_ alone, in the shape of its
 *  capability kernels, so a registration tests one tier through the dispatched exports. */
template <nk_capability_t capability_, auto best_>
inline constexpr auto capability_best =
    [](auto... arguments) noexcept { return call_best<best_>(capability_, arguments...); };

void run_alignments_cases() {
    auto const serial = nk_cap_serial_k;
    run_kernel_case("nk_alignment_f64_serial", test_alignments<f64_t>, serial, nk_alignment_workspace_f64_serial,
                    nk_alignment_f64_serial, nk_warping_f64_serial);
    run_kernel_case("nk_alignment_f32_serial", test_alignments<f32_t>, serial, nk_alignment_workspace_f32_serial,
                    nk_alignment_f32_serial, nk_warping_f32_serial);
    run_kernel_case("nk_superposition_f64_serial", test_superposition<f64_t>, serial, nk_superposition_f64_serial);
    run_kernel_case("nk_superposition_f32_serial", test_superposition<f32_t>, serial, nk_superposition_f32_serial);
    run_kernel_case("nk_warpingprocrustes_packed_f64_serial", test_warpingprocrustes_packed<f64_t>, serial,
                    nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial,
                    nk_warpingprocrustes_packed_workspace_f64_serial, nk_warpingprocrustes_packed_f64_serial);
    run_kernel_case("nk_warpingprocrustes_packed_f32_serial", test_warpingprocrustes_packed<f32_t>, serial,
                    nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial,
                    nk_warpingprocrustes_packed_workspace_f32_serial, nk_warpingprocrustes_packed_f32_serial);
    run_kernel_case("nk_warpingprocrustes_packed_f16_serial", test_warpingprocrustes_packed<f16_t>, serial,
                    nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial,
                    nk_warpingprocrustes_packed_workspace_f16_serial, nk_warpingprocrustes_packed_f16_serial);

#if NUMKONG_TARGET_NEON
    run_kernel_case("nk_alignment_f64_neon", test_alignments<f64_t>, nk_cap_neon_k, nk_alignment_workspace_f64_neon,
                    nk_alignment_f64_neon, nk_warping_f64_neon);
    run_kernel_case("nk_alignment_f32_neon", test_alignments<f32_t>, nk_cap_neon_k, nk_alignment_workspace_f32_neon,
                    nk_alignment_f32_neon, nk_warping_f32_neon);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best(neon)", test_warpingprocrustes_packed<f64_t>, nk_cap_neon_k,
                    cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    capability_best<nk_cap_neon_k, nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best(neon)", test_warpingprocrustes_packed<f32_t>, nk_cap_neon_k,
                    cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    capability_best<nk_cap_neon_k, nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best(neon)", test_warpingprocrustes_packed<f16_t>, nk_cap_neon_k,
                    cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    capability_best<nk_cap_neon_k, nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("nk_superposition_f64_neon", test_superposition<f64_t>, nk_cap_neon_k, nk_superposition_f64_neon);
    run_kernel_case("nk_superposition_f32_neon", test_superposition<f32_t>, nk_cap_neon_k, nk_superposition_f32_neon);
#endif
#if NUMKONG_TARGET_RVV
    run_kernel_case("nk_alignment_f64_rvv", test_alignments<f64_t>, nk_cap_rvv_k, nk_alignment_workspace_f64_rvv,
                    nk_alignment_f64_rvv, nk_warping_f64_rvv);
    run_kernel_case("nk_alignment_f32_rvv", test_alignments<f32_t>, nk_cap_rvv_k, nk_alignment_workspace_f32_rvv,
                    nk_alignment_f32_rvv, nk_warping_f32_rvv);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best(rvv)", test_warpingprocrustes_packed<f64_t>, nk_cap_rvv_k,
                    cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    capability_best<nk_cap_rvv_k, nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best(rvv)", test_warpingprocrustes_packed<f32_t>, nk_cap_rvv_k,
                    cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    capability_best<nk_cap_rvv_k, nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best(rvv)", test_warpingprocrustes_packed<f16_t>, nk_cap_rvv_k,
                    cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    capability_best<nk_cap_rvv_k, nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("nk_superposition_f64_rvv", test_superposition<f64_t>, nk_cap_rvv_k, nk_superposition_f64_rvv);
    run_kernel_case("nk_superposition_f32_rvv", test_superposition<f32_t>, nk_cap_rvv_k, nk_superposition_f32_rvv);
#endif
#if NUMKONG_TARGET_POWERVSX
    run_kernel_case("nk_alignment_f64_powervsx", test_alignments<f64_t>, nk_cap_powervsx_k,
                    nk_alignment_workspace_f64_powervsx, nk_alignment_f64_powervsx, nk_warping_f64_powervsx);
    run_kernel_case("nk_alignment_f32_powervsx", test_alignments<f32_t>, nk_cap_powervsx_k,
                    nk_alignment_workspace_f32_powervsx, nk_alignment_f32_powervsx, nk_warping_f32_powervsx);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best(powervsx)", test_warpingprocrustes_packed<f64_t>,
                    nk_cap_powervsx_k, cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    capability_best<nk_cap_powervsx_k, nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best(powervsx)", test_warpingprocrustes_packed<f32_t>,
                    nk_cap_powervsx_k, cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    capability_best<nk_cap_powervsx_k, nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best(powervsx)", test_warpingprocrustes_packed<f16_t>,
                    nk_cap_powervsx_k, cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    capability_best<nk_cap_powervsx_k, nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("nk_superposition_f64_powervsx", test_superposition<f64_t>, nk_cap_powervsx_k,
                    nk_superposition_f64_powervsx);
    run_kernel_case("nk_superposition_f32_powervsx", test_superposition<f32_t>, nk_cap_powervsx_k,
                    nk_superposition_f32_powervsx);
#endif
#if NUMKONG_TARGET_V128RELAXED
    run_kernel_case("nk_alignment_f64_v128relaxed", test_alignments<f64_t>, nk_cap_v128relaxed_k,
                    nk_alignment_workspace_f64_v128relaxed, nk_alignment_f64_v128relaxed, nk_warping_f64_v128relaxed);
    run_kernel_case("nk_alignment_f32_v128relaxed", test_alignments<f32_t>, nk_cap_v128relaxed_k,
                    nk_alignment_workspace_f32_v128relaxed, nk_alignment_f32_v128relaxed, nk_warping_f32_v128relaxed);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best(v128relaxed)", test_warpingprocrustes_packed<f64_t>,
                    nk_cap_v128relaxed_k, cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    capability_best<nk_cap_v128relaxed_k, nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best(v128relaxed)", test_warpingprocrustes_packed<f32_t>,
                    nk_cap_v128relaxed_k, cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    capability_best<nk_cap_v128relaxed_k, nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best(v128relaxed)", test_warpingprocrustes_packed<f16_t>,
                    nk_cap_v128relaxed_k, cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    capability_best<nk_cap_v128relaxed_k, nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("nk_superposition_f64_v128relaxed", test_superposition<f64_t>, nk_cap_v128relaxed_k,
                    nk_superposition_f64_v128relaxed);
    run_kernel_case("nk_superposition_f32_v128relaxed", test_superposition<f32_t>, nk_cap_v128relaxed_k,
                    nk_superposition_f32_v128relaxed);
#endif
#if NUMKONG_TARGET_HASWELL
    run_kernel_case("nk_alignment_f64_haswell", test_alignments<f64_t>, nk_cap_haswell_k,
                    nk_alignment_workspace_f64_haswell, nk_alignment_f64_haswell, nk_warping_f64_haswell);
    run_kernel_case("nk_alignment_f32_haswell", test_alignments<f32_t>, nk_cap_haswell_k,
                    nk_alignment_workspace_f32_haswell, nk_alignment_f32_haswell, nk_warping_f32_haswell);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best(haswell)", test_warpingprocrustes_packed<f64_t>,
                    nk_cap_haswell_k, cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    capability_best<nk_cap_haswell_k, nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best(haswell)", test_warpingprocrustes_packed<f32_t>,
                    nk_cap_haswell_k, cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    capability_best<nk_cap_haswell_k, nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best(haswell)", test_warpingprocrustes_packed<f16_t>,
                    nk_cap_haswell_k, cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    capability_best<nk_cap_haswell_k, nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("nk_superposition_f64_haswell", test_superposition<f64_t>, nk_cap_haswell_k,
                    nk_superposition_f64_haswell);
    run_kernel_case("nk_superposition_f32_haswell", test_superposition<f32_t>, nk_cap_haswell_k,
                    nk_superposition_f32_haswell);
#endif
#if NUMKONG_TARGET_SKYLAKE
    run_kernel_case("nk_alignment_f64_skylake", test_alignments<f64_t>, nk_cap_skylake_k,
                    nk_alignment_workspace_f64_skylake, nk_alignment_f64_skylake, nk_warping_f64_skylake);
    run_kernel_case("nk_alignment_f32_skylake", test_alignments<f32_t>, nk_cap_skylake_k,
                    nk_alignment_workspace_f32_skylake, nk_alignment_f32_skylake, nk_warping_f32_skylake);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best(skylake)", test_warpingprocrustes_packed<f64_t>,
                    nk_cap_skylake_k, cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    capability_best<nk_cap_skylake_k, nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best(skylake)", test_warpingprocrustes_packed<f32_t>,
                    nk_cap_skylake_k, cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    capability_best<nk_cap_skylake_k, nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best(skylake)", test_warpingprocrustes_packed<f16_t>,
                    nk_cap_skylake_k, cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    capability_best<nk_cap_skylake_k, nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("nk_superposition_f64_skylake", test_superposition<f64_t>, nk_cap_skylake_k,
                    nk_superposition_f64_skylake);
    run_kernel_case("nk_superposition_f32_skylake", test_superposition<f32_t>, nk_cap_skylake_k,
                    nk_superposition_f32_skylake);
#endif
    run_kernel_case("nk_alignment_f64_best", test_alignments<f64_t>, serial, cpu_best<nk_alignment_workspace_f64_best>,
                    cpu_best<nk_alignment_f64_best>, cpu_best<nk_warping_f64_best>);
    run_kernel_case("nk_alignment_f32_best", test_alignments<f32_t>, serial, cpu_best<nk_alignment_workspace_f32_best>,
                    cpu_best<nk_alignment_f32_best>, cpu_best<nk_warping_f32_best>);
    run_kernel_case("nk_superposition_f64_best", test_superposition<f64_t>, serial,
                    cpu_best<nk_superposition_f64_best>);
    run_kernel_case("nk_superposition_f32_best", test_superposition<f32_t>, serial,
                    cpu_best<nk_superposition_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f64_best", test_warpingprocrustes_packed<f64_t>, serial,
                    cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f64_best>,
                    cpu_best<nk_warpingprocrustes_packed_f64_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f32_best", test_warpingprocrustes_packed<f32_t>, serial,
                    cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_best", test_warpingprocrustes_packed<f16_t>, serial,
                    cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_f16_best>);
}

} // namespace ashvardanian::numkong::test
