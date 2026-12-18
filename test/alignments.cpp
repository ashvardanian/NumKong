/**
 *  @file test/alignments.cpp
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignment, warping, superposition and Warping-Procrustes tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <numeric> // `std::iota`

#include "harness.hpp"          // `error_stats_t`, `expect_true`
#include "numkong/alignments.h" // `nk_alignment_workspace_f64_best`
#include "numkong/shapes.h"     // `nk_shapes_pack_size_f64_best`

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

/** Which recurrence @c alignments_reference runs. */
enum class recurrence_t { alignment_k, warping_k };

/** The textbook dynamic program over the full matrix, with cells outside the bands unreachable:
 *  max-plus with free end gaps for an alignment, and anchored min-plus for warping. */
inline long double alignments_reference(nk::matrix_view<long double> matrix, nk::vector_view<nk_u32_t> begins,
                                        nk::vector_view<nk_u32_t> ends, recurrence_t recurrence, long double gap) {
    std::size_t const rows = matrix.extent(0), columns = matrix.extent(1);
    bool const warping = recurrence == recurrence_t::warping_k;
    reference_sum_t const outside(warping ? INFINITY : -INFINITY);
    std::vector<reference_sum_t> values((rows + 1) * (columns + 1), outside);
    nk::matrix_span<reference_sum_t> scores {values.data(), rows + 1, columns + 1};
    if (warping) scores[0, 0] = 0;
    else {
        for (std::size_t row = 0; row <= rows; ++row) scores[row, 0] = 0;
        for (std::size_t column = 0; column <= columns; ++column) scores[0, column] = 0;
    }
    reference_sum_t best = 0;
    for (std::size_t row = 1; row <= rows; ++row)
        for (std::size_t column = 1; column <= columns; ++column) {
            if (begins && (column - 1 < begins[row - 1] || column - 1 >= ends[row - 1])) continue;
            long double const cell = matrix[row - 1, column - 1];
            reference_sum_t const diagonal = scores[row - 1, column - 1], left = scores[row, column - 1];
            reference_sum_t const up = scores[row - 1, column];
            if (warping) scores[row, column] = min_of(min_of(diagonal, left), up) + cell;
            else {
                reference_sum_t const matched = diagonal.high == -INFINITY ? diagonal : diagonal + cell;
                scores[row, column] = max_of(max_of(matched, left + -gap), up + -gap);
                if ((row == rows || column == columns) && best < scores[row, column]) best = scores[row, column];
            }
        }
    return warping ? scores[rows, columns].total() : best.total();
}

/** Gotoh's affine program over the full matrix, as @c nk_alignment_f64_best documents it, with
 *  cells outside the bands unreachable. */
inline long double alignment_affine_reference(nk::matrix_view<long double> matrix, nk::vector_view<nk_u32_t> begins,
                                              nk::vector_view<nk_u32_t> ends, long double gap_open,
                                              long double gap_extend) {
    std::size_t const rows = matrix.extent(0), columns = matrix.extent(1);
    std::vector<reference_sum_t> scores((rows + 1) * (columns + 1), reference_sum_t(-INFINITY));
    std::vector<reference_sum_t> horizontal(scores), vertical(scores);
    nk::matrix_span<reference_sum_t> h {scores.data(), rows + 1, columns + 1};
    nk::matrix_span<reference_sum_t> e {horizontal.data(), rows + 1, columns + 1};
    nk::matrix_span<reference_sum_t> f {vertical.data(), rows + 1, columns + 1};
    for (std::size_t row = 0; row <= rows; ++row) h[row, 0] = 0;
    for (std::size_t column = 0; column <= columns; ++column) h[0, column] = 0;
    reference_sum_t best = 0;
    for (std::size_t row = 1; row <= rows; ++row)
        for (std::size_t column = 1; column <= columns; ++column) {
            if (begins && (column - 1 < begins[row - 1] || column - 1 >= ends[row - 1])) continue;
            e[row, column] = max_of(h[row, column - 1] + -gap_open, e[row, column - 1] + -gap_extend);
            f[row, column] = max_of(h[row - 1, column] + -gap_open, f[row - 1, column] + -gap_extend);
            reference_sum_t const diagonal = h[row - 1, column - 1];
            reference_sum_t const matched = diagonal.high == -INFINITY ? diagonal
                                                                       : diagonal + matrix[row - 1, column - 1];
            h[row, column] = max_of(max_of(matched, e[row, column]), f[row, column]);
            if ((row == rows || column == columns) && best < h[row, column]) best = h[row, column];
        }
    return best.total();
}

/** The cost of the gaps between consecutive matched pairs of a path, by the affine rule. */
inline long double alignment_gaps_cost(nk::vector_view<nk_u32_t> path_rows, nk::vector_view<nk_u32_t> path_columns,
                                       long double gap_open, long double gap_extend) {
    long double cost = 0;
    for (std::size_t index = 1; index < path_rows.size(); ++index)
        for (std::size_t length : {(std::size_t)(path_rows[index] - path_rows[index - 1] - 1),
                                   (std::size_t)(path_columns[index] - path_columns[index - 1] - 1)})
            if (length) cost += gap_open + (long double)(length - 1) * gap_extend;
    return cost;
}

inline void check_alignment_path(error_stats_t &stats, nk::matrix_view<long double> wide,
                                 nk::vector_view<nk_u32_t> path_rows, nk::vector_view<nk_u32_t> path_columns,
                                 long double gap_open, long double gap_extend, nk_f64_t result, long double magnitude) {
    std::size_t const rows = wide.extent(0), columns = wide.extent(1);
    reference_sum_t matches = 0;
    for (std::size_t i = 0; i < path_rows.size(); ++i) {
        if (!stats.expect_true(path_rows[i] < rows && path_columns[i] < columns, "a match left the matrix")) return;
        if (i)
            stats.expect_true(path_rows[i] > path_rows[i - 1] && path_columns[i] > path_columns[i - 1],
                              "matches did not advance on both axes");
        matches = matches + wide[path_rows[i], path_columns[i]];
    }
    long double const gaps = alignment_gaps_cost(path_rows, path_columns, gap_open, gap_extend);
    stats.expect_true(matches.total() - gaps + 1e-9L * (magnitude + 1) >= result,
                      "the matches and their gaps score below the result");
}

inline void check_warping_path(error_stats_t &stats, nk::matrix_view<long double> wide,
                               nk::vector_view<nk_u32_t> path_rows, nk::vector_view<nk_u32_t> path_columns,
                               f64_t result, long double magnitude) {
    std::size_t const rows = wide.extent(0), columns = wide.extent(1), count = path_rows.size();
    stats.expect_true(path_rows[0] == 0 && path_columns[0] == 0 && path_rows[count - 1] == rows - 1 &&
                          path_columns[count - 1] == columns - 1,
                      "warping's path left its anchors");
    reference_sum_t path_sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!stats.expect_true(path_rows[i] < rows && path_columns[i] < columns, "a path left the matrix")) return;
        path_sum = path_sum + wide[path_rows[i], path_columns[i]];
        if (!i) continue;
        std::size_t const row_step = path_rows[i] - path_rows[i - 1];
        std::size_t const column_step = path_columns[i] - path_columns[i - 1];
        stats.expect_true(row_step <= 1 && column_step <= 1 && row_step + column_step,
                          "a path stepped backwards or skipped");
    }
    stats.accumulate(f64_t((nk_f64_t)path_sum.total()), tracked(result, static_cast<double>(magnitude)));
}

/** The magnitude of the cells and gap penalties of one alignment case. */
enum class alignments_scale_t {

    /** Cells within ±1. */
    unit_k,

    /** Cells within ±2⁶⁰⁰. */
    large_k,

    /** Cells within ±1e165. */
    huge_k,
};

inline std::string_view format_as(alignments_scale_t scale) noexcept {
    constexpr std::string_view names[] = {"unit", "2^600", "1e165"};
    return names[static_cast<std::size_t>(scale)];
}

/** One case: a random matrix of up to 24 rows and columns, solved within a band under some gaps. */
struct alignments_case_t {

    /** The band each row is restricted to. */
    alignments_band_t band;

    /** The gap penalties, before scaling. */
    alignments_gaps_t gaps;

    /** The magnitude of cells and penalties. */
    alignments_scale_t scale;
};

/** The row a failed alignment case prints, like "banded, affine, unit". */
inline std::string format_as(alignments_case_t const &test_case) {
    return fmt::format("{}, {}, {}", test_case.band, test_case.gaps, test_case.scale);
}

/** Every band a CPU solves under every gap pair at unit scale, and for types past 2⁶⁰⁰ also at
 *  large ones. */
template <typename scalar_type_>
std::vector<alignments_case_t> alignments_cases() {
    std::vector<alignments_case_t> cases;
    for (alignments_band_t const band :
         {alignments_band_t::full_k, alignments_band_t::banded_k, alignments_band_t::disconnected_k})
        for (alignments_gaps_t const gaps : {alignments_gaps_t::linear_k, alignments_gaps_t::open_only_k,
                                             alignments_gaps_t::wide_affine_k, alignments_gaps_t::affine_k}) {
            cases.push_back({band, gaps, alignments_scale_t::unit_k});
            if (scalar_type_::max_exponent() <= 600) continue;
            cases.push_back({band, gaps, alignments_scale_t::large_k});
            cases.push_back({band, gaps, alignments_scale_t::huge_k});
        }
    return cases;
}

/** Alignment and warping of one random matrix against the long double program. */
template <typename scalar_type_>
void check_alignments_case(error_stats_t &stats, alignments_workspace_kernel_t workspace_kernel,
                           alignment_kernel_t<typename scalar_type_::raw_t> alignment,
                           warping_kernel_t<typename scalar_type_::raw_t> warping, split_mix_generator_t &generator,
                           alignments_case_t const &test_case) {
    using raw_t = typename scalar_type_::raw_t;
    using reference_t = reference_for<scalar_type_>;
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    std::size_t const largest = 24;
    nk_workspace_t record;
    if (!stats.expect_status(workspace_kernel(largest, largest, &record, nullptr))) return;
    auto workspace = make_vector<nk::byte_t>(record.fastest_bytes);
    std::vector<raw_t> matrix(largest * largest);
    std::vector<long double> wide_storage(largest * largest);
    std::vector<nk_u32_t> begins(largest), ends(largest), path_rows(2 * largest), path_columns(2 * largest);
    bool const banded = test_case.band == alignments_band_t::banded_k;
    bool const disconnected = test_case.band == alignments_band_t::disconnected_k;
    std::size_t const rows = disconnected ? 3 + generator() % (largest - 2) : 1 + generator() % largest;
    std::size_t const columns = 1 + generator() % largest;
    nk::matrix_span<long double> wide {wide_storage.data(), rows, columns};
    nk_f64_t const scales[3] = {1, 0x1p600, 1e165};
    nk_f64_t const scale = scales[static_cast<std::size_t>(test_case.scale)];
    nk_f64_t const gap_open = alignments_gap_open(test_case.gaps) * scale;
    nk_f64_t const gap_extend = alignments_gap_extend(test_case.gaps) * scale;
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
    std::size_t const band_rows = banded || disconnected ? rows : 0;
    nk::vector_view<nk_u32_t> const starts {band_rows ? begins.data() : nullptr, band_rows};
    nk::vector_view<nk_u32_t> const stops {band_rows ? ends.data() : nullptr, band_rows};
    stats.error_bound = nk_alignments_error_bound(scalar_type_::dtype(), rows, columns);
    nk_size_t count = 0;
    nk_f64_t result = 0;
    long double const score = alignment_affine_reference(wide, starts, stops, gap_open, gap_extend);
    if (gap_open == gap_extend)
        stats.expect_true(score == alignments_reference(wide, starts, stops, recurrence_t::alignment_k, gap_open),
                          "an affine gap with equal penalties left the linear one");
    if (!stats.expect_status(alignment(matrix.data(), rows, columns, columns * sizeof(raw_t), starts.data(),
                                       stops.data(), gap_open, gap_extend, path_rows.data(), path_columns.data(),
                                       rows + columns, &count, &result, workspace.data(), workspace.size_bytes(),
                                       nullptr)))
        return;
    stats.accumulate(f64_t(result),
                     tracked<reference_t>(reference_t(static_cast<double>(score)), static_cast<double>(magnitude)));
    if (!stats.expect_true(count <= rows + columns, "alignment exceeded the path capacity")) return;
    check_alignment_path(stats, wide, {path_rows.data(), count}, {path_columns.data(), count}, gap_open, gap_extend,
                         result, magnitude);

    // Warping uses non-negative costs from the same cells.
    for (std::size_t cell = 0; cell < wide.numel(); ++cell)
        matrix[cell] = (raw_t)std::fabs((nk_f64_t)matrix[cell]), wide[cell] = std::fabs(wide[cell]);
    long double const cost = alignments_reference(wide, starts, stops, recurrence_t::warping_k, 0);
    count = 0;
    result = 0;
    if (!stats.expect_status(warping(matrix.data(), rows, columns, columns * sizeof(raw_t), starts.data(), stops.data(),
                                     path_rows.data(), path_columns.data(), rows + columns, &count, &result,
                                     workspace.data(), workspace.size_bytes(), nullptr)))
        return;
    stats.accumulate(f64_t(result),
                     tracked<reference_t>(reference_t(static_cast<double>(cost)), static_cast<double>(magnitude)));
    stats.expect_true(std::isinf((nk_f64_t)cost) == (count == 0), "warping's path broke its band");
    if (!count) return;
    if (!stats.expect_true(count <= rows + columns, "warping exceeded the path capacity")) return;
    check_warping_path(stats, wide, {path_rows.data(), count}, {path_columns.data(), count}, f64_t(result), magnitude);
}

/** The refusals, empty sides, NaN, infinite and subnormal cells of alignment and warping, once. */
template <typename scalar_type_>
void check_alignments_contracts(error_stats_t &stats, alignments_workspace_kernel_t workspace_kernel,
                                alignment_kernel_t<typename scalar_type_::raw_t> alignment,
                                warping_kernel_t<typename scalar_type_::raw_t> warping) {
    using raw_t = typename scalar_type_::raw_t;
    std::size_t const largest = 24;
    nk_workspace_t record;
    if (!stats.expect_status(workspace_kernel(largest, largest, &record, nullptr))) return;
    auto workspace = make_vector<nk::byte_t>(record.fastest_bytes);
    std::vector<nk_u32_t> path_rows(2 * largest), path_columns(2 * largest);
    nk_f64_t const gap = 0.375;
    nk_size_t count = 7;
    nk_f64_t result = 0;
    raw_t specials[4] = {1, 2, 3, 4};
    // A short path, or a band past the columns, is refused before anything runs
    stats.expect_true(
        warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(), path_columns.data(), 3, &count,
                &result, workspace.data(), workspace.size_bytes(), nullptr) == nk_unexpected_dimensions_k,
        "a short path was accepted");
    nk_u32_t const wide_begins[2] = {0, 0}, wide_ends[2] = {2, 3};
    stats.expect_true(alignment(specials, 2, 2, 2 * sizeof(raw_t), wide_begins, wide_ends, gap, gap, path_rows.data(),
                                path_columns.data(), 4, &count, &result, workspace.data(), workspace.size_bytes(),
                                nullptr) == nk_unexpected_dimensions_k,
                      "a band past the columns was accepted");
    stats.expect_true(
        warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(), path_columns.data(), 4, &count,
                &result, workspace.data(), 0, nullptr) == nk_unexpected_dimensions_k,
        "a short workspace was accepted");
    // Empty sides: warping is infinite and an alignment scores zero, both without a path
    stats.expect_status(warping(specials, 0, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, workspace.data(), workspace.size_bytes(),
                                nullptr));
    stats.expect_true(result == INFINITY && count == 0, "an empty warping was finite");
    stats.expect_status(alignment(specials, 2, 0, 0, nullptr, nullptr, gap, gap, path_rows.data(), path_columns.data(),
                                  4, &count, &result, workspace.data(), workspace.size_bytes(), nullptr));
    stats.expect_true(result == 0 && count == 0, "an empty alignment scored");
    // NaN wins over every case, an infinite cost stays infinite, and subnormals keep their sums
    specials[3] = (raw_t)NAN;
    stats.expect_status(alignment(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, gap, gap, path_rows.data(),
                                  path_columns.data(), 4, &count, &result, workspace.data(), workspace.size_bytes(),
                                  nullptr));
    stats.expect_true(std::isnan(result) && count == 0, "a NaN cell gave an alignment score");
    stats.expect_status(warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, workspace.data(), workspace.size_bytes(),
                                nullptr));
    stats.expect_true(std::isnan(result) && count == 0, "a NaN cell gave a warping cost");
    specials[3] = (raw_t)INFINITY;
    stats.expect_status(warping(specials, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, workspace.data(), workspace.size_bytes(),
                                nullptr));
    stats.expect_true(result == INFINITY && count == 0, "an infinite last cost gave a finite warp");
    raw_t const tiny = std::numeric_limits<raw_t>::denorm_min();
    raw_t const subnormals[4] = {tiny, 0, 0, tiny};
    stats.expect_status(warping(subnormals, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.data(),
                                path_columns.data(), 4, &count, &result, workspace.data(), workspace.size_bytes(),
                                nullptr));
    stats.expect_true(result == 2 * (nk_f64_t)tiny && count == 2, "subnormal costs lost their sum");
}

/** The magnitude of the points and shift of one superposition case. */
enum class superposition_scale_t {

    /** Points within a few units. */
    unit_k,

    /** Points and shift within a few 2⁶⁰⁰. */
    large_k,
};

/** How many point pairs one superposition case fits. */
enum class superposition_pairs_t {

    /** Every point of the chain. */
    all_k,

    /** The first three, the fewest that fix a rotation. */
    three_k,
};

inline std::string_view format_as(superposition_scale_t scale) noexcept {
    return scale == superposition_scale_t::unit_k ? "unit" : "2^600";
}

inline std::string_view format_as(superposition_pairs_t pairs) noexcept {
    return pairs == superposition_pairs_t::all_k ? "all pairs" : "three pairs";
}

/** One case: a random chain of 32 points, moved by a random rotation and shift, then refitted. */
struct superposition_case_t {

    /** The magnitude of the points and shift. */
    superposition_scale_t scale;

    /** How many point pairs the fit reads. */
    superposition_pairs_t pairs;
};

/** The row a failed superposition case prints, like "unit, all pairs". */
inline std::string format_as(superposition_case_t const &test_case) {
    return fmt::format("{}, {}", test_case.scale, test_case.pairs);
}

/** Both pair counts at unit scale, and for types past 2⁶⁰⁰ also at the large one. */
template <typename scalar_type_>
std::vector<superposition_case_t> superposition_cases() {
    std::vector<superposition_case_t> cases {{superposition_scale_t::unit_k, superposition_pairs_t::all_k},
                                             {superposition_scale_t::unit_k, superposition_pairs_t::three_k}};
    if (scalar_type_::max_exponent() > 600) {
        cases.push_back({superposition_scale_t::large_k, superposition_pairs_t::all_k});
        cases.push_back({superposition_scale_t::large_k, superposition_pairs_t::three_k});
    }
    return cases;
}

/** Fits a random proper rotation and shift of one random chain. */
template <typename scalar_type_>
void check_superposition_case(error_stats_t &stats, superposition_kernel_t<typename scalar_type_::raw_t> superposition,
                              split_mix_generator_t &generator, superposition_case_t const &test_case) {
    using raw_t = typename scalar_type_::raw_t;
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::size_t const points = 32;
    std::vector<raw_t> first(points * 3), second(points * 3);
    nk::matrix_span<raw_t> a {first.data(), points, 3}, b {second.data(), points, 3};
    std::vector<nk_u32_t> order(points);
    std::iota(order.begin(), order.end(), 0u);
    nk_f64_t rotation[9], translation[3], rmsd;
    nk_f64_t quaternion[4], norm = 0;
    for (nk_f64_t &value : quaternion) value = normal(generator), norm += value * value;
    for (nk_f64_t &value : quaternion) value /= std::sqrt(norm);
    nk_f64_t const w = quaternion[0], x = quaternion[1], y = quaternion[2], z = quaternion[3];
    nk_f64_t const entries[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
                                 2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                                 2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
    nk::matrix_view<nk_f64_t> const expected {entries, 3, 3};
    nk_f64_t const scale = test_case.scale == superposition_scale_t::large_k ? 0x1p600 : 1;
    nk_f64_t shift[3];
    for (nk_f64_t &value : shift) value = normal(generator) * 4 * scale;
    std::size_t const pairs = test_case.pairs == superposition_pairs_t::three_k ? 3 : points;
    for (std::size_t point = 0; point != points; ++point)
        for (std::size_t axis = 0; axis != 3; ++axis) a[point, axis] = (raw_t)(normal(generator) * scale);
    // Three pairs fix the rotation only through a triangle far from collinear, which a draw is not
    if (pairs == 3)
        for (std::size_t point = 0; point != 3; ++point)
            for (std::size_t axis = 0; axis != 3; ++axis)
                a[point, axis] = (raw_t)((point == axis ? 2 : 0) * scale + normal(generator) * scale / 16);
    for (std::size_t point = 0; point != points; ++point)
        for (std::size_t axis = 0; axis != 3; ++axis)
            b[point, axis] = (raw_t)(expected[axis, 0] * (nk_f64_t)a[point, 0] +
                                     expected[axis, 1] * (nk_f64_t)a[point, 1] +
                                     expected[axis, 2] * (nk_f64_t)a[point, 2] + shift[axis]);
    stats.expect_status(superposition(a.data(), points, b.data(), points, order.data(), order.data(), pairs, rotation,
                                      translation, &rmsd, nullptr));
    // Inputs rounded into their type move the fit by about their own precision
    nk_f64_t const input_unit = 16 * half_ulp<scalar_type_>(1.0);
    nk_f64_t const entry_bound = nk_superposition_error_bound(scalar_type_::dtype(), pairs).magnitude + 64 * input_unit;
    for (std::size_t cell = 0; cell != 9; ++cell)
        stats.accumulate_bounded(f64_t(rotation[cell]), expected[cell], entry_bound);
    for (std::size_t axis = 0; axis != 3; ++axis)
        stats.accumulate_bounded(f64_t(translation[axis]), shift[axis], entry_bound * 64 * scale);
    stats.accumulate_bounded(f64_t(rmsd), 0.0, entry_bound * 16 * scale);
}

/** The pair index, identity and NaN or infinite point contracts of superposition, once. */
template <typename scalar_type_>
void check_superposition_contracts(error_stats_t &stats,
                                   superposition_kernel_t<typename scalar_type_::raw_t> superposition,
                                   split_mix_generator_t &generator) {
    using raw_t = typename scalar_type_::raw_t;
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::size_t const points = 32;
    std::vector<raw_t> first(points * 3), second(points * 3);
    nk::matrix_span<raw_t> a {first.data(), points, 3}, b {second.data(), points, 3};
    std::vector<nk_u32_t> order(points);
    std::iota(order.begin(), order.end(), 0u);
    nk_f64_t rotation[9], translation[3], rmsd;
    for (std::size_t cell = 0; cell != points * 3; ++cell) first[cell] = second[cell] = (raw_t)normal(generator);
    stats.expect_true(superposition(a.data(), points, b.data(), points - 1, order.data(), order.data(), points,
                                    rotation, translation, &rmsd, nullptr) == nk_unexpected_dimensions_k,
                      "a pair index past its count was accepted");
    stats.expect_status(
        superposition(a.data(), points, b.data(), points, nullptr, nullptr, 0, rotation, translation, &rmsd, nullptr));
    stats.accumulate_bounded(f64_t(rotation[0]), 1.0, 0.0);
    stats.accumulate_bounded(f64_t(rotation[1]), 0.0, 0.0);
    stats.accumulate_bounded(f64_t(rotation[4]), 1.0, 0.0);
    stats.accumulate_bounded(f64_t(translation[0]), 0.0, 0.0);
    stats.accumulate_bounded(f64_t(rmsd), 0.0, 0.0);
    a[1, 1] = (raw_t)NAN;
    stats.expect_status(superposition(a.data(), points, b.data(), points, order.data(), order.data(), 2, rotation,
                                      translation, &rmsd, nullptr));
    stats.expect_true(std::isnan(rotation[0]) && std::isnan(translation[2]) && std::isnan(rmsd),
                      "a NaN point gave a number");
    a[1, 1] = (raw_t)INFINITY;
    stats.expect_status(superposition(a.data(), points, b.data(), points, order.data(), order.data(), points, rotation,
                                      translation, &rmsd, nullptr));
    stats.expect_true(std::isnan(rmsd), "an infinite point gave a number");
}

/** Alignment and warping against the long double program over random, banded, disconnected, NaN,
 *  empty, short-path and ±2⁶⁰⁰ matrices. */
template <typename scalar_type_>
error_stats_t test_alignments(alignments_workspace_kernel_t workspace_kernel,
                              alignment_kernel_t<typename scalar_type_::raw_t> alignment,
                              warping_kernel_t<typename scalar_type_::raw_t> warping) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<alignments_case_t> const cases = alignments_cases<scalar_type_>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        alignments_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_alignments_case<scalar_type_>(stats, workspace_kernel, alignment, warping, generator, test_case);
    }
    stats.row.clear();
    check_alignments_contracts<scalar_type_>(stats, workspace_kernel, alignment, warping);
    return stats;
}

/** Superposition recovers a random proper rotation and translation of its own chain, at unit and
 *  ±2⁶⁰⁰ scales, and keeps the NaN, identity and index contracts. */
template <typename scalar_type_>
error_stats_t test_superposition(superposition_kernel_t<typename scalar_type_::raw_t> superposition) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<superposition_case_t> const cases = superposition_cases<scalar_type_>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        superposition_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_superposition_case<scalar_type_>(stats, superposition, generator, test_case);
    }
    stats.row.clear();
    check_superposition_contracts<scalar_type_>(stats, superposition, generator);
    return stats;
}

/** Warping-Procrustes is zero between rigid copies of a chain, symmetric, NaN for a NaN pack,
 *  zero or infinite for empty chains, and refuses short workspaces and oversized packs. */
template <typename scalar_type_>
error_stats_t test_warpingprocrustes_packed(
    shapes_pack_size_kernel_t pack_size, shapes_pack_kernel_t<typename scalar_type_::raw_t> pack,
    alignments_workspace_kernel_t workspace_kernel,
    warpingprocrustes_kernel_t<typename scalar_type_::shapes_distance_t::raw_t> warpingprocrustes) {
    using result_type_ = typename scalar_type_::shapes_distance_t::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<nk_f64_t> angle(0, 6.283185307179586), noise(-0.5, 0.5);
    std::size_t const counts[4] = {24, 24, 17, 0};
    std::size_t const chains = 4, largest = 24;
    nk_size_t pack_bytes = 0;
    if (!stats.expect_status(pack_size(largest, &pack_bytes))) return stats;
    pack_bytes = nk::divide_round_up(pack_bytes, nk_default_alignment_k) * nk_default_alignment_k;
    auto packs_memory = make_vector<nk::byte_t>(chains * pack_bytes);
    std::vector<scalar_type_> point_values(largest * 3);
    std::vector<nk_f64_t> curve_values(largest * 3);
    nk::matrix_span<scalar_type_> points {point_values.data(), largest, 3};
    nk::matrix_span<nk_f64_t> curve {curve_values.data(), largest, 3};
    for (std::size_t index = 0; index != largest; ++index)
        curve[index, 0] = (nk_f64_t)index, curve[index, 1] = 3 * std::sin(index * 0.5) + noise(generator),
                     curve[index, 2] = 2 * std::cos(index * 0.3) + noise(generator);
    void const *packs[chains];
    nk_f64_t const turn = angle(generator), cosine = std::cos(turn), sine = std::sin(turn);
    for (std::size_t chain = 0; chain != chains; ++chain) {
        for (std::size_t index = 0; index != counts[chain]; ++index) {
            auto const point = curve.row(index);
            bool const rotate = chain == 1;
            points[index, 0] = narrow<scalar_type_>(rotate ? cosine * point[0] - sine * point[1] + 5 : point[0]);
            points[index, 1] = narrow<scalar_type_>(rotate ? sine * point[0] + cosine * point[1] - 1 : point[1]);
            points[index, 2] = narrow<scalar_type_>(rotate ? point[2] + 2 : point[2]);
        }
        packs[chain] = packs_memory.data() + chain * pack_bytes;
        stats.expect_status(pack(points.raw_values_data(), counts[chain], (void *)packs[chain], nullptr));
    }
    nk_workspace_t record;
    if (!stats.expect_status(workspace_kernel(largest, largest, &record, nullptr))) return stats;
    auto workspace = make_vector<nk::byte_t>(record.fastest_bytes);
    result_type_ scores[chains * chains];
    nk_f32_t turns[chains * chains * 9];
    nk::matrix_view<result_type_> const results {scores, chains, chains};
    nk::tensor_view<nk_f32_t, 3> const rotations {turns, {chains, chains, 9}};
    stats.expect_status(warpingprocrustes(packs, chains, packs, chains, largest, largest, scores,
                                          chains * sizeof(result_type_), turns, workspace.data(),
                                          workspace.size_bytes(), nullptr));
    nk_f64_t const spread = 24;
    nk_f64_t const bound = std::sqrt(nk_warpingprocrustes_error_bound(scalar_type_::dtype(), 2 * largest).magnitude) *
                           spread;
    stats.accumulate_bounded(f64_t((nk_f64_t)results[0, 1]), 0.0, bound);
    stats.accumulate_bounded(f64_t((nk_f64_t)results[1, 0]), 0.0, bound);
    stats.accumulate_bounded(f64_t((nk_f64_t)results[0, 0]), 0.0, bound);
    for (std::size_t row = 0; row != chains; ++row)
        for (std::size_t column = 0; column != chains; ++column)
            stats.accumulate_bounded(f64_t((nk_f64_t)results[row, column]), (nk_f64_t)results[column, row], bound);
    stats.accumulate_bounded(f64_t((nk_f64_t)results[3, 3]), 0.0, 0.0);
    stats.expect_true(std::isinf((nk_f64_t)results[2, 3]), "empty chains broke their infinity");
    stats.expect_true(results[0, 2] > 0, "different chains scored zero");
    // The rotation of chain 1 onto chain 0 undoes the turn about z
    // Rotations come out in f32 for every input type
    nk_f64_t const rotation_bound = nk::max_of<nk_f64_t>(bound / spread, nk_accumulation_error_bound(nk_f32_k));
    stats.accumulate_bounded(f64_t(rotations[0, 1, 0]), cosine, rotation_bound);
    stats.accumulate_bounded(f64_t(rotations[0, 1, 1]), sine, rotation_bound);
    stats.expect_true(
        warpingprocrustes(packs, chains, packs, chains, largest, largest, scores, chains * sizeof(result_type_), turns,
                          workspace.data(), workspace.size_bytes() - 1, nullptr) == nk_unexpected_dimensions_k,
        "a short workspace was accepted");
    stats.expect_true(
        warpingprocrustes(packs, chains, packs, chains, 16, largest, scores, chains * sizeof(result_type_), turns,
                          workspace.data(), workspace.size_bytes(), nullptr) == nk_unexpected_dimensions_k,
        "a pack above its side's largest was accepted");
    points[1, 2] = narrow<scalar_type_>(NAN);
    stats.expect_status(pack(points.raw_values_data(), counts[2], (void *)packs[2], nullptr));
    stats.expect_status(warpingprocrustes(packs, chains, packs, chains, largest, largest, scores,
                                          chains * sizeof(result_type_), turns, workspace.data(),
                                          workspace.size_bytes(), nullptr));
    stats.expect_true(std::isnan((nk_f64_t)results[0, 2]) && std::isnan(rotations[0, 2, 0]),
                      "a NaN chain gave a number");
    return stats;
}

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
