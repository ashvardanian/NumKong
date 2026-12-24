/**
 *  @file test/cross_device.hpp
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Shared dispatch checks for CUDA, ROCm, and Metal backends.
 */
#pragma once
#ifndef NUMKONG_TEST_CROSS_DEVICE_HPP
#define NUMKONG_TEST_CROSS_DEVICE_HPP

#include <functional> // `std::ref`
#include <latch>      // `std::latch`
#include <span>       // `std::span`
#include <thread>     // `std::thread`

#include "backend_device.hpp"     // `device_backend`
#include "cross.hpp"              // `test_dots_packed`, `attention_weights_t`
#include "numkong/alignments.hpp" // `nk::alignment`, `nk::warping`, `nk::superposition`
#include "numkong/shapes.hpp"     // `nk::shapes_pack`, `nk::warpingprocrustes_packed`
#include "shapes.hpp"             // `shapes_nearest_reference`, `shapes_storage_bound`

#if NUMKONG_ARCH_CUDA_
#include <cuda_runtime_api.h> // `cudaDeviceGetAttribute`
#endif
#if NUMKONG_ARCH_ROCM_
#include <hip/hip_runtime_api.h> // `hipDeviceGetAttribute`
#endif

namespace ashvardanian::numkong::test {

/** The routine one device alignment case runs. */
enum class alignments_device_routine_t {

    /** Alignment under affine gaps, over cells within ±1. */
    alignment_k,

    /** Warping over non-negative costs, which takes no gaps. */
    warping_k,
};

inline std::string_view format_as(alignments_device_routine_t routine) noexcept {
    return routine == alignments_device_routine_t::alignment_k ? "alignment" : "warping";
}

/** One case: a random matrix of up to 96 rows and columns, run through one routine in a band. */
struct alignments_device_case_t {

    /** Alignment or warping. */
    alignments_device_routine_t routine;

    /** The band each row is restricted to. */
    alignments_band_t band;

    /** The gap penalties, which warping ignores. */
    alignments_gaps_t gaps = alignments_gaps_t::open_only_k;
};

/** The row a failed device alignment case prints, like "alignment, banded, affine". */
inline std::string format_as(alignments_device_case_t const &test_case) {
    std::string row = fmt::format("{}, {}", test_case.routine, test_case.band);
    if (test_case.routine == alignments_device_routine_t::alignment_k)
        fmt::format_to(std::back_inserter(row), ", {}", test_case.gaps);
    return row;
}

/** Warping under every band, and alignment under every band and gap pair. */
inline std::vector<alignments_device_case_t> alignments_device_cases() {
    std::vector<alignments_device_case_t> cases;
    for (alignments_band_t const band : {alignments_band_t::full_k, alignments_band_t::banded_k,
                                         alignments_band_t::disconnected_k, alignments_band_t::invalid_k}) {
        cases.push_back({alignments_device_routine_t::warping_k, band});
        for (alignments_gaps_t const gaps : {alignments_gaps_t::linear_k, alignments_gaps_t::open_only_k,
                                             alignments_gaps_t::wide_affine_k, alignments_gaps_t::affine_k})
            cases.push_back({alignments_device_routine_t::alignment_k, band, gaps});
    }
    return cases;
}

/** The @p count clouds of @p points each that @p coordinates holds back to back. */
template <typename scalar_type_>
std::vector<std::span<scalar_type_ const>> back_to_back_clouds(nk::vector<scalar_type_> const &coordinates,
                                                               std::size_t count, std::size_t points) {
    nk::matrix_view<scalar_type_> const values {coordinates.data(), count, points * 3};
    std::vector<std::span<scalar_type_ const>> clouds(count);
    for (std::size_t index = 0; index != count; ++index) clouds[index] = {values.row(index).data(), points * 3};
    return clouds;
}

/** The offsets of @p count clouds of @p points each, held back to back. */
inline std::vector<std::uint32_t> back_to_back_offsets(std::size_t count, std::size_t points) {
    std::vector<std::uint32_t> offsets(count + 1);
    for (std::size_t index = 0; index <= count; ++index) offsets[index] = static_cast<std::uint32_t>(index * points);
    return offsets;
}

/** Packs one cloud on the host through the default capabilities, as @c tier_clouds::make
 *  calls it: the packer of every device scenario that names no other. */
template <typename scalar_type_>
nk_status_t host_pack(typename scalar_type_::raw_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
    return static_cast<nk_status_t>(host_kernel<typename scalar_type_::shapes_pack_kernel_t, scalar_type_>(
        nk_kernel_shapes_pack_k)(points, count, packed, nullptr));
}

#if NUMKONG_ARCH_CUDA_

/** Packs one cloud with the CUDA warp pack on one warp, as @c host_pack does on the host, defined
 *  in @c test/shapes_cuda.cu . */
nk_status_t warp_pack_f16_cuda(nk_f16_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept;
nk_status_t warp_pack_f32_cuda(nk_f32_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept;
#endif // NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_ROCM_

/** Packs one cloud with the ROCm warp pack on one wavefront, as @c host_pack does on the host,
 *  defined in @c test/shapes_cuda.cu . */
nk_status_t warp_pack_f16_rocm(nk_f16_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept;
nk_status_t warp_pack_f32_rocm(nk_f32_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept;
#endif // NUMKONG_ARCH_ROCM_

/** Packs @p clouds into @p backend memory through @p pack_ , one call per cloud. */
template <typename scalar_type_, auto pack_, typename backend_type_>
nk::expected<tier_clouds<scalar_type_, typename backend_type_::template allocator<nk::byte_t>>> device_packs(
    backend_type_ const &backend, std::vector<std::span<scalar_type_ const>> const &clouds) {
    auto const pack_size = [](nk_size_t points, nk_workspace_t *workspace) noexcept {
        auto const [size, status] = nk::shapes_pack_size<scalar_type_>(points);
        nk_workspace_fill_device_(workspace, size, size, 0);
        return static_cast<nk_status_t>(status);
    };
    return tier_clouds<scalar_type_, typename backend_type_::template allocator<nk::byte_t>>::make(
        clouds, allocator_of<nk::byte_t>(backend), pack_size, pack_);
}

template <typename scalar_type_, typename backend_type_>
auto host_packed_clouds(backend_type_ const &backend, nk::matrix_view<scalar_type_> points,
                        std::span<std::uint32_t const> offsets, error_stats_t &stats) {
    using allocator_t = typename backend_type_::template allocator<nk::byte_t>;
    nk::shapes_packed_matrix<scalar_type_, allocator_t> packs(allocator_of<nk::byte_t>(backend));
    stats.expect_status(nk::shapes_pack(points, offsets, packs));
    return packs;
}

/** @p count random clouds of @p scalar_type_ of @p points each, kept in @p coordinates and packed
 *  on the host into @p backend memory. */
template <typename scalar_type_, typename backend_type_>
auto device_random_packed(backend_type_ const &backend, split_mix_generator_t &generator, std::size_t count,
                          std::size_t points, nk::vector<scalar_type_> &coordinates, error_stats_t &stats) {
    coordinates = make_vector<scalar_type_>(count * points * 3);
    fill_random(generator, coordinates);
    return host_packed_clouds<scalar_type_>(backend, {coordinates.data(), count * points, 3},
                                            back_to_back_offsets(count, points), stats);
}

/** Six random clouds of @p points each, kept in @p coordinates: two in range, two moved near the
 *  type's range by @ref range_power , one with a NaN coordinate and one with an infinite one. Rows
 *  take the even ones and columns the odd ones, so each kind meets every mix of them. */
template <typename scalar_type_>
std::vector<std::span<scalar_type_ const>> special_clouds(split_mix_generator_t &generator, std::size_t points,
                                                          nk::vector<scalar_type_> &coordinates) {
    coordinates = make_vector<scalar_type_>(6 * points * 3);
    fill_random(generator, coordinates);
    nk_f64_t const power = range_power<scalar_type_>({&coordinates});
    nk::tensor_span<scalar_type_, 3> const clouds {coordinates.data(), {6, points, 3}};
    for (std::size_t cloud : {2, 3})
        for (std::size_t point = 0; point != points; ++point)
            for (std::size_t axis = 0; axis != 3; ++axis) {
                auto &value = clouds.operator[](cloud, point, axis);
                value = narrow<scalar_type_>(to_double(value) * power);
            }
    clouds.operator[](4, 0, 1) = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::quiet_NaN());
    clouds.operator[](5, 0, 2) = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::infinity());
    return back_to_back_clouds(coordinates, 6, points);
}

/** Superposed RMSD on the device against the serial kernel on the same packs, within twice the fold
 *  the matrix units sum in their own order, n × ε × spread² through the square root, then against
 *  the reference in the scalar's reference type on the raw clouds, within that fold plus the
 *  displacement both clouds' packing allows. */
template <typename scalar_type_, typename backend_type_, auto pack_ = host_pack<scalar_type_>, typename kernel_type_>
error_stats_t test_rmsds_packed(kernel_type_ kernel) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_type_>;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const points = test_run.settings.shape_points, rows = 37, columns = 45;
    nk::vector<scalar_type_> row_coordinates, column_coordinates;
    auto const row_packs = device_random_packed<scalar_type_>(backend, generator, rows, points, row_coordinates, stats);
    auto const column_packs = device_random_packed<scalar_type_>(backend, generator, columns, points,
                                                                 column_coordinates, stats);
    auto results = make_vector<distance_t>(backend, rows * columns);
    backend.call(kernel, row_packs.data(), rows, column_packs.data(), columns, points, points,
                 results.raw_values_data(), columns * sizeof(raw_distance_t));
    if (!stats.expect_status(backend.synchronize())) return stats;
    std::vector<std::span<scalar_type_ const>> const row_clouds = back_to_back_clouds(row_coordinates, rows, points);
    std::vector<std::span<scalar_type_ const>> const column_clouds = back_to_back_clouds(column_coordinates, columns,
                                                                                         points);
    std::vector<shapes_reference_cloud_<reference_t>> const row_references = shapes_pack_references_<scalar_type_>(
        row_clouds);
    std::vector<shapes_reference_cloud_<reference_t>> const column_references = shapes_pack_references_<scalar_type_>(
        column_clouds);
    std::vector<reference_t> expected(rows * columns);
    stats.expect_status(
        shapes_rmsds_reference<scalar_type_>(row_references, column_references, {expected.data(), rows, columns}));
    auto const spread = [](shapes_reference_cloud_<reference_t> const &cloud) {
        return std::sqrt(to_double(cloud.spreads[0] + cloud.spreads[1] + cloud.spreads[2]));
    };
    nk::matrix_view<distance_t> const distances {results.data(), rows, columns};
    nk::matrix_view<reference_t> const references {expected.data(), rows, columns};
    for (std::size_t row = 0; row != rows; ++row)
        for (std::size_t column = 0; column != columns; ++column) {
            nk_f64_t const reach = spread(row_references[row]) + spread(column_references[column]);
            nk_f64_t const reference = to_double(references.operator[](row, column));
            nk_f64_t const squares = points * nk_accumulation_error_bound(distance_t::dtype()) * reach * reach;
            nk_f64_t const fold = reference > 0 ? nk::min_of(std::sqrt(squares), squares / reference)
                                                : std::sqrt(squares);
            nk_f64_t const displacement =
                shapes_storage_bound<scalar_type_, nk_kernel_rmsds_packed_k>(row_references[row]) +
                shapes_storage_bound<scalar_type_, nk_kernel_rmsds_packed_k>(column_references[column]);
            distance_t const actual = distances.operator[](row, column);
            stats.accumulate_bounded(actual, references.operator[](row, column), fold + displacement);
        }

    // A NaN or infinite coordinate makes every RMSD it touches NaN, and frames near the type's
    // range score within the bound, against each other and against frames in range
    nk::vector<scalar_type_> special_coordinates, reference_coordinates;
    std::vector<std::span<scalar_type_ const>> const special = special_clouds(generator, points, special_coordinates);
    // Clouds 0 and 1 rise by the scale that keeps near-range clouds 2 and 3 finite in the reference
    nk_f64_t const reference_scale = shapes_reference_scale<scalar_type_>(shapes_rmsds_reference_degree_k, points,
                                                                          {special[2], special[3]});
    for (std::size_t i = 0; i != 2 * points * 3; ++i)
        special_coordinates[i] = narrow<scalar_type_>(to_double(special_coordinates[i]) * reference_scale);
    scaled_cloud(special_coordinates, 1 / reference_scale, reference_coordinates);
    std::vector<std::span<scalar_type_ const>> const reference_clouds = back_to_back_clouds(reference_coordinates, 6,
                                                                                            points);
    std::vector<std::span<scalar_type_ const>> const special_rows = {special[0], special[2], special[4]};
    std::vector<std::span<scalar_type_ const>> const special_columns = {special[1], special[3], special[5]};
    auto const [special_row_packs, special_row_status] = device_packs<scalar_type_, pack_>(backend, special_rows);
    auto const [special_column_packs, special_column_status] = device_packs<scalar_type_, pack_>(backend,
                                                                                                 special_columns);
    stats.expect_status(special_row_status), stats.expect_status(special_column_status);
    backend.call(kernel, special_row_packs.data(), 3, special_column_packs.data(), 3, points, points,
                 results.raw_values_data(), 3 * sizeof(raw_distance_t));
    if (!stats.expect_status(backend.synchronize())) return stats;
    std::vector<std::span<scalar_type_ const>> const finite_rows = {reference_clouds[0], reference_clouds[2]};
    std::vector<std::span<scalar_type_ const>> const finite_columns = {reference_clouds[1], reference_clouds[3]};
    std::vector<shapes_reference_cloud_<reference_t>> const special_row_references =
        shapes_pack_references_<scalar_type_>(finite_rows);
    std::vector<shapes_reference_cloud_<reference_t>> const special_column_references =
        shapes_pack_references_<scalar_type_>(finite_columns);
    stats.expect_status(shapes_rmsds_reference<scalar_type_>(special_row_references, special_column_references,
                                                             {expected.data(), 2, 2}));
    nk::matrix_view<distance_t> const special_distances {results.data(), 3, 3};
    nk::matrix_view<reference_t> const finite_distances {expected.data(), 2, 2};
    for (std::size_t row = 0; row != 3; ++row)
        for (std::size_t column = 0; column != 3; ++column) {
            distance_t const actual = special_distances.operator[](row, column);
            if (row == 2 || column == 2) {
                stats.accumulate_bounded(actual, std::numeric_limits<nk_f64_t>::quiet_NaN(), 0);
                continue;
            }
            nk_f64_t const reach = spread(special_row_references[row]) + spread(special_column_references[column]);
            nk_f64_t const reference = to_double(finite_distances.operator[](row, column));
            nk_f64_t const squares = points * nk_accumulation_error_bound(distance_t::dtype()) * reach * reach;
            nk_f64_t const fold = reference > 0 ? nk::min_of(std::sqrt(squares), squares / reference)
                                                : std::sqrt(squares);
            nk_f64_t const displacement =
                shapes_storage_bound<scalar_type_, nk_kernel_rmsds_packed_k>(special_row_references[row]) +
                shapes_storage_bound<scalar_type_, nk_kernel_rmsds_packed_k>(special_column_references[column]);
            stats.accumulate_bounded(distance_t(to_double(actual) / reference_scale),
                                     finite_distances.operator[](row, column), fold + displacement);
        }
    return stats;
}

/** One random matrix through the device routine and the CPU's dispatch of the same routine. */
template <typename scalar_type_, typename backend_type_>
void check_alignments_device_case(error_stats_t &stats, backend_type_ &backend, auto workspace_query, auto alignment,
                                  auto warp, split_mix_generator_t &generator,
                                  alignments_device_case_t const &test_case) {
    using raw_t = typename scalar_type_::raw_t;
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    std::size_t const largest = 96;
    nk_workspace_t workspace;
    if (!stats.expect_status(workspace_query(largest, largest, &workspace, backend.stream))) return;
    bool const warping = test_case.routine == alignments_device_routine_t::warping_k;
    auto const [oracle_workspace, oracle_status] = warping ? nk::warping_workspace<scalar_type_>(largest, largest)
                                                           : nk::alignment_workspace<scalar_type_>(largest, largest);
    if (!stats.expect_status(oracle_status)) return;
    auto matrix = make_vector<scalar_type_>(backend, largest * largest);
    auto begins = make_vector<nk::u32_t>(backend, largest), ends = make_vector<nk::u32_t>(backend, largest);
    auto path_rows = make_vector<nk::u32_t>(backend, 2 * largest),
         path_columns = make_vector<nk::u32_t>(backend, 2 * largest);
    auto counts = make_vector<nk::u64_t>(backend, 1);
    auto results = make_vector<f64_t>(backend, 1);
    auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    std::vector<nk_u32_t> oracle_rows(2 * largest), oracle_columns(2 * largest);
    auto oracle_scratch = make_vector<nk::byte_t>(oracle_workspace.device.fastest_bytes);
    raw_t *cells = matrix.raw_values_data();
    nk_u32_t *band_begins = begins.raw_values_data();
    nk_u32_t *band_ends = ends.raw_values_data();
    nk_u32_t *rows_out = path_rows.raw_values_data();
    nk_u32_t *columns_out = path_columns.raw_values_data();
    nk_size_t *count_out = reinterpret_cast<nk_size_t *>(counts.raw_values_data());
    nk_f64_t *result_out = results.raw_values_data();
    bool const invalid = test_case.band == alignments_band_t::invalid_k;
    bool const banded = test_case.band != alignments_band_t::full_k;
    nk_f64_t const gap_open = alignments_gap_open(test_case.gaps);
    nk_f64_t const gap_extend = alignments_gap_extend(test_case.gaps);
    std::size_t const rows = 1 + generator() % largest, columns = 1 + generator() % largest;
    long double magnitude = 0;
    for (std::size_t cell = 0; cell != rows * columns; ++cell) {
        nk_f64_t const value = warping ? std::fabs(uniform(generator)) : uniform(generator);
        cells[cell] = (raw_t)value, magnitude += std::fabs((nk_f64_t)cells[cell]);
    }
    for (std::size_t row = 0; row != rows; ++row) {
        std::size_t const center = row * columns / rows;
        band_begins[row] = (nk_u32_t)(center > 6 ? center - 6 : 0);
        band_ends[row] = (nk_u32_t)nk::min_of(center + 7, columns);
    }
    if (test_case.band == alignments_band_t::disconnected_k) band_begins[rows / 2] = band_ends[rows / 2] = 0;
    if (invalid) band_ends[rows / 2] = (nk_u32_t)columns + 1;
    nk_u32_t const *device_begins = banded ? band_begins : nullptr;
    nk_u32_t const *device_ends = banded ? band_ends : nullptr;
    if (warping)
        backend.call(warp, cells, rows, columns, columns * sizeof(raw_t), device_begins, device_ends, rows_out,
                     columns_out, rows + columns, count_out, result_out, scratch.data(), scratch.size_bytes());
    else
        backend.call(alignment, cells, rows, columns, columns * sizeof(raw_t), device_begins, device_ends, gap_open,
                     gap_extend, rows_out, columns_out, rows + columns, count_out, result_out, scratch.data(),
                     scratch.size_bytes());
    if (!stats.expect_status(backend.synchronize())) return;
    if (invalid) {
        stats.expect_true(std::isnan(*result_out) && *count_out == 0, "an invalid band on a device gave a number");
        return;
    }
    nk::matrix_view<scalar_type_> const similarities {matrix.data(), rows, columns};
    nk::vector_view<nk_u32_t> const oracle_begins {device_begins, banded ? rows : 0},
        oracle_ends {device_ends, banded ? rows : 0};
    nk::vector_span<nk_u32_t> const oracle_path_rows {oracle_rows.data(), rows + columns},
        oracle_path_columns {oracle_columns.data(), rows + columns};
    nk_size_t oracle_count = 0;
    f64_t oracle_result;
    nk::status_t const status = warping ? nk::warping(similarities, oracle_begins, oracle_ends, oracle_path_rows,
                                                      oracle_path_columns, oracle_count, oracle_result, oracle_scratch)
                                        : nk::alignment(similarities, oracle_begins, oracle_ends, f64_t(gap_open),
                                                        f64_t(gap_extend), oracle_path_rows, oracle_path_columns,
                                                        oracle_count, oracle_result, oracle_scratch);
    if (!stats.expect_status(status)) return;
    stats.error_bound = nk_alignments_error_bound(scalar_type_::dtype(), rows, columns);
    stats.accumulate(f64_t(*result_out), tracked<f64_t>(oracle_result, (nk_f64_t)magnitude));
    bool same_path = *count_out == oracle_count;
    for (std::size_t index = 0; same_path && index != oracle_count; ++index)
        same_path = rows_out[index] == oracle_rows[index] && columns_out[index] == oracle_columns[index];
    stats.expect_true(same_path, "a device path left the CPU's");
}

/** A NaN cell on the device gives a NaN warping cost and no path, once. */
template <typename scalar_type_, typename backend_type_>
void check_alignments_device_nan(error_stats_t &stats, backend_type_ &backend, auto workspace_query, auto warp) {
    using raw_t = typename scalar_type_::raw_t;
    std::size_t const largest = 2;
    nk_workspace_t workspace;
    if (!stats.expect_status(workspace_query(largest, largest, &workspace, backend.stream))) return;
    auto matrix = make_vector<scalar_type_>(backend, largest * largest);
    auto path_rows = make_vector<nk::u32_t>(backend, 2 * largest),
         path_columns = make_vector<nk::u32_t>(backend, 2 * largest);
    auto counts = make_vector<nk::u64_t>(backend, 1);
    auto results = make_vector<f64_t>(backend, 1);
    auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    raw_t *cells = matrix.raw_values_data();
    nk_size_t *count_out = reinterpret_cast<nk_size_t *>(counts.raw_values_data());
    nk_f64_t *result_out = results.raw_values_data();
    for (std::size_t cell = 0; cell != 4; ++cell) cells[cell] = (raw_t)1;
    cells[0] = (raw_t)NAN;
    backend.call(warp, cells, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.raw_values_data(),
                 path_columns.raw_values_data(), 4, count_out, result_out, scratch.data(), scratch.size_bytes());
    if (stats.expect_status(backend.synchronize()))
        stats.expect_true(std::isnan(*result_out) && *count_out == 0, "a NaN cell on a device gave a number");
}

/** Alignment and warping on the device against the CPU's dispatch over random, banded and affine
 *  programs: the device sweeps each cell in the CPU's order, so scores and paths match within the
 *  program's bound and pair for pair. A NaN cell and a band past the columns both give NaN. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_alignments_device(auto workspace_query, auto alignment, auto warp) {
    error_stats_t stats(comparison_family_t::bounded_k);
    backend_type_ backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<alignments_device_case_t> const cases = alignments_device_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        alignments_device_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_alignments_device_case<scalar_type_>(stats, backend, workspace_query, alignment, warp, generator,
                                                   test_case);
    }
    stats.row.clear();
    check_alignments_device_nan<scalar_type_>(stats, backend, workspace_query, warp);
    return stats;
}

/** How many point pairs one device superposition case fits. */
enum class superposition_device_pairs_t {

    /** None, which leaves the identity. */
    none_k,

    /** Between three and all but one of the points, drawn at random. */
    random_k,
};

inline std::string_view format_as(superposition_device_pairs_t pairs) noexcept {
    return pairs == superposition_device_pairs_t::none_k ? "no pairs" : "random pairs";
}

/** One case: two random clouds of 200 points, fitted over some pairs of them. */
struct superposition_device_case_t {

    /** How many point pairs the fit reads. */
    superposition_device_pairs_t pairs;
};

/** The row a failed device superposition case prints, like "random pairs". */
inline std::string format_as(superposition_device_case_t const &test_case) {
    return fmt::format("{}", test_case.pairs);
}

/** No pairs, then random ones. */
inline std::vector<superposition_device_case_t> superposition_device_cases() {
    return {{superposition_device_pairs_t::none_k}, {superposition_device_pairs_t::random_k}};
}

/** One random pair of clouds through the device superposition and the CPU's dispatch of it. */
template <typename scalar_type_, typename backend_type_>
void check_superposition_device_case(error_stats_t &stats, backend_type_ &backend, auto superposition,
                                     split_mix_generator_t &generator, superposition_device_case_t const &test_case) {
    using raw_t = typename scalar_type_::raw_t;
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::size_t const points = 200;
    auto a = make_vector<scalar_type_>(backend, points * 3), b = make_vector<scalar_type_>(backend, points * 3);
    auto pairs_a = make_vector<nk::u32_t>(backend, points), pairs_b = make_vector<nk::u32_t>(backend, points);
    auto outputs = make_vector<f64_t>(backend, 13);
    raw_t *a_points = a.raw_values_data(), *b_points = b.raw_values_data();
    nk_u32_t *a_indices = pairs_a.raw_values_data();
    nk_u32_t *b_indices = pairs_b.raw_values_data();
    nk_f64_t *rotation = outputs.raw_values_data();
    std::size_t const pairs = test_case.pairs == superposition_device_pairs_t::none_k ? 0
                                                                                      : 3 + generator() % (points - 3);
    for (std::size_t index = 0; index != points * 3; ++index)
        a_points[index] = (raw_t)(normal(generator) * 4), b_points[index] = (raw_t)(normal(generator) * 4);
    for (std::size_t index = 0; index != pairs; ++index)
        a_indices[index] = (nk_u32_t)(generator() % points), b_indices[index] = a_indices[index];
    for (std::size_t index = 0; index != points * 3; ++index)
        b_points[index] = (raw_t)((nk_f64_t)a_points[(index + 1) % (points * 3)] * 0.9 + normal(generator) * 0.1);
    backend.call(superposition, a_points, points, b_points, points, a_indices, b_indices, pairs, rotation, rotation + 9,
                 rotation + 12);
    if (!stats.expect_status(backend.synchronize())) return;
    f64_t oracle_rotation[9], oracle_translation[3], oracle_rmsd;
    if (!stats.expect_status(nk::superposition(
            nk::matrix_view<scalar_type_> {a.data(), points, 3}, nk::matrix_view<scalar_type_> {b.data(), points, 3},
            nk::vector_view<nk_u32_t> {a_indices, pairs}, nk::vector_view<nk_u32_t> {b_indices, pairs},
            nk::matrix_span<f64_t> {oracle_rotation, 3, 3},
            nk::vector_span<f64_t> {oracle_translation, std::size_t {3}}, oracle_rmsd)))
        return;
    nk_f64_t const bound = nk_superposition_error_bound(scalar_type_::dtype(), pairs).magnitude;
    for (std::size_t cell = 0; cell != 9; ++cell)
        stats.accumulate_bounded(f64_t(rotation[cell]), oracle_rotation[cell], bound);
    for (std::size_t axis = 0; axis != 3; ++axis)
        stats.accumulate_bounded(f64_t(rotation[9 + axis]), oracle_translation[axis], 64 * bound);
    stats.accumulate_bounded(f64_t(rotation[12]), oracle_rmsd, 16 * bound);
}

/** Superposition on the device against the CPU's dispatch, within the superposition bound: the
 *  device sums the pairs in lanes, so only the order of its sums differs. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_superposition_device(auto superposition) {
    error_stats_t stats(comparison_family_t::bounded_k);
    backend_type_ backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<superposition_device_case_t> const cases = superposition_device_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        superposition_device_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_superposition_device_case<scalar_type_>(stats, backend, superposition, generator, test_case);
    }
    return stats;
}

/** Fills @p results with the batched export's Warping-Procrustes distance between every pair of
 *  @p chains packs of up to @p largest points, and waits for it. */
template <auto workspace_query_, auto kernel_>
inline constexpr auto warpingprocrustes_batched =
    [](auto &backend, void const *const *packs, std::size_t chains, std::size_t largest, auto *results) noexcept {
        nk_workspace_t workspace;
        nk_status_t const status = workspace_query_(largest, largest, &workspace, backend.stream);
        if (status != nk_success_k) return status;
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        backend.call(kernel_, packs, chains, packs, chains, largest, largest, results, chains * sizeof(*results),
                     nullptr, scratch.data(), scratch.size_bytes());
        return backend.synchronize();
    };

/** Warping-Procrustes on the device against the CPU's dispatch on the same chains, within the
 *  kind's bound, empty and NaN chains included. @p score fills the distance between every pair of
 *  chains and waits for it. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_warpingprocrustes_device(auto score) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    // Three points at least keep the NaN coordinate inside the last chain
    std::size_t const largest = test_run.settings.shape_points > 3 ? test_run.settings.shape_points : 3, chains = 6;
    std::size_t const counts[chains] = {largest, largest * 5 / 8, largest, largest / 3, 0, largest * 7 / 8};
    std::uint32_t offsets[chains + 1] = {0};
    for (std::size_t chain = 0; chain != chains; ++chain)
        offsets[chain + 1] = offsets[chain] + static_cast<std::uint32_t>(counts[chain]);
    nk::vector<scalar_type_> coordinates = make_vector<scalar_type_>(offsets[chains] * 3);
    fill_random(generator, coordinates);
    nk::matrix_span<scalar_type_> const points {coordinates.values_data(), offsets[chains], 3};
    points.operator[](offsets[5] + 1, 1) = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::quiet_NaN());
    std::vector<std::span<scalar_type_ const>> clouds;
    for (std::size_t chain = 0; chain != chains; ++chain)
        clouds.emplace_back(coordinates.values_data() + offsets[chain] * 3, counts[chain] * 3);
    auto const [packs, packs_status] = device_packs<scalar_type_, host_pack<scalar_type_>>(backend, clouds);
    if (!stats.expect_status(packs_status)) return stats;
    auto results = make_vector<distance_t>(backend, chains * chains);
    if (!stats.expect_status(score(backend, packs.data(), chains, largest, results.raw_values_data()))) return stats;
    nk::shapes_packed_matrix<scalar_type_> oracle_packs;
    if (!stats.expect_status(nk::shapes_pack(nk::matrix_view<scalar_type_>(points),
                                             nk::vector_view<std::uint32_t> {offsets, chains + 1}, oracle_packs)))
        return stats;
    auto const [oracle_workspace, oracle_status] = nk::warpingprocrustes_packed_workspace<scalar_type_>(largest,
                                                                                                        largest);
    if (!stats.expect_status(oracle_status)) return stats;
    auto oracle_scratch = make_vector<nk::byte_t>(oracle_workspace.device.fastest_bytes);
    std::vector<distance_t> expected(chains * chains);
    if (!stats.expect_status(nk::warpingprocrustes_packed(oracle_packs, oracle_packs,
                                                          nk::matrix_span<distance_t> {expected.data(), chains, chains},
                                                          nk::tensor_span<f32_t, 4> {}, oracle_scratch)))
        return stats;
    nk_f64_t const spread = 16 * largest;
    nk_f64_t const bound = std::sqrt(nk_warpingprocrustes_error_bound(scalar_type_::dtype(), 2 * largest).magnitude) *
                           spread;
    for (std::size_t cell = 0; cell != chains * chains; ++cell)
        stats.accumulate_bounded(results[cell], to_double(expected[cell]), bound);
    return stats;
}

/** Whether @p rotation maps the frame of @p a_packed onto that of @p b_packed, packs of
 *  @p scalar_type_ clouds, up to one sign per axis: one of the pair's own flips. */
template <typename scalar_type_>
bool shapes_rotation_is_flip(nk_f32_t const *rotation, void const *a_packed, void const *b_packed) {
    using constant_t = typename scalar_type_::shapes_distance_t;
    constant_t a_frame[4], b_frame[4];
    if (nk::failed(shapes_packed_shape<scalar_type_>(a_packed, nullptr, nullptr, a_frame, nullptr, nullptr, nullptr)) ||
        nk::failed(shapes_packed_shape<scalar_type_>(b_packed, nullptr, nullptr, b_frame, nullptr, nullptr, nullptr)))
        return false;
    constant_t a_axes[9], b_axes[9];
    quaternion_to_mat3x3_(a_frame, a_axes);
    quaternion_to_mat3x3_(b_frame, b_axes);
    nk::matrix_view<constant_t> const a {a_axes, 3, 3}, b {b_axes, 3, 3};
    nk::matrix_view<nk_f32_t> const turn {rotation, 3, 3};
    for (std::size_t row = 0; row != 3; ++row)
        for (std::size_t column = 0; column != 3; ++column) {
            nk_f64_t sign = 0;
            for (std::size_t left = 0; left != 3; ++left)
                for (std::size_t right = 0; right != 3; ++right)
                    sign += to_double(a.operator[](row, left)) * turn.operator[](left, right) *
                            to_double(b.operator[](column, right));
            if (std::fabs(std::fabs(sign) - (row == column)) > 1e-4) return false;
        }
    return true;
}

/** Chamfer or Hausdorff and their rotations on the device against their template in the scalar's
 *  reference type, then at limits below, at and above each exact distance: within it a limit keeps
 *  the bits and the rotation, past it a pair reports a lower bound past the limit with one of its
 *  own flips. Matrix-unit kernels expand ‖a − b‖² into ‖a‖² + ‖b‖² − 2 × a · b only to search, each
 *  norm split into two halves, and recompute every nearest square from the coordinate differences,
 *  so a distance moves by the root of a few roundings of the norms in the distance type, and a
 *  rotation, built from the same frames, by a few F32 roundings of each entry. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_, auto pack_ = host_pack<scalar_type_>,
          typename kernel_type_>
error_stats_t test_shapes_flips(kernel_type_ kernel) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_type_>;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const points = test_run.settings.shape_points, rows = 7, columns = 9;
    auto results = make_vector<distance_t>(backend, rows * columns);
    auto rotations = make_vector<f32_t>(backend, rows * columns * 9);
    raw_distance_t *score = results.raw_values_data();
    nk_f32_t *rotation = rotations.raw_values_data();
    // Calls a Chamfer or a Hausdorff kernel, of the kind under test, on one block of pairs.
    auto const call = [&](auto chamfers, auto hausdorffs, void const *const *a_packed, nk_size_t rows,
                          void const *const *b_packed, nk_size_t columns, nk_size_t row_points, nk_size_t column_points,
                          raw_distance_t *distances, nk_f32_t *turns, raw_distance_t const *limit) {
        if constexpr (kind_ == nk_kernel_chamfers_packed_k)
            return chamfers(a_packed, rows, b_packed, columns, row_points, column_points, distances,
                            columns * sizeof(raw_distance_t), turns, limit, static_cast<void *>(nullptr), nk_size_t(0));
        else
            return hausdorffs(a_packed, rows, b_packed, columns, row_points, column_points, distances,
                              columns * sizeof(raw_distance_t), turns, limit);
    };
    auto const device = [&](void const *const *a_packed, nk_size_t rows, void const *const *b_packed, nk_size_t columns,
                            nk_size_t row_points, nk_size_t column_points, raw_distance_t const *limit) {
        auto const launch = [&](auto... arguments) { backend.call(kernel, arguments...); };
        call(launch, launch, a_packed, rows, b_packed, columns, row_points, column_points, score, rotation, limit);
        return stats.expect_status(backend.synchronize());
    };
    nk::vector<scalar_type_> row_coordinates, column_coordinates;
    auto const row_packs = device_random_packed<scalar_type_>(backend, generator, rows, points, row_coordinates, stats);
    auto const column_packs = device_random_packed<scalar_type_>(backend, generator, columns, points + 3,
                                                                 column_coordinates, stats);
    raw_distance_t const unbounded = distance_t::positive_infinity().raw_;
    if (!device(row_packs.data(), rows, column_packs.data(), columns, points, points + 3, &unbounded)) return stats;
    std::vector<std::span<scalar_type_ const>> const row_clouds = back_to_back_clouds(row_coordinates, rows, points);
    std::vector<std::span<scalar_type_ const>> const column_clouds = back_to_back_clouds(column_coordinates, columns,
                                                                                         points + 3);
    std::vector<shapes_reference_cloud_<reference_t>> const row_references = shapes_pack_references_<scalar_type_>(
        row_clouds);
    std::vector<shapes_reference_cloud_<reference_t>> const column_references = shapes_pack_references_<scalar_type_>(
        column_clouds);
    std::vector<reference_t> expected(rows * columns), expected_rotations(rows * columns * 9);
    shapes_nearest_reference<scalar_type_, kind_>(row_references, column_references, {expected.data(), rows, columns},
                                                  {expected_rotations.data(), {rows, columns, 3, 3}});
    nk::matrix_view<f32_t> const turns {rotations.data(), rows * columns, 9};
    nk::matrix_view<reference_t> const expected_turns {expected_rotations.data(), rows * columns, 9};
    for (std::size_t cell = 0; cell != rows * columns; ++cell) {
        shapes_reference_cloud_<reference_t> const &row_reference = row_references[cell / columns];
        shapes_reference_cloud_<reference_t> const &column_reference = column_references[cell % columns];
        nk_f64_t const reach = shapes_packed_radius<scalar_type_>(row_packs[cell / columns]) +
                               shapes_packed_radius<scalar_type_>(column_packs[cell % columns]);
        nk_f64_t const squares = 8 * nk_accumulation_error_bound(distance_t::dtype()) * reach * reach;
        nk_f64_t const row_displacement = shapes_storage_bound<scalar_type_, kind_>(row_reference);
        nk_f64_t const column_displacement = shapes_storage_bound<scalar_type_, kind_>(column_reference);
        distance_t const actual = distance_t::from_raw(score[cell]);
        stats.accumulate_bounded(actual, expected[cell], std::sqrt(squares) + row_displacement + column_displacement);
        nk_f64_t const turn = row_displacement / to_double(row_reference.max_radius) +
                              column_displacement / to_double(column_reference.max_radius);
        nk_f64_t const entry_bound = 8 * nk_accumulation_error_bound(nk_f32_k) +
                                     shapes_rotation_bound<scalar_type_, kind_>(turn);
        for (std::size_t entry = 0; entry != 9; ++entry)
            stats.accumulate_bounded(turns.operator[](cell, entry), expected_turns.operator[](cell, entry),
                                     entry_bound);
    }

    // A NaN or infinite coordinate makes every distance and rotation it touches NaN, and clouds
    // near the type's range score within the bound, against each other and clouds in range
    {
        nk::vector<scalar_type_> special_coordinates;
        std::vector<std::span<scalar_type_ const>> const special = special_clouds(generator, points,
                                                                                  special_coordinates);
        std::vector<std::span<scalar_type_ const>> const special_rows = {special[0], special[2], special[4]};
        std::vector<std::span<scalar_type_ const>> const special_columns = {special[1], special[3], special[5]};
        auto const [special_row_packs, special_row_status] = device_packs<scalar_type_, pack_>(backend, special_rows);
        auto const [special_column_packs, special_column_status] = device_packs<scalar_type_, pack_>(backend,
                                                                                                     special_columns);
        stats.expect_status(special_row_status), stats.expect_status(special_column_status);
        if (!device(special_row_packs.data(), 3, special_column_packs.data(), 3, points, points, &unbounded))
            return stats;
        std::vector<std::span<scalar_type_ const>> const finite_rows = {special[0], special[2]};
        std::vector<std::span<scalar_type_ const>> const finite_columns = {special[1], special[3]};
        std::vector<shapes_reference_cloud_<reference_t>> const special_row_references =
            shapes_pack_references_<scalar_type_>(finite_rows);
        std::vector<shapes_reference_cloud_<reference_t>> const special_column_references =
            shapes_pack_references_<scalar_type_>(finite_columns);
        shapes_nearest_reference<scalar_type_, kind_>(special_row_references, special_column_references,
                                                      {expected.data(), 2, 2},
                                                      {expected_rotations.data(), {2, 2, 3, 3}});
        nk::matrix_view<distance_t> const special_distances {results.data(), 3, 3};
        nk::matrix_view<reference_t> const finite_distances {expected.data(), 2, 2};
        nk::tensor_view<f32_t, 3> const special_turns {rotations.data(), {3, 3, 9}};
        for (std::size_t row = 0; row != 3; ++row)
            for (std::size_t column = 0; column != 3; ++column) {
                distance_t const actual = special_distances.operator[](row, column);
                if (row == 2 || column == 2) {
                    stats.accumulate_bounded(actual, std::numeric_limits<nk_f64_t>::quiet_NaN(), 0);
                    for (std::size_t entry = 0; entry != 9; ++entry)
                        stats.expect_true(std::isnan(to_double(special_turns.operator[](row, column, entry))),
                                          "a non-finite cloud's rotation is a number");
                    continue;
                }
                shapes_reference_cloud_<reference_t> const &row_reference = special_row_references[row];
                shapes_reference_cloud_<reference_t> const &column_reference = special_column_references[column];
                nk_f64_t const reach = to_double(row_reference.max_radius) + to_double(column_reference.max_radius);
                nk_f64_t const squares = 8 * nk_accumulation_error_bound(distance_t::dtype()) * reach * reach;
                stats.accumulate_bounded(actual, finite_distances.operator[](row, column),
                                         std::sqrt(squares) + shapes_storage_bound<scalar_type_, kind_>(row_reference) +
                                             shapes_storage_bound<scalar_type_, kind_>(column_reference));
            }
    }

    // Limits below, at and above each exact distance, on clouds spanning several slabs.
    std::size_t const slabbed = nk::max_of<std::size_t>(points, 97);
    nk::vector<scalar_type_> slab_row_coordinates, slab_column_coordinates;
    auto const slab_rows = device_random_packed<scalar_type_>(backend, generator, 3, slabbed, slab_row_coordinates,
                                                              stats);
    auto const slab_columns = device_random_packed<scalar_type_>(backend, generator, 3, slabbed + 3,
                                                                 slab_column_coordinates, stats);
    nk_f64_t const roundoff = half_ulp<distance_t>(1.0);
    for (std::size_t row = 0; row != 3; ++row)
        for (std::size_t column = 0; column != 4; ++column) {
            // Last, the row's own cloud: at a limit of 0 only its identity flip runs to the end
            void const *const *column_pack = column != 3 ? slab_columns.data() + column : slab_rows.data() + row;
            if (!device(slab_rows.data() + row, 1, column_pack, 1, slabbed, slabbed + 3, &unbounded)) return stats;
            raw_distance_t const exact = score[0];
            nk_f32_t exact_rotation[9];
            std::memcpy(exact_rotation, rotation, sizeof(exact_rotation));
            nk_f64_t const reach = 3 * roundoff *
                                   (shapes_packed_radius<scalar_type_>(slab_rows[row]) +
                                    shapes_packed_radius<scalar_type_>(*column_pack));
            for (raw_distance_t limit : {raw_distance_t(0), exact / 4, exact / 2, exact, exact * 2}) {
                if (!device(slab_rows.data() + row, 1, column_pack, 1, slabbed, slabbed + 3, &limit)) return stats;
                if (exact <= limit) {
                    stats.accumulate_bounded(distance_t::from_raw(score[0]), exact, reach);
                    for (std::size_t entry = 0; entry != 9; ++entry)
                        stats.accumulate_bounded(f32_t(rotation[entry]), exact_rotation[entry],
                                                 2 * shapes_rotation_bound<scalar_type_, kind_>(0));
                    continue;
                }
                stats.expect_true(score[0] > limit &&
                                      (limit != 0 || kind_ != nk_kernel_chamfers_packed_k || score[0] < exact) &&
                                      score[0] <= exact + reach,
                                  "a pair past its limit reported no lower bound past the limit");
                stats.expect_true(shapes_rotation_is_flip<scalar_type_>(rotation, slab_rows[row], *column_pack),
                                  "a stopped pair reported no flip of its frames");
            }
        }
    return stats;
}

/** Transport clouds: random, or exact ties of a lattice with power-of-two steps, points repeated
 *  4 times, or a regular polygon around a column of points. */
enum class transport_layout_t { random_k, lattice_k, repeated_k, ring_k };

/** Packs @p count clouds of @p points each of @p scalar_type_ in @p layout on the host into
 *  @p backend memory, back to back, and the table of their addresses after them, keeping the
 *  coordinates in @p coordinates. */
template <typename scalar_type_, typename backend_type_>
auto device_transport_packs(backend_type_ const &backend, split_mix_generator_t &generator, transport_layout_t layout,
                            std::size_t count, std::size_t points, nk::vector<scalar_type_> &coordinates,
                            error_stats_t &stats) {
    coordinates = make_vector<scalar_type_>(count * points * 3);
    fill_random(generator, coordinates);
    nk::tensor_span<scalar_type_, 3> const values {coordinates.data(), {count, points, 3}};
    std::size_t const corners = points > 8 ? points - points / 8 : points;
    for (std::size_t index = 0; index != count; ++index) {
        for (std::size_t point = 0; point != points; ++point) {
            float const shift = float(index % 3);
            if (layout == transport_layout_t::lattice_k)
                values.operator[](index, point,
                                  0) = narrow<scalar_type_>(float(point % 4) + shift),
                                  values.operator[](index, point,
                                                    1) = narrow<scalar_type_>(0.5f * float(point / 4 % 4)),
                                  values.operator[](index, point, 2) = narrow<scalar_type_>(0.25f * float(point / 16));
            else if (layout == transport_layout_t::repeated_k)
                for (std::size_t axis = 0; axis != 3; ++axis)
                    values.operator[](index, point, axis) = values.operator[](index, point - point % 4, axis);
            else if (layout == transport_layout_t::ring_k) {
                double const angle = 6.283185307179586 * double(point) / double(corners);
                bool const corner = point < corners;
                values.operator[](index, point,
                                  0) = narrow<scalar_type_>(float(corner ? std::cos(angle) : 0.0) + shift);
                values.operator[](index, point, 1) = narrow<scalar_type_>(float(corner ? std::sin(angle) : 0.0));
                values.operator[](index, point,
                                  2) = narrow<scalar_type_>(corner ? 0.0f : 0.5f * float(point - corners));
            }
        }
    }
    return host_packed_clouds<scalar_type_>(backend, {coordinates.data(), count * points, 3},
                                            back_to_back_offsets(count, points), stats);
}

/** A backend's transport @p kernel against its template in the scalar's reference type on random
 *  and tied clouds of unequal sizes, within the bound the CPU capabilities meet: under a root, the
 *  roundings of a plan of up to n + m − 1 arcs, each at most the squared sum of both radii, and the
 *  simplex tolerance. Tied clouds hold wider types to the host kernel on the same packs within that
 *  bound, as the template may settle in another local optimum, but f16 costs round in f32, far
 *  above that tolerance, so f16 rings may land in another local optimum, Wasserstein-Procrustes
 *  ones within the root and Gromov-Wasserstein ones within their costs' f32 rounding. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_, auto pack_ = host_pack<scalar_type_>,
          typename workspace_query_type_, typename kernel_type_>
error_stats_t test_transport_packed(workspace_query_type_ workspace_query, kernel_type_ kernel) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_type_>;
    constexpr bool procrustes_k = kind_ == nk_kernel_wassersteinprocrustes_packed_k;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const points = test_run.settings.shape_points, rows = 5, columns = 7, largest = points + 3;
    nk_workspace_t workspace {};
    backend.call(workspace_query, nk_size_t(points), NUMKONG_SIZE_MAX, &workspace);
    stats.expect_true(backend.synchronize() == nk_unexpected_dimensions_k, "a cloud past every size was sized");
    backend.call(workspace_query, nk_size_t(largest), nk_size_t(largest), &workspace);
    if (!stats.expect_status(backend.synchronize())) return stats;
    nk_size_t const bytes = workspace.device.fastest_bytes;
    // Room for the record's sizes past its fastest: 5 slots, or 5 bytes for a fixed size
    auto storage = make_vector<nk::byte_t>(backend,
                                           bytes + 5 * nk::max_of<nk_size_t>(workspace.device.bytes_per_slot, 1));
    std::span<nk::byte_t> const scratch = storage;
    auto const fastest = scratch.first(bytes);
    auto results = make_vector<distance_t>(backend, rows * columns);
    auto sized_results = make_vector<distance_t>(backend, rows * columns);
    auto sized_rotations = make_vector<f32_t>(backend, rows * columns * 9);
    auto rotations = make_vector<f32_t>(backend, rows * columns * 9);
    std::vector<reference_t> expected(rows * columns);
    nk::vector<scalar_type_> row_coordinates, column_coordinates;
    nk_dtype_t const dtype = scalar_type_::dtype();
    for (transport_layout_t const layout : {transport_layout_t::random_k, transport_layout_t::lattice_k,
                                            transport_layout_t::repeated_k, transport_layout_t::ring_k}) {
        auto const row_packs = device_transport_packs<scalar_type_>(backend, generator, layout, rows, points,
                                                                    row_coordinates, stats);
        auto column_packs = device_transport_packs<scalar_type_>(backend, generator, layout, columns, largest,
                                                                 column_coordinates, stats);
        std::vector<std::span<scalar_type_ const>> column_clouds = back_to_back_clouds(column_coordinates, columns,
                                                                                       largest);
        // A last column of the rows' size gives the device's queue two populated size classes, and
        // pairs of equal clouds beside the unequal ones
        column_clouds.back() = column_clouds.back().first(points * 3);
        std::vector<std::uint32_t> column_offsets = back_to_back_offsets(columns, largest);
        column_offsets.back() = column_offsets[columns - 1] + static_cast<std::uint32_t>(points);
        nk::matrix_view<scalar_type_> const column_points {column_coordinates.data(), column_offsets.back(), 3};
        if (!stats.expect_status(
                nk::shapes_pack(column_points, std::span<std::uint32_t const>(column_offsets), column_packs)))
            return stats;
        backend.call(kernel, row_packs.data(), rows, column_packs.data(), columns, points, largest,
                     results.raw_values_data(), columns * sizeof(raw_distance_t), rotations.raw_values_data(),
                     static_cast<void *>(fastest.data()), fastest.size());
        if (!stats.expect_status(backend.synchronize())) return stats;
        // Every size the record accepts scores within the bound of two kernels on the same packs,
        // one byte below its least is refused, and a pair above its side's largest scores NaN
        if (layout == transport_layout_t::random_k) {
            auto const run = [&](std::span<nk::byte_t> scratch) {
                backend.call(kernel, row_packs.data(), rows, column_packs.data(), columns, points, largest,
                             sized_results.raw_values_data(), columns * sizeof(raw_distance_t),
                             sized_rotations.raw_values_data(), static_cast<void *>(scratch.data()), scratch.size());
                return backend.synchronize();
            };
            nk_size_t const step = nk::max_of<nk_size_t>(workspace.device.bytes_per_slot, 1);
            auto const rerun_bound = [&](std::size_t pair) {
                return shapes_distance_bound<scalar_type_, kind_>(
                    points, largest, shapes_packed_radius<scalar_type_>(row_packs[pair / columns]),
                    shapes_packed_radius<scalar_type_>(column_packs[pair % columns]), to_double(results[pair]), 0);
            };
            for (nk_size_t const sized : {workspace.device.smallest_bytes, workspace.device.smallest_bytes + step,
                                          workspace.device.smallest_bytes + 5 * step})
                if (stats.expect_status(run(scratch.first(sized))))
                    for (std::size_t pair = 0; pair != rows * columns; ++pair)
                        stats.accumulate_bounded(sized_results[pair], results[pair], rerun_bound(pair));
            stats.expect_true(run(scratch.first(workspace.device.smallest_bytes - 1)) == nk_unexpected_dimensions_k,
                              "a workspace below the record's least was accepted");
            stats.expect_true(run(scratch.subspan(1, workspace.device.smallest_bytes)) == nk_misaligned_k,
                              "a misaligned workspace passed");
            // Columns past their own bound stay within the rows', which only a per-side check sees
            backend.call(kernel, row_packs.data(), rows, column_packs.data(), columns, largest, points,
                         sized_results.raw_values_data(), columns * sizeof(raw_distance_t),
                         sized_rotations.raw_values_data(), static_cast<void *>(fastest.data()), fastest.size());
            // Metal's host reads every pack and refuses the call instead
            if (nk_status_t const status = backend.synchronize();
                status != nk_unexpected_dimensions_k && stats.expect_status(status)) {
                for (std::size_t pair = 0; pair != rows * columns; ++pair)
                    if (pair % columns != columns - 1)
                        stats.accumulate_bounded(sized_results[pair], std::numeric_limits<nk_f64_t>::quiet_NaN(), 0);
                    else stats.accumulate_bounded(sized_results[pair], results[pair], rerun_bound(pair));
            }
        }
        std::vector<std::span<scalar_type_ const>> const row_clouds = back_to_back_clouds(row_coordinates, rows,
                                                                                          points);
        std::vector<shapes_reference_cloud_<reference_t>> const row_references = shapes_pack_references_<scalar_type_>(
            row_clouds);
        std::vector<shapes_reference_cloud_<reference_t>> const column_references =
            shapes_pack_references_<scalar_type_>(column_clouds);
        // Tied clouds hold several optima of one cost, so f32 and wider types are held to the
        // host kernel's distances on the same packs, not the template's, and rotations stay free
        bool const same_packs = layout != transport_layout_t::random_k &&
                                distance_t::mantissa_bits() > f32_t::mantissa_bits();
        if (!same_packs)
            stats.expect_status(shapes_transport_reference<scalar_type_, kind_>(row_references, column_references,
                                                                                {expected.data(), rows, columns}));
        else {
            auto const [host_workspace,
                        host_status] = procrustes_k
                                           ? nk::wassersteinprocrustes_packed_workspace<scalar_type_>(points, largest)
                                           : nk::gromovwassersteins_packed_workspace<scalar_type_>(points, largest);
            stats.expect_status(host_status);
            auto host_scratch = make_vector<nk::byte_t>(host_workspace.device.fastest_bytes);
            auto host_results = make_vector<distance_t>(rows * columns);
            nk::matrix_span<distance_t> const host_scores {host_results.data(), rows, columns};
            if constexpr (procrustes_k)
                stats.expect_status(
                    nk::wassersteinprocrustes_packed(row_packs, column_packs, host_scores, {}, host_scratch));
            else
                stats.expect_status(
                    nk::gromovwassersteins_packed(row_packs, column_packs, host_scores, {}, host_scratch));
            for (std::size_t cell = 0; cell != rows * columns; ++cell)
                expected[cell] = reference_t(to_double(host_results[cell]));
        }
        nk::matrix_view<distance_t> const distances {results.data(), rows, columns};
        nk::matrix_view<reference_t> const references {expected.data(), rows, columns};
        for (std::size_t row = 0; row != rows; ++row)
            for (std::size_t column = 0; column != columns; ++column) {
                nk_f64_t const displacement = shapes_storage_bound<scalar_type_, kind_>(row_references[row]) +
                                              shapes_storage_bound<scalar_type_, kind_>(column_references[column]);
                nk_f64_t const row_radius = shapes_packed_radius<scalar_type_>(row_packs[row]);
                nk_f64_t const column_radius = shapes_packed_radius<scalar_type_>(column_packs[column]);
                // Points the packing moved count only against a template run on the unpacked clouds
                nk_f64_t const moved = same_packs ? 0 : displacement;
                nk_f64_t bound = shapes_distance_bound<scalar_type_, kind_>(
                    points, largest, row_radius, column_radius, to_double(references.operator[](row, column)), moved);
                // An f16 ring may settle in another optimum, covered only by the root
                if (procrustes_k && distance_t::mantissa_bits() <= f32_t::mantissa_bits() &&
                    layout == transport_layout_t::ring_k)
                    bound = std::sqrt(nk_wassersteinprocrustes_error_bound(dtype, points + largest).magnitude *
                                      (row_radius + column_radius) * (row_radius + column_radius)) +
                            moved;
                distance_t const actual = distances.operator[](row, column);
                stats.accumulate_bounded(actual, references.operator[](row, column), bound);
                // One unequal pair's rotation must leave the distance it reports
                if constexpr (procrustes_k && distance_t::mantissa_bits() <= f32_t::mantissa_bits()) {
                    if (layout == transport_layout_t::random_k && row == 0 && column == 0) {
                        nk_f64_t const fit = rotation_fit<kind_>(row_references[row], column_references[column],
                                                                 rotations.raw_values_data(), dtype);
                        nk_f64_t const row_radius = to_double(row_references[row].max_radius);
                        nk_f64_t const column_radius = to_double(column_references[column].max_radius);
                        nk_f64_t const fit_bound = shapes_distance_bound<scalar_type_, kind_>(
                            points, largest, row_radius, column_radius, fit, displacement);
                        nk_f64_t const entry_bound = shapes_rotation_bound<scalar_type_, kind_>(0);
                        stats.accumulate_bounded(actual, reference_t(fit), fit_bound + 3 * entry_bound * column_radius);
                    }
                }
            }
    }

    // A grid of empty clouds scores zero on the workspace sized for them
    {
        scalar_type_ const origin[3] {};
        std::uint32_t const empty_offsets[] = {0, 0, 0, 0};
        auto const empty_packs = host_packed_clouds<scalar_type_>(backend, {origin, 0, 3}, empty_offsets, stats);
        if (empty_packs.empty()) return stats;
        nk_workspace_t empty_workspace {};
        backend.call(workspace_query, nk_size_t(0), nk_size_t(0), &empty_workspace);
        if (stats.expect_status(backend.synchronize())) {
            backend.call(kernel, empty_packs.data(), nk_size_t(3), empty_packs.data(), nk_size_t(3), nk_size_t(0),
                         nk_size_t(0), results.raw_values_data(), 3 * sizeof(raw_distance_t),
                         rotations.raw_values_data(), static_cast<void *>(scratch.data()),
                         empty_workspace.device.fastest_bytes);
            if (stats.expect_status(backend.synchronize()))
                for (std::size_t pair = 0; pair != 9; ++pair) stats.accumulate_bounded(results[pair], 0.0, 0.0);
        }
    }

    // A NaN or infinite coordinate makes every distance and rotation it touches NaN, and clouds
    // near the type's range score within the bound, against each other and clouds in range
    {
        nk::vector<scalar_type_> coordinates;
        std::vector<std::span<scalar_type_ const>> const clouds = special_clouds(generator, points, coordinates);
        std::vector<std::span<scalar_type_ const>> const row_clouds = {clouds[0], clouds[2], clouds[4]};
        std::vector<std::span<scalar_type_ const>> const column_clouds = {clouds[1], clouds[3], clouds[5]};
        auto const [row_packs, row_status] = device_packs<scalar_type_, pack_>(backend, row_clouds);
        auto const [column_packs, column_status] = device_packs<scalar_type_, pack_>(backend, column_clouds);
        stats.expect_status(row_status), stats.expect_status(column_status);
        backend.call(kernel, row_packs.data(), 3, column_packs.data(), 3, points, points, results.raw_values_data(),
                     3 * sizeof(raw_distance_t), rotations.raw_values_data(), static_cast<void *>(fastest.data()),
                     fastest.size());
        if (!stats.expect_status(backend.synchronize())) return stats;
        std::vector<std::span<scalar_type_ const>> const finite_rows = {clouds[0], clouds[2]};
        std::vector<std::span<scalar_type_ const>> const finite_columns = {clouds[1], clouds[3]};
        std::vector<shapes_reference_cloud_<reference_t>> const row_references = shapes_pack_references_<scalar_type_>(
            finite_rows);
        std::vector<shapes_reference_cloud_<reference_t>> const column_references =
            shapes_pack_references_<scalar_type_>(finite_columns);
        stats.expect_status(shapes_transport_reference<scalar_type_, kind_>(row_references, column_references,
                                                                            {expected.data(), 2, 2}));
        nk::matrix_view<distance_t> const special_distances {results.data(), 3, 3};
        nk::matrix_view<reference_t> const finite_distances {expected.data(), 2, 2};
        nk::tensor_view<f32_t, 3> const special_turns {rotations.data(), {3, 3, 9}};
        for (std::size_t row = 0; row != 3; ++row)
            for (std::size_t column = 0; column != 3; ++column) {
                distance_t const actual = special_distances.operator[](row, column);
                if (row == 2 || column == 2) {
                    stats.accumulate_bounded(actual, std::numeric_limits<nk_f64_t>::quiet_NaN(), 0);
                    for (std::size_t entry = 0; entry != 9; ++entry)
                        stats.expect_true(std::isnan(to_double(special_turns.operator[](row, column, entry))),
                                          "a non-finite cloud's rotation is a number");
                    continue;
                }
                nk_f64_t const displacement = shapes_storage_bound<scalar_type_, kind_>(row_references[row]) +
                                              shapes_storage_bound<scalar_type_, kind_>(column_references[column]);
                stats.accumulate_bounded(actual, finite_distances.operator[](row, column),
                                         shapes_distance_bound<scalar_type_, kind_>(
                                             points, points, to_double(row_references[row].max_radius),
                                             to_double(column_references[column].max_radius),
                                             to_double(finite_distances.operator[](row, column)), displacement));
            }
    }
    return stats;
}

/** Two host threads score transport clouds at once under bounds of two size classes, each on a
 *  stream of its own, as each scores alone: no launch lowers the shared memory another takes. */
template <typename scalar_type_, typename backend_type_, typename workspace_query_type_, typename kernel_type_>
error_stats_t test_transport_concurrent(workspace_query_type_ workspace_query, kernel_type_ kernel) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    std::size_t const rows = 2, columns = 3, rounds = 512, points = test_run.settings.shape_points;
    // State sized for the larger bound outgrows the 48 KiB CUDA grants without opting in
    std::size_t const bounds[2] = {points, 12 * points};
    error_stats_t stats(comparison_family_t::bounded_k), lane_stats[2];
    std::vector<distance_t> alone[2], together[2];
    nk_status_t statuses[2] = {nk_success_k, nk_success_k};
    std::latch start(2);
    auto const score = [&](std::size_t lane, std::latch *start, std::vector<distance_t> &scores) {
        auto backend = make_backend<backend_type_>();
        split_mix_generator_t generator(case_stream_key(lane));
        nk::vector<scalar_type_> coordinates;
        auto const row_packs = device_transport_packs<scalar_type_>(backend, generator, transport_layout_t::random_k,
                                                                    rows, points, coordinates, lane_stats[lane]);
        auto const column_packs = device_transport_packs<scalar_type_>(backend, generator, transport_layout_t::random_k,
                                                                       columns, points, coordinates, lane_stats[lane]);
        nk_workspace_t workspace {};
        backend.call(workspace_query, nk_size_t(bounds[lane]), nk_size_t(bounds[lane]), &workspace);
        nk_status_t status = backend.synchronize();
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        auto results = make_vector<distance_t>(backend, rows * columns);
        auto rotations = make_vector<f32_t>(backend, rows * columns * 9);
        if (start) start->arrive_and_wait();
        for (std::size_t round = 0; round != (start ? rounds : 1); ++round)
            backend.call(kernel, row_packs.data(), rows, column_packs.data(), columns, bounds[lane], bounds[lane],
                         results.raw_values_data(), columns * sizeof(raw_distance_t), rotations.raw_values_data(),
                         static_cast<void *>(scratch.raw_values_data()), workspace.device.fastest_bytes);
        if (status == nk_success_k) status = backend.synchronize();
        for (std::size_t pair = 0; pair != rows * columns; ++pair) scores.push_back(results[pair]);
        statuses[lane] = status;
    };
    for (std::size_t lane = 0; lane != 2; ++lane) {
        score(lane, nullptr, alone[lane]);
        if (!stats.expect_status(statuses[lane])) return stats;
    }
    {
        std::thread other(score, 1, &start, std::ref(together[1]));
        score(0, &start, together[0]);
        other.join();
    }
    for (std::size_t lane = 0; lane != 2; ++lane) {
        stats.expect_true(!lane_stats[lane].first_failure, "a lane's clouds failed to pack");
        if (stats.expect_status(statuses[lane]))
            for (std::size_t pair = 0; pair != rows * columns; ++pair)
                stats.accumulate_bounded(together[lane][pair], alone[lane][pair], 0);
    }
    return stats;
}

/** The dispatch point @p best_ over @c capabilities , callable like its capability kernels. */
template <auto best_>
struct device_best {
    nk_capability_t capabilities;

    template <typename... arguments_types_>
    nk_status_t operator()(arguments_types_... arguments) const noexcept {
        return call_best<best_>(capabilities, arguments...);
    }
};

/** Runs @p launch with no scratch and twice with the bytes @p workspace asks for, over the @p rows
 *  by @p columns of @p results cleared to NaN before each run, expecting finite whole results from
 *  row @p rows_begin on inside @p band , the cut ones within twice the family bound @p bound_of
 *  gives for a cell and its whole result, since both sides may err by it, the repeat bitwise
 *  equal, and every cell outside left NaN. */
template <typename backend_type_, typename launch_type_, typename results_type_, typename bound_type_>
void expect_cuts_match_whole(error_stats_t &stats, backend_type_ &backend, nk_workspace_t const &workspace,
                             launch_type_ &&launch, results_type_ &results, std::size_t rows, std::size_t columns,
                             bound_type_ &&bound_of, std::size_t rows_begin = 0,
                             nk_diagonal_band_t band = {NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX}) {
    if (!stats.expect_true(workspace.device.fastest_bytes != 0, "a shape deep enough to cut asked for no workspace"))
        return;
    std::size_t const cells = rows * columns;
    auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    std::vector<f32_t> runs[3];
    for (std::size_t run = 0; run != 3; ++run) {
        std::fill_n(results.data(), cells, f32_t::quiet_nan());
        launch(run ? static_cast<void *>(scratch.raw_values_data()) : nullptr,
               run ? workspace.device.fastest_bytes : 0);
        if (!stats.expect_status(backend.synchronize())) return;
        runs[run].assign(results.data(), results.data() + cells);
    }
    for (std::size_t row = 0; row != rows; ++row) {
        nk_size_t column_begin, column_end;
        nk_diagonal_band_row_range_(band, static_cast<nk_i64_t>(row), columns, &column_begin, &column_end);
        for (std::size_t column = 0; column != columns; ++column) {
            std::size_t const cell = row * columns + column;
            if (row < rows_begin || column < column_begin || column >= column_end)
                stats.expect_true(std::isnan(to_double(runs[0][cell])) && std::isnan(to_double(runs[1][cell])),
                                  "a launch wrote outside its output band");
            else if (stats.expect_true(std::isfinite(to_double(runs[0][cell])), "a finite whole result is missing"))
                stats.accumulate_bounded(runs[1][cell], runs[0][cell], 2 * bound_of(cell, to_double(runs[0][cell])));
            stats.expect_true(std::memcmp(&runs[1][cell], &runs[2][cell], sizeof(f32_t)) == 0,
                              "two cut runs of one shape differ");
        }
    }
}

/** Shapes whose depth a GPU cuts into pieces it folds from the workspace, through the dispatch
 *  over @p capabilities : packed dots with leftover tiles, packed euclidean distances, a Gram
 *  matrix's angular distances over rows past a tile boundary, MXFP4 rows whose end blocks cancel
 *  past F32's range, MXFP6 pieces past F32's range that cancel, overflow or carry a NaN, and two
 *  host threads cutting at once on streams of their own, each matching itself alone bit for bit.
 *  Each shape is a few tiles, so that a device of only 8 resident blocks still cuts them. */
template <typename backend_type_>
error_stats_t test_dots_cut_pieces(nk_capability_t capabilities) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    auto backend = make_backend<backend_type_>();
    std::size_t const rows = 70, columns = 70, depth = 3000, deep = 20000, vectors = 200, first_row = 130;
    std::size_t const elements = nk::max_of(columns * deep, vectors * std::size_t(8192));
    auto a = make_vector<bf16_t>(backend, elements), b = make_vector<bf16_t>(backend, elements);
    fill_random(generator, a), fill_random(generator, b);
    auto results = make_vector<f32_t>(backend, vectors * vectors);
    nk_f64_t largest_a = 0, largest_b = 0;
    for (std::size_t index = 0; index != elements; ++index)
        largest_a = nk::max_of(largest_a, std::fabs(to_double(a[index]))),
        largest_b = nk::max_of(largest_b, std::fabs(to_double(b[index])));
    // A dot's family bound under its unit, over terms whose magnitudes sum to at most `terms`
    auto const dot_bound = [](nk_error_bound_t unit, nk_f64_t terms) {
        return [=](std::size_t, nk_f64_t whole) {
            return unit.relative * std::fabs(whole) + unit.magnitude * terms + unit.absolute;
        };
    };
    auto const packed = [&](error_stats_t &checks, auto workspace_query, auto multiply, auto &own, auto &output,
                            std::size_t n, std::size_t k, nk_workspace_t &workspace) {
        nk_size_t const packed_bytes = pack_size_bytes(checks, device_best<nk_dots_pack_size_bf16_best> {capabilities},
                                                       n, k);
        auto pack = make_vector<nk::byte_t>(own, packed_bytes);
        own.call(device_best<nk_dots_pack_bf16_best> {capabilities}, b.raw_values_data(), n, k, k * sizeof(nk_bf16_t),
                 pack.raw_values_data(), nk_size_t(0), n);
        own.call(workspace_query, nk_size_t(rows), n, k, &workspace);
        return [&, n, k, multiply, pack = std::move(pack)](void *scratch, nk_size_t bytes) {
            own.call(multiply, a.raw_values_data(), static_cast<void const *>(pack.raw_values_data()),
                     output.raw_values_data(), nk_size_t(rows), n, k, k * sizeof(nk_bf16_t), n * sizeof(nk_f32_t),
                     scratch, bytes);
        };
    };
    {
        stats.row = "BF16 packed dots";
        nk_workspace_t workspace {};
        auto const launch = packed(stats, device_best<nk_dots_packed_workspace_bf16_best> {capabilities},
                                   device_best<nk_dots_packed_bf16_best> {capabilities}, backend, results, columns,
                                   depth, workspace);
        if (stats.expect_status(backend.synchronize()))
            expect_cuts_match_whole(stats, backend, workspace, launch, results, rows, columns,
                                    [&](std::size_t cell, nk_f64_t whole) {
                                        // A cell's own terms bound it under one lost piece
                                        nk_f64_t terms = 0;
                                        for (std::size_t index = 0; index != depth; ++index)
                                            terms += std::fabs(to_double(a[cell / columns * depth + index]) *
                                                               to_double(b[cell % columns * depth + index]));
                                        return dot_bound(nk_dot_error_bound(nk_bf16_k, depth), terms)(cell, whole);
                                    });
    }
    {
        stats.row = "BF16 packed euclideans";
        nk_workspace_t workspace {};
        auto const launch = packed(stats, device_best<nk_euclideans_packed_workspace_bf16_best> {capabilities},
                                   device_best<nk_euclideans_packed_bf16_best> {capabilities}, backend, results,
                                   columns / 2, deep, workspace);
        if (stats.expect_status(backend.synchronize()))
            expect_cuts_match_whole(
                stats, backend, workspace, launch, results, rows, columns / 2, [&](std::size_t, nk_f64_t whole) {
                    nk_error_bound_t const sums = nk_spatial_sum_error_bound(nk_bf16_k, deep);
                    nk_f64_t const unit = nk_accumulation_error_bound(nk_euclidean_output_dtype(nk_bf16_k));
                    nk_f64_t const squares = deep * (largest_a * largest_a + largest_b * largest_b);
                    nk_f64_t const sum = nk::max_of(2 * whole, (std::numeric_limits<double>::min)());
                    return unit * whole + (2 * (sums.relative + sums.magnitude) + 3 * unit) * squares / sum;
                });
    }
    {
        stats.row = "BF16 angular Gram past a tile row";
        nk_workspace_t workspace {};
        backend.call(device_best<nk_angulars_symmetric_workspace_bf16_best> {capabilities}, nk_size_t(vectors),
                     nk_size_t(8192), nk_size_t(first_row), nk_size_t(vectors), &workspace);
        auto const launch = [&](void *scratch, nk_size_t bytes) {
            backend.call(device_best<nk_angulars_symmetric_bf16_best> {capabilities}, a.raw_values_data(),
                         nk_size_t(vectors), nk_size_t(8192), 8192 * sizeof(nk_bf16_t), results.raw_values_data(),
                         vectors * sizeof(nk_f32_t), nk_size_t(first_row), nk_size_t(vectors), scratch, bytes);
        };
        if (stats.expect_status(backend.synchronize()))
            expect_cuts_match_whole(stats, backend, workspace, launch, results, vectors, vectors,
                                    [](std::size_t, nk_f64_t whole) {
                                        nk_error_bound_t const unit = nk_angular_error_bound(nk_bf16_k, 8192);
                                        return unit.relative * std::fabs(whole) + unit.magnitude;
                                    },
                                    first_row, {0, NUMKONG_SIZE_MAX});
    }
    {
        stats.row = "MXFP4 cancelling and spread scales";
        // Rows of sixes whose last blocks cancel under scales of 2¹⁰⁰, so their dot is zero; then
        // random rows whose scales spread wide only in row 0's last quarter, so a tile's pieces
        // disagree on which cells they sum exactly.
        std::size_t const blocks = 16384, codes_depth = blocks * 32, row_bytes = codes_depth / 2;
        auto codes = make_vector<nk::byte_t>(backend, 2 * row_bytes);
        auto scales = make_vector<nk::byte_t>(backend, 2 * blocks);
        std::fill_n(codes.data(), 2 * row_bytes, nk::byte_t(0)),
            std::fill_n(scales.data(), 2 * blocks, nk::byte_t(227));
        for (std::size_t row = 0; row != 2; ++row) {
            std::fill_n(codes.data() + row * row_bytes, 16, nk::byte_t(0x77));
            std::fill_n(codes.data() + (row + 1) * row_bytes - 16, 16, nk::byte_t(row ? 0x77 : 0xFF));
        }
        nk_mxfp4_cref_t const operand {reinterpret_cast<nk_e2m1x2_t const *>(codes.raw_values_data()),
                                       reinterpret_cast<nk_ue8m0_t const *>(scales.raw_values_data())};
        nk_workspace_t pack_workspace {}, workspace {};
        stats.expect_status(device_best<nk_dots_pack_size_mxfp4_best> {capabilities}(
            nk_size_t(2), nk_size_t(codes_depth), &pack_workspace));
        auto pack = make_vector<nk::byte_t>(backend, pack_workspace.device.fastest_bytes);
        backend.call(device_best<nk_dots_pack_mxfp4_best> {capabilities}, &operand, nk_size_t(2),
                     nk_size_t(codes_depth), nk_size_t(row_bytes), pack.raw_values_data(), nk_size_t(0), nk_size_t(2));
        backend.call(device_best<nk_dots_packed_workspace_mxfp4_best> {capabilities}, nk_size_t(2), nk_size_t(2),
                     nk_size_t(codes_depth), &workspace);
        if (!stats.expect_status(backend.synchronize()) ||
            !stats.expect_true(workspace.device.fastest_bytes != 0, "the MXFP4 cancellation case must cut"))
            return stats;
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        std::fill_n(results.data(), 4, f32_t::quiet_nan());
        backend.call(device_best<nk_dots_packed_mxfp4_best> {capabilities}, &operand,
                     static_cast<void const *>(pack.raw_values_data()), results.raw_values_data(), nk_size_t(2),
                     nk_size_t(2), nk_size_t(codes_depth), nk_size_t(row_bytes), 2 * sizeof(nk_f32_t),
                     static_cast<void *>(scratch.raw_values_data()), workspace.device.fastest_bytes);
        if (stats.expect_status(backend.synchronize())) {
            nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity();
            stats.accumulate_bounded(results[0], infinity, 0);
            stats.accumulate_bounded(results[1], 0.0, 0);
            stats.accumulate_bounded(results[2], 0.0, 0);
            stats.accumulate_bounded(results[3], infinity, 0);
        }
        fill_random(generator, codes);
        for (std::size_t block = 0; block != 2 * blocks; ++block)
            scales[block] = nk::byte_t(block >= blocks / 4 * 3 && block < blocks ? (block % 2 ? 127 : 47)
                                                                                 : 120 + block % 8);
        backend.call(device_best<nk_dots_pack_mxfp4_best> {capabilities}, &operand, nk_size_t(2),
                     nk_size_t(codes_depth), nk_size_t(row_bytes), pack.raw_values_data(), nk_size_t(0), nk_size_t(2));
        auto const launch = [&](void *buffer, nk_size_t bytes) {
            backend.call(device_best<nk_dots_packed_mxfp4_best> {capabilities}, &operand,
                         static_cast<void const *>(pack.raw_values_data()), results.raw_values_data(), nk_size_t(2),
                         nk_size_t(2), nk_size_t(codes_depth), nk_size_t(row_bytes), 2 * sizeof(nk_f32_t), buffer,
                         bytes);
        };
        if (stats.expect_status(backend.synchronize()))
            // E2M1 codes reach 6 and no scale here passes 1, so no term passes 36
            expect_cuts_match_whole(stats, backend, workspace, launch, results, 2, 2,
                                    dot_bound(nk_dot_error_bound(nk_mxfp4_k, codes_depth), codes_depth * 36.0));
    }
    {
        stats.row = "MXFP6 past F32 range";
        // Rows of E3M2 28s under scales of 2⁵⁷, whose first and last blocks each sum past F32's
        // range: rows 0 and 1 cancel to zero, square past it to infinity, and row 2's middle block
        // carries a NaN scale into every dot it takes part in.
        std::size_t const blocks = 16384, codes_depth = blocks * 32, count = 3;
        auto codes = make_vector<nk::byte_t>(backend, count * codes_depth);
        auto scales = make_vector<nk::byte_t>(backend, count * blocks);
        std::fill_n(codes.data(), count * codes_depth, nk::byte_t(0)),
            std::fill_n(scales.data(), count * blocks, nk::byte_t(127 + 57));
        for (std::size_t row = 0; row != count; ++row) {
            std::fill_n(codes.data() + row * codes_depth, 32, nk::byte_t(0x1F));
            std::fill_n(codes.data() + (row + 1) * codes_depth - 32, 32, nk::byte_t(row ? 0x1F : 0x3F));
        }
        std::fill_n(codes.data() + 2 * codes_depth + codes_depth / 2, 32, nk::byte_t(0x04));
        scales[2 * blocks + blocks / 2] = nk::byte_t(0xFF);
        nk_mxfp6e3m2_cref_t const operand {reinterpret_cast<nk_e3m2_t const *>(codes.raw_values_data()),
                                           reinterpret_cast<nk_ue8m0_t const *>(scales.raw_values_data())};
        auto pack = make_vector<nk::byte_t>(
            backend, pack_size_bytes(stats, device_best<nk_dots_pack_size_mxfp6e3m2_best> {capabilities},
                                     nk_size_t(count), nk_size_t(codes_depth)));
        nk_workspace_t workspace {};
        backend.call(device_best<nk_dots_pack_mxfp6e3m2_best> {capabilities}, &operand, nk_size_t(count),
                     nk_size_t(codes_depth), nk_size_t(codes_depth), pack.raw_values_data(), nk_size_t(0),
                     nk_size_t(count));
        backend.call(device_best<nk_dots_packed_workspace_mxfp6e3m2_best> {capabilities}, nk_size_t(count),
                     nk_size_t(count), nk_size_t(codes_depth), &workspace);
        if (!stats.expect_status(backend.synchronize()) ||
            !stats.expect_true(workspace.device.fastest_bytes != 0, "the MXFP6 restoration case must cut"))
            return stats;
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity();
        nk_f64_t const nan = std::numeric_limits<nk_f64_t>::quiet_NaN();
        nk_f64_t const expected[count][count] = {{infinity, 0, nan}, {0, infinity, nan}, {nan, nan, nan}};
        for (int const cut : {1, 0}) {
            std::fill_n(results.data(), count * count, narrow<f32_t>(1.0));
            backend.call(device_best<nk_dots_packed_mxfp6e3m2_best> {capabilities}, &operand,
                         static_cast<void const *>(pack.raw_values_data()), results.raw_values_data(), nk_size_t(count),
                         nk_size_t(count), nk_size_t(codes_depth), nk_size_t(codes_depth), count * sizeof(nk_f32_t),
                         cut ? static_cast<void *>(scratch.raw_values_data()) : nullptr,
                         cut ? workspace.device.fastest_bytes : 0);
            if (!stats.expect_status(backend.synchronize())) return stats;
            for (std::size_t row = 0; row != count; ++row)
                for (std::size_t column = 0; column != count; ++column)
                    stats.accumulate_bounded(results[row * count + column], expected[row][column], 0);
        }
    }
    {
        stats.row = "BF16 pieces with special values";
        // A NaN, +∞ against −∞, ∞ against a zero of A, two infinities of each sign, and finite
        // 2¹²⁷ terms whose sum passes F32's range end the same whether a tile is cut or whole.
        nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity();
        nk_f64_t const nan = std::numeric_limits<nk_f64_t>::quiet_NaN();
        std::size_t const early = depth / 6, zero = depth / 3, middle = depth / 2, last = depth - 1;
        nk_f64_t const expected[7] = {nan, nan, nan, infinity, -infinity, infinity, -infinity};
        std::fill_n(a.data(), rows * depth, narrow<bf16_t>(1.0)), std::fill_n(b.data(), columns * depth, bf16_t {});
        for (std::size_t row = 0; row != rows; ++row) a[row * depth + zero] = bf16_t {};
        for (std::size_t column = 0; column != columns; ++column) {
            std::size_t const at = column * depth, kind = column % 7;
            nk_f64_t const sign = kind == 4 || kind == 6 ? -1 : 1;
            if (kind == 0) b[at + middle] = bf16_t::quiet_nan();
            if (kind == 1) b[at + early] = narrow<bf16_t>(infinity), b[at + last] = narrow<bf16_t>(-infinity);
            if (kind == 2) b[at + zero] = narrow<bf16_t>(infinity);
            if (kind == 3 || kind == 4)
                b[at + early] = narrow<bf16_t>(sign * infinity), b[at + middle] = narrow<bf16_t>(1.0),
                       b[at + last] = narrow<bf16_t>(sign * infinity);
            if (kind >= 5)
                b[at + early] = narrow<bf16_t>(sign * 0x1p127), b[at + last] = narrow<bf16_t>(sign * 0x1p127);
        }
        nk_workspace_t workspace {};
        auto const launch = packed(stats, device_best<nk_dots_packed_workspace_bf16_best> {capabilities},
                                   device_best<nk_dots_packed_bf16_best> {capabilities}, backend, results, columns,
                                   depth, workspace);
        if (!stats.expect_status(backend.synchronize()) ||
            !stats.expect_true(workspace.device.fastest_bytes != 0, "the BF16 special-values case must cut"))
            return stats;
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        for (int const cut : {1, 0}) {
            std::fill_n(results.data(), rows * columns, narrow<f32_t>(1.0));
            launch(cut ? static_cast<void *>(scratch.raw_values_data()) : nullptr,
                   cut ? workspace.device.fastest_bytes : 0);
            if (!stats.expect_status(backend.synchronize())) return stats;
            for (std::size_t row = 0; row != rows; ++row)
                for (std::size_t column = 0; column != columns; ++column)
                    stats.accumulate_bounded(results[row * columns + column], expected[column % 7], 0);
        }
    }
    {
        stats.row = "BF16 packed angular, subnormal norm";
        // A packed BF16 angular cut whose columns of 2⁻⁷⁰ have the subnormal squared norm 2⁻¹²⁷:
        // rows of ones lie along them, and a zero row lies at 1 from them.
        std::size_t const long_depth = 8192;
        std::fill_n(a.data(), rows * long_depth, narrow<bf16_t>(1.0)), std::fill_n(a.data(), long_depth, bf16_t {});
        std::fill_n(b.data(), 2 * long_depth, narrow<bf16_t>(0x1p-70));
        nk_workspace_t workspace {};
        auto const launch = packed(stats, device_best<nk_angulars_packed_workspace_bf16_best> {capabilities},
                                   device_best<nk_angulars_packed_bf16_best> {capabilities}, backend, results, 2,
                                   long_depth, workspace);
        if (!stats.expect_status(backend.synchronize()) ||
            !stats.expect_true(workspace.device.fastest_bytes != 0, "the subnormal norm case must cut"))
            return stats;
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        std::fill_n(results.data(), rows * 2, f32_t::quiet_nan());
        launch(static_cast<void *>(scratch.raw_values_data()), workspace.device.fastest_bytes);
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t cell = 0; cell != rows * 2; ++cell)
            stats.accumulate_bounded(results[cell], cell < 2 ? 1.0 : 0.0, 1e-3);
    }
    {
        stats.row = "NVFP4 infinite tensor factor";
        // NVFP4 rows of one 1 under tensor scales of 2¹⁰⁰ each, whose product leaves F32's range,
        // so every piece but the first sums to zero and the dots are +∞ and −∞.
        std::size_t const blocks = 32768, codes_depth = blocks * 16, row_bytes = codes_depth / 2;
        auto codes = make_vector<nk::byte_t>(backend, 3 * row_bytes);
        auto scales = make_vector<nk::byte_t>(backend, 3 * blocks);
        auto tensor_scales = make_vector<f32_t>(backend, 2);
        std::fill_n(codes.data(), 3 * row_bytes, nk::byte_t(0)),
            std::fill_n(scales.data(), 3 * blocks, nk::byte_t(0x38));
        tensor_scales[0] = narrow<f32_t>(0x1p100), tensor_scales[1] = narrow<f32_t>(0x1p100);
        codes[0] = nk::byte_t(0x02), codes[row_bytes] = nk::byte_t(0x02), codes[2 * row_bytes] = nk::byte_t(0x0A);
        auto const *elements = reinterpret_cast<nk_e2m1x2_t const *>(codes.raw_values_data());
        auto const *block_scales = reinterpret_cast<nk_ue4m3_t const *>(scales.raw_values_data());
        auto const *tensors = reinterpret_cast<nk_f32_t const *>(tensor_scales.raw_values_data());
        nk_nvfp4_cref_t const queries {elements, block_scales, tensors};
        nk_nvfp4_cref_t const database {elements + row_bytes, block_scales + blocks, tensors + 1};
        auto pack = make_vector<nk::byte_t>(
            backend, pack_size_bytes(stats, device_best<nk_dots_pack_size_nvfp4_best> {capabilities}, nk_size_t(2),
                                     nk_size_t(codes_depth)));
        nk_workspace_t workspace {};
        backend.call(device_best<nk_dots_pack_nvfp4_best> {capabilities}, &database, nk_size_t(2),
                     nk_size_t(codes_depth), nk_size_t(row_bytes), pack.raw_values_data(), nk_size_t(0), nk_size_t(2));
        backend.call(device_best<nk_dots_packed_workspace_nvfp4_best> {capabilities}, nk_size_t(1), nk_size_t(2),
                     nk_size_t(codes_depth), &workspace);
        if (!stats.expect_status(backend.synchronize()) ||
            !stats.expect_true(workspace.device.fastest_bytes != 0, "the NVFP4 infinite factor case must cut"))
            return stats;
        auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity();
        for (nk_f64_t const a_scale : {0x1p100, infinity}) {
            tensor_scales[0] = narrow<f32_t>(a_scale);
            for (int const cut : {1, 0}) {
                std::fill_n(results.data(), 2, f32_t::quiet_nan());
                backend.call(device_best<nk_dots_packed_nvfp4_best> {capabilities}, &queries,
                             static_cast<void const *>(pack.raw_values_data()), results.raw_values_data(), nk_size_t(1),
                             nk_size_t(2), nk_size_t(codes_depth), nk_size_t(row_bytes), 2 * sizeof(nk_f32_t),
                             cut ? static_cast<void *>(scratch.raw_values_data()) : nullptr,
                             cut ? workspace.device.fastest_bytes : 0);
                if (!stats.expect_status(backend.synchronize())) return stats;
                stats.accumulate_bounded(results[0], infinity, 0), stats.accumulate_bounded(results[1], -infinity, 0);
            }
        }
    }
    {
        stats.row = "two lanes on two streams";
        // Each lane cuts its own shape on its own stream, first alone and then beside the other.
        fill_random(generator, a), fill_random(generator, b);
        constexpr std::size_t rounds = 64;
        std::vector<f32_t> alone[2], together[2];
        nk_status_t statuses[2] = {nk_success_k, nk_success_k};
        error_stats_t lane_stats[2];
        std::latch start(2);
        auto const lane = [&](std::size_t index, std::latch *latch, std::vector<f32_t> &output) {
            auto own = make_backend<backend_type_>();
            std::size_t const n = index ? columns : columns / 2, k = index ? depth : 2 * depth;
            auto lane_results = make_vector<f32_t>(own, rows * n);
            nk_workspace_t workspace {};
            auto const launch = packed(
                lane_stats[index], device_best<nk_dots_packed_workspace_bf16_best> {capabilities},
                device_best<nk_dots_packed_bf16_best> {capabilities}, own, lane_results, n, k, workspace);
            nk_status_t status = own.synchronize();
            lane_stats[index].expect_true(workspace.device.fastest_bytes != 0, "a concurrent lane must cut");
            auto scratch = make_vector<nk::byte_t>(own, workspace.device.fastest_bytes);
            if (latch) latch->arrive_and_wait();
            for (std::size_t round = 0; round != (latch ? rounds : 1); ++round)
                launch(static_cast<void *>(scratch.raw_values_data()), workspace.device.fastest_bytes);
            if (status == nk_success_k) status = own.synchronize();
            output.assign(lane_results.data(), lane_results.data() + rows * n);
            statuses[index] = status;
        };
        for (std::size_t index = 0; index != 2; ++index) {
            lane(index, nullptr, alone[index]);
            if (!stats.expect_status(statuses[index])) return stats;
        }
        std::thread other(lane, 1, &start, std::ref(together[1]));
        lane(0, &start, together[0]);
        other.join();
        for (error_stats_t const &checks : lane_stats) stats.merge(checks);
        for (std::size_t index = 0; index != 2; ++index)
            if (stats.expect_status(statuses[index]))
                stats.expect_true(
                    std::memcmp(alone[index].data(), together[index].data(), alone[index].size() * sizeof(f32_t)) == 0,
                    "a lane cutting beside another differs from itself alone");
    }
    return stats;
}

/** Gram matrices of 300 and 700 vectors, whole and from row 100 on, through one tier's symmetric
 *  @p dots , @p angulars and @p euclideans with the workspace each asks for: several rows of
 *  tiles, so a launch walking the rectangle of tiles where it counted only the band ones misses
 *  the last, whose cells stay NaN. */
template <typename scalar_type_, typename backend_type_, typename dots_type_, typename angulars_type_,
          typename euclideans_type_>
error_stats_t test_symmetric_row_tiles(dots_type_ dots, angulars_type_ angulars, euclideans_type_ euclideans) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    auto backend = make_backend<backend_type_>();
    std::size_t const depth = 256, stride = depth * sizeof(typename scalar_type_::raw_t);
    for (std::size_t const count : {std::size_t(300), std::size_t(700)})
        for (std::size_t const rows_begin : {std::size_t(0), std::size_t(100)}) {
            auto vectors = make_vector<scalar_type_>(backend, count * depth);
            auto results = make_vector<typename scalar_type_::dot_result_t>(backend, count * count);
            fill_random(generator, vectors);
            std::vector<nk_f64_t> values(count * depth), squares(count, 0);
            for (std::size_t index = 0; index != count * depth; ++index) values[index] = to_double(vectors[index]);
            for (std::size_t row = 0; row != count; ++row)
                for (std::size_t step = 0; step != depth; ++step)
                    squares[row] += values[row * depth + step] * values[row * depth + step];
            auto const check = [&](auto verb, int metric) {
                nk_workspace_t const workspace = workspace_of(stats, backend, verb, count, depth, rows_begin, count);
                auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes + 1);
                std::fill_n(results.data(), count * count, scalar_type_::dot_result_t::quiet_nan());
                backend.call(kernel_of(verb), vectors.raw_values_data(), count, depth, stride,
                             results.raw_values_data(), count * sizeof(typename scalar_type_::dot_result_t), rows_begin,
                             count, static_cast<void *>(scratch.raw_values_data()), workspace.device.fastest_bytes);
                if (!stats.expect_status(backend.synchronize())) return;
                for (std::size_t row = rows_begin; row != count; ++row)
                    for (std::size_t column = row; column != count; ++column) {
                        nk_f64_t dot = 0, magnitudes = 0;
                        for (std::size_t step = 0; step != depth; ++step) {
                            nk_f64_t const product = values[row * depth + step] * values[column * depth + step];
                            dot += product, magnitudes += std::fabs(product);
                        }
                        nk_f64_t const norms = std::sqrt(squares[row] * squares[column]);
                        nk_f64_t const expected = metric == 0     ? dot
                                                  : row == column ? 0
                                                  : metric == 1   ? nk::max_of(0.0, 1 - dot / norms)
                                                                  : std::sqrt(nk::max_of(
                                                                        0.0, squares[row] + squares[column] - 2 * dot));
                        nk_f64_t const scale = metric == 0   ? magnitudes
                                               : metric == 1 ? 1
                                                             : std::sqrt(squares[row] + squares[column]);
                        stats.accumulate_bounded(results[row * count + column], expected, 1e-3 * scale + 1e-6);
                    }
                for (std::size_t row = 0; row != count; ++row)
                    for (std::size_t column = 0; column != (row < rows_begin ? count : row); ++column)
                        stats.expect_true(std::isnan(to_double(results[row * count + column])),
                                          "symmetric kernel wrote outside its upper band");
            };
            check(dots, 0), check(angulars, 1), check(euclideans, 2);
        }
    return stats;
}

/** The dispatching entry points, over the capabilities of the device @p backend_type_ runs on. */
template <typename backend_type_>
void run_cross_dispatch_cases() {
    run_kernel_case(
        "test_dots_packed<i8_t, backend_type_>(nk_dots_packed_i8_best)", test_dots_packed<i8_t, backend_type_>,
        nk_cap_cuda_k | nk_cap_rocm_k | nk_cap_metal_k,
        [capabilities = test_run.settings.capabilities](auto... arguments) noexcept {
            return call_best<nk_dots_pack_size_i8_best>(capabilities, arguments...);
        },
        [capabilities = test_run.settings.capabilities](auto... arguments) noexcept {
            return call_best<nk_dots_packed_shape_i8_best>(capabilities, arguments...);
        },
        [capabilities = test_run.settings.capabilities](auto... arguments) noexcept {
            return call_best<nk_dots_pack_i8_best>(capabilities, arguments...);
        },
        [capabilities = test_run.settings.capabilities](auto... arguments) noexcept {
            return call_best<nk_dots_packed_i8_best>(capabilities, arguments...);
        });
    run_kernel_case("test_dots_cut_pieces<backend_type_>(capabilities)", test_dots_cut_pieces<backend_type_>,
                    nk_cap_cuda_k | nk_cap_rocm_k | nk_cap_metal_k, test_run.settings.capabilities);
#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#if NUMKONG_TARGET_CUDA
    run_kernel_case("test_symmetric_row_tiles<f64_t>(nk_dots_symmetric_f64_cuda)",
                    test_symmetric_row_tiles<f64_t, backend_type_>, nk_cap_cuda_k,
                    with_workspace(nk_dots_symmetric_f64_cuda, nk_dots_symmetric_workspace_f64_cuda),
                    with_workspace(nk_angulars_symmetric_f64_cuda, nk_angulars_symmetric_workspace_f64_cuda),
                    with_workspace(nk_euclideans_symmetric_f64_cuda, nk_euclideans_symmetric_workspace_f64_cuda));
    run_kernel_case("test_symmetric_row_tiles<f32_t>(nk_dots_symmetric_f32_cuda)",
                    test_symmetric_row_tiles<f32_t, backend_type_>, nk_cap_cuda_k,
                    with_workspace(nk_dots_symmetric_f32_cuda, nk_dots_symmetric_workspace_f32_cuda),
                    with_workspace(nk_angulars_symmetric_f32_cuda, nk_angulars_symmetric_workspace_f32_cuda),
                    with_workspace(nk_euclideans_symmetric_f32_cuda, nk_euclideans_symmetric_workspace_f32_cuda));
    run_kernel_case("test_symmetric_row_tiles<bf16_t>(nk_dots_symmetric_bf16_cuda)",
                    test_symmetric_row_tiles<bf16_t, backend_type_>, nk_cap_cuda_k,
                    with_workspace(nk_dots_symmetric_bf16_cuda, nk_dots_symmetric_workspace_bf16_cuda),
                    with_workspace(nk_angulars_symmetric_bf16_cuda, nk_angulars_symmetric_workspace_bf16_cuda),
                    with_workspace(nk_euclideans_symmetric_bf16_cuda, nk_euclideans_symmetric_workspace_bf16_cuda));
#endif
#if NUMKONG_TARGET_AMPERE
    run_kernel_case("test_symmetric_row_tiles<f64_t>(nk_dots_symmetric_f64_ampere)",
                    test_symmetric_row_tiles<f64_t, backend_type_>, nk_cap_ampere_k,
                    with_workspace(nk_dots_symmetric_f64_ampere, nk_dots_symmetric_workspace_f64_ampere),
                    with_workspace(nk_angulars_symmetric_f64_ampere, nk_angulars_symmetric_workspace_f64_ampere),
                    with_workspace(nk_euclideans_symmetric_f64_ampere, nk_euclideans_symmetric_workspace_f64_ampere));
    run_kernel_case("test_symmetric_row_tiles<f32_t>(nk_dots_symmetric_f32_ampere)",
                    test_symmetric_row_tiles<f32_t, backend_type_>, nk_cap_ampere_k,
                    with_workspace(nk_dots_symmetric_f32_ampere, nk_dots_symmetric_workspace_f32_ampere),
                    with_workspace(nk_angulars_symmetric_f32_ampere, nk_angulars_symmetric_workspace_f32_ampere),
                    with_workspace(nk_euclideans_symmetric_f32_ampere, nk_euclideans_symmetric_workspace_f32_ampere));
    run_kernel_case("test_symmetric_row_tiles<bf16_t>(nk_dots_symmetric_bf16_ampere)",
                    test_symmetric_row_tiles<bf16_t, backend_type_>, nk_cap_ampere_k,
                    with_workspace(nk_dots_symmetric_bf16_ampere, nk_dots_symmetric_workspace_bf16_ampere),
                    with_workspace(nk_angulars_symmetric_bf16_ampere, nk_angulars_symmetric_workspace_bf16_ampere),
                    with_workspace(nk_euclideans_symmetric_bf16_ampere, nk_euclideans_symmetric_workspace_bf16_ampere));
#endif
#if NUMKONG_TARGET_BLACKWELLRTX
    run_kernel_case(
        "test_symmetric_row_tiles<e4m3_t>(nk_dots_symmetric_e4m3_blackwellrtx)",
        test_symmetric_row_tiles<e4m3_t, backend_type_>, nk_cap_blackwellrtx_k,
        with_workspace(nk_dots_symmetric_e4m3_blackwellrtx, nk_dots_symmetric_workspace_e4m3_blackwellrtx),
        with_workspace(nk_angulars_symmetric_e4m3_blackwellrtx, nk_angulars_symmetric_workspace_e4m3_blackwellrtx),
        with_workspace(nk_euclideans_symmetric_e4m3_blackwellrtx, nk_euclideans_symmetric_workspace_e4m3_blackwellrtx));
#endif
#if NUMKONG_TARGET_ROCM
    run_kernel_case("test_symmetric_row_tiles<f64_t>(nk_dots_symmetric_f64_rocm)",
                    test_symmetric_row_tiles<f64_t, backend_type_>, nk_cap_rocm_k,
                    with_workspace(nk_dots_symmetric_f64_rocm, nk_dots_symmetric_workspace_f64_rocm),
                    with_workspace(nk_angulars_symmetric_f64_rocm, nk_angulars_symmetric_workspace_f64_rocm),
                    with_workspace(nk_euclideans_symmetric_f64_rocm, nk_euclideans_symmetric_workspace_f64_rocm));
    run_kernel_case("test_symmetric_row_tiles<f32_t>(nk_dots_symmetric_f32_rocm)",
                    test_symmetric_row_tiles<f32_t, backend_type_>, nk_cap_rocm_k,
                    with_workspace(nk_dots_symmetric_f32_rocm, nk_dots_symmetric_workspace_f32_rocm),
                    with_workspace(nk_angulars_symmetric_f32_rocm, nk_angulars_symmetric_workspace_f32_rocm),
                    with_workspace(nk_euclideans_symmetric_f32_rocm, nk_euclideans_symmetric_workspace_f32_rocm));
    run_kernel_case("test_symmetric_row_tiles<bf16_t>(nk_dots_symmetric_bf16_rocm)",
                    test_symmetric_row_tiles<bf16_t, backend_type_>, nk_cap_rocm_k,
                    with_workspace(nk_dots_symmetric_bf16_rocm, nk_dots_symmetric_workspace_bf16_rocm),
                    with_workspace(nk_angulars_symmetric_bf16_rocm, nk_angulars_symmetric_workspace_bf16_rocm),
                    with_workspace(nk_euclideans_symmetric_bf16_rocm, nk_euclideans_symmetric_workspace_bf16_rocm));
#endif
#if NUMKONG_TARGET_CDNA3
    run_kernel_case("test_symmetric_row_tiles<bf16_t>(nk_dots_symmetric_bf16_cdna3)",
                    test_symmetric_row_tiles<bf16_t, backend_type_>, nk_cap_cdna3_k,
                    with_workspace(nk_dots_symmetric_bf16_cdna3, nk_dots_symmetric_workspace_bf16_cdna3),
                    with_workspace(nk_angulars_symmetric_bf16_cdna3, nk_angulars_symmetric_workspace_bf16_cdna3),
                    with_workspace(nk_euclideans_symmetric_bf16_cdna3, nk_euclideans_symmetric_workspace_bf16_cdna3));
    run_kernel_case("test_symmetric_row_tiles<e4m3_t>(nk_dots_symmetric_e4m3_cdna3)",
                    test_symmetric_row_tiles<e4m3_t, backend_type_>, nk_cap_cdna3_k,
                    with_workspace(nk_dots_symmetric_e4m3_cdna3, nk_dots_symmetric_workspace_e4m3_cdna3),
                    with_workspace(nk_angulars_symmetric_e4m3_cdna3, nk_angulars_symmetric_workspace_e4m3_cdna3),
                    with_workspace(nk_euclideans_symmetric_e4m3_cdna3, nk_euclideans_symmetric_workspace_e4m3_cdna3));
#endif
#if NUMKONG_TARGET_CDNA4
    run_kernel_case("test_symmetric_row_tiles<bf16_t>(nk_dots_symmetric_bf16_cdna4)",
                    test_symmetric_row_tiles<bf16_t, backend_type_>, nk_cap_cdna4_k,
                    with_workspace(nk_dots_symmetric_bf16_cdna4, nk_dots_symmetric_workspace_bf16_cdna4),
                    with_workspace(nk_angulars_symmetric_bf16_cdna4, nk_angulars_symmetric_workspace_bf16_cdna4),
                    with_workspace(nk_euclideans_symmetric_bf16_cdna4, nk_euclideans_symmetric_workspace_bf16_cdna4));
#endif
#if NUMKONG_TARGET_CDNA5
    run_kernel_case("test_symmetric_row_tiles<bf16_t>(nk_dots_symmetric_bf16_cdna5)",
                    test_symmetric_row_tiles<bf16_t, backend_type_>, nk_cap_cdna5_k,
                    with_workspace(nk_dots_symmetric_bf16_cdna5, nk_dots_symmetric_workspace_bf16_cdna5),
                    with_workspace(nk_angulars_symmetric_bf16_cdna5, nk_angulars_symmetric_workspace_bf16_cdna5),
                    with_workspace(nk_euclideans_symmetric_bf16_cdna5, nk_euclideans_symmetric_workspace_bf16_cdna5));
#endif
#endif
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_CROSS_DEVICE_HPP
