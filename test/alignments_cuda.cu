/**
 *  @file test/alignments_cuda.cu
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignment, warping, superposition and Warping-Procrustes on each vendor's baseline
 *      capability against the serial dispatch, on CUDA and, through an include that CMake
 *      generates, on ROCm as well.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

/*  The Warping-Procrustes warp entries come from the vendor's shapes header, whose exports the
 *  library already defines, so this unit switches them off. */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_ROCM
#define NUMKONG_TARGET_ROCM 0
#include "cross_device.hpp" // `device_packs`, `make_backend`

#if NUMKONG_ARCH_CUDA_
#include "numkong/shapes/cuda.cuh" // `nk_warpingprocrustes_warp_packed_f16_cuda_`
#endif
#if NUMKONG_ARCH_ROCM_
#include "numkong/shapes/rocm.cuh" // `nk_warpingprocrustes_warp_packed_f16_rocm_`
#endif

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_
static constexpr nk_capability_t alignments_capability_k = nk_cap_cuda_k;
using alignments_stream_t = cudaStream_t;
#endif
#if NUMKONG_ARCH_ROCM_
static constexpr nk_capability_t alignments_capability_k = nk_cap_rocm_k;
using alignments_stream_t = hipStream_t;
#endif

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

/** One random matrix through the device routine and the serial one. */
template <typename scalar_type_, typename backend_type_>
void check_alignments_device_case(error_stats_t &stats, backend_type_ &backend, auto workspace_query, auto alignment,
                                  auto warp, auto serial_workspace_query, auto serial_alignment, auto serial_warp,
                                  split_mix_generator_t &generator, alignments_device_case_t const &test_case) {
    using raw_t = typename scalar_type_::raw_t;
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    std::size_t const largest = 96;
    nk_workspace_t record;
    if (!stats.expect_status(workspace_query(largest, largest, &record, backend.stream))) return;
    auto matrix = make_vector<scalar_type_>(backend, largest * largest);
    auto begins = make_vector<nk::u32_t>(backend, largest), ends = make_vector<nk::u32_t>(backend, largest);
    auto path_rows = make_vector<nk::u32_t>(backend, 2 * largest),
         path_columns = make_vector<nk::u32_t>(backend, 2 * largest);
    auto counts = make_vector<nk::u64_t>(backend, 1);
    auto results = make_vector<f64_t>(backend, 1);
    auto workspace = make_vector<nk::byte_t>(backend, record.fastest_bytes);
    std::vector<nk_u32_t> serial_rows(2 * largest), serial_columns(2 * largest);
    nk_workspace_t baseline_record;
    if (!stats.expect_status(serial_workspace_query(largest, largest, &baseline_record, nullptr))) return;
    auto serial_workspace = make_vector<nk::byte_t>(baseline_record.fastest_bytes);
    raw_t *cells = matrix.raw_values_data();
    nk_u32_t *band_begins = begins.raw_values_data();
    nk_u32_t *band_ends = ends.raw_values_data();
    nk_u32_t *rows_out = path_rows.raw_values_data();
    nk_u32_t *columns_out = path_columns.raw_values_data();
    nk_size_t *count_out = reinterpret_cast<nk_size_t *>(counts.raw_values_data());
    nk_f64_t *result_out = results.raw_values_data();
    bool const warping = test_case.routine == alignments_device_routine_t::warping_k;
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
                     columns_out, rows + columns, count_out, result_out, workspace.data(), workspace.size_bytes());
    else
        backend.call(alignment, cells, rows, columns, columns * sizeof(raw_t), device_begins, device_ends, gap_open,
                     gap_extend, rows_out, columns_out, rows + columns, count_out, result_out, workspace.data(),
                     workspace.size_bytes());
    if (!stats.expect_status(backend.synchronize())) return;
    if (invalid) {
        stats.expect_true(std::isnan(*result_out) && *count_out == 0, "an invalid band on a device gave a number");
        return;
    }
    nk_size_t serial_count = 0;
    nk_f64_t serial_result = 0;
    nk_status_t const status =
        warping ? serial_warp(cells, rows, columns, columns * sizeof(raw_t), device_begins, device_ends,
                              serial_rows.data(), serial_columns.data(), rows + columns, &serial_count, &serial_result,
                              serial_workspace.data(), serial_workspace.size_bytes(), nullptr)
                : serial_alignment(cells, rows, columns, columns * sizeof(raw_t), device_begins, device_ends, gap_open,
                                   gap_extend, serial_rows.data(), serial_columns.data(), rows + columns, &serial_count,
                                   &serial_result, serial_workspace.data(), serial_workspace.size_bytes(), nullptr);
    if (!stats.expect_status(status)) return;
    stats.error_bound = nk_alignments_error_bound(scalar_type_::dtype(), rows, columns);
    stats.accumulate(f64_t(*result_out), tracked<f64_t>(f64_t(serial_result), (nk_f64_t)magnitude));
    bool same_path = *count_out == serial_count;
    for (std::size_t index = 0; same_path && index != serial_count; ++index)
        same_path = rows_out[index] == serial_rows[index] && columns_out[index] == serial_columns[index];
    stats.expect_true(same_path, "a device path left serial's");
}

/** A NaN cell on the device gives a NaN warping cost and no path, once. */
template <typename scalar_type_, typename backend_type_>
void check_alignments_device_nan(error_stats_t &stats, backend_type_ &backend, auto workspace_query, auto warp) {
    using raw_t = typename scalar_type_::raw_t;
    std::size_t const largest = 2;
    nk_workspace_t record;
    if (!stats.expect_status(workspace_query(largest, largest, &record, backend.stream))) return;
    auto matrix = make_vector<scalar_type_>(backend, largest * largest);
    auto path_rows = make_vector<nk::u32_t>(backend, 2 * largest),
         path_columns = make_vector<nk::u32_t>(backend, 2 * largest);
    auto counts = make_vector<nk::u64_t>(backend, 1);
    auto results = make_vector<f64_t>(backend, 1);
    auto workspace = make_vector<nk::byte_t>(backend, record.fastest_bytes);
    raw_t *cells = matrix.raw_values_data();
    nk_size_t *count_out = reinterpret_cast<nk_size_t *>(counts.raw_values_data());
    nk_f64_t *result_out = results.raw_values_data();
    for (std::size_t cell = 0; cell != 4; ++cell) cells[cell] = (raw_t)1;
    cells[0] = (raw_t)NAN;
    backend.call(warp, cells, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, path_rows.raw_values_data(),
                 path_columns.raw_values_data(), 4, count_out, result_out, workspace.data(), workspace.size_bytes());
    if (stats.expect_status(backend.synchronize()))
        stats.expect_true(std::isnan(*result_out) && *count_out == 0, "a NaN cell on a device gave a number");
}

/** Alignment and warping on the device against serial over random, banded and affine programs: the
 *  device sweeps each cell in serial's order, so scores and paths match within the program's bound
 *  and the paths pair for pair. A NaN cell and a band past the columns both give NaN. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_alignments_device(auto workspace_query, auto alignment, auto warp, auto serial_workspace_query,
                                     auto serial_alignment, auto serial_warp) {
    error_stats_t stats(comparison_family_t::bounded_k);
    backend_type_ backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<alignments_device_case_t> const cases = alignments_device_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        alignments_device_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_alignments_device_case<scalar_type_>(stats, backend, workspace_query, alignment, warp,
                                                   serial_workspace_query, serial_alignment, serial_warp, generator,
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

/** One random pair of clouds through the device superposition and the serial one. */
template <typename scalar_type_, typename backend_type_>
void check_superposition_device_case(error_stats_t &stats, backend_type_ &backend, auto superposition,
                                     auto serial_superposition, split_mix_generator_t &generator,
                                     superposition_device_case_t const &test_case) {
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
    nk_f64_t serial_rotation[9], serial_translation[3], serial_rmsd;
    if (!stats.expect_status(serial_superposition(a_points, points, b_points, points, a_indices, b_indices, pairs,
                                                  serial_rotation, serial_translation, &serial_rmsd, nullptr)))
        return;
    nk_f64_t const bound = nk_superposition_error_bound(scalar_type_::dtype(), pairs).magnitude;
    for (std::size_t cell = 0; cell != 9; ++cell)
        stats.accumulate_bounded(f64_t(rotation[cell]), serial_rotation[cell], bound);
    for (std::size_t axis = 0; axis != 3; ++axis)
        stats.accumulate_bounded(f64_t(rotation[9 + axis]), serial_translation[axis], 64 * bound);
    stats.accumulate_bounded(f64_t(rotation[12]), serial_rmsd, 16 * bound);
}

/** Superposition on the device against serial, within the superposition bound: the device sums the
 *  pairs in lanes, so only the order of its sums differs. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_superposition_device(auto superposition, auto serial_superposition) {
    error_stats_t stats(comparison_family_t::bounded_k);
    backend_type_ backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<superposition_device_case_t> const cases = superposition_device_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        superposition_device_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_superposition_device_case<scalar_type_>(stats, backend, superposition, serial_superposition, generator,
                                                      test_case);
    }
    return stats;
}

/** Fills @p results with the batched export's Warping-Procrustes distance between every pair of
 *  @p chains packs of up to @p largest points, and waits for it. */
template <auto workspace_query_, auto kernel_>
inline constexpr auto warpingprocrustes_batched =
    [](auto &backend, void const *const *packs, std::size_t chains, std::size_t largest, auto *results) noexcept {
        nk_workspace_t record;
        nk_status_t const status = workspace_query_(largest, largest, &record, backend.stream);
        if (status != nk_success_k) return status;
        auto workspace = make_vector<nk::byte_t>(backend, record.fastest_bytes);
        backend.call(kernel_, packs, chains, packs, chains, largest, largest, results, chains * sizeof(*results),
                     nullptr, workspace.data(), workspace.size_bytes());
        return backend.synchronize();
    };

/** Each block's warp scores pair @c blockIdx.x of @p chains packs, row pack by column pack,
 *  through @p entry_ over its own equal share of @p scratch . */
template <typename distance_type_, auto entry_>
__global__ void warpingprocrustes_warps_kernel_(void const *const *packs, std::size_t chains,
                                                std::span<nk::byte_t> scratch, distance_type_ *results) {
    unsigned const pair = blockIdx.x, lane = threadIdx.x;
    std::size_t const slot_bytes = scratch.size() / gridDim.x;
    distance_type_ const distance = entry_(packs[pair / chains], packs[pair % chains],
                                           scratch.data() + pair * slot_bytes, lane);
    if (lane == 0) results[pair] = distance;
}

/** Warping-Procrustes on the device against the serial dispatch on the same packs, within the
 *  kind's bound, empty and NaN chains included. @p score fills the distance between every pair
 *  of chains and waits for it. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_warpingprocrustes_device(auto score, auto serial_workspace_query, auto serial_kernel) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    // Three points at least keep the NaN coordinate inside the last chain
    std::size_t const largest = test_run.settings.shape_points > 3 ? test_run.settings.shape_points : 3, chains = 6;
    std::size_t const counts[chains] = {largest, largest * 5 / 8, largest, largest / 3, 0, largest * 7 / 8};
    nk::vector<scalar_type_> coordinates = make_vector<scalar_type_>(chains * largest * 3);
    fill_random(generator, coordinates);
    nk::tensor_span<scalar_type_, 3> const points {coordinates.values_data(), {chains, largest, 3}};
    points.operator[](5, 1, 1) = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::quiet_NaN());
    std::vector<std::span<scalar_type_ const>> clouds;
    for (std::size_t chain = 0; chain != chains; ++chain)
        clouds.emplace_back(points.row(chain).data(), counts[chain] * 3);
    auto const [packs, packs_status] = device_packs<scalar_type_, host_pack<scalar_type_>>(backend, clouds);
    if (!stats.expect_status(packs_status)) return stats;
    auto results = make_vector<distance_t>(backend, chains * chains);
    if (!stats.expect_status(score(backend, packs.data(), chains, largest, results.raw_values_data()))) return stats;
    nk_workspace_t serial_record;
    std::vector<raw_distance_t> expected(chains * chains);
    if (!stats.expect_status(serial_workspace_query(largest, largest, &serial_record, nullptr))) return stats;
    auto serial_workspace = make_vector<nk::byte_t>(serial_record.fastest_bytes);
    if (!stats.expect_status(serial_kernel(packs.data(), chains, packs.data(), chains, largest, largest,
                                           expected.data(), chains * sizeof(raw_distance_t), nullptr,
                                           serial_workspace.data(), serial_workspace.size_bytes(), nullptr)))
        return stats;
    nk_f64_t const spread = 16 * largest;
    nk_f64_t const bound = std::sqrt(nk_warpingprocrustes_error_bound(scalar_type_::dtype(), 2 * largest).magnitude) *
                           spread;
    for (std::size_t cell = 0; cell != chains * chains; ++cell)
        stats.accumulate_bounded(results[cell], (nk_f64_t)expected[cell], bound);
    return stats;
}

/** Scores every pair of @p chains packs on one warp or wavefront each through @p kernel on the
 *  stream of @p backend , each over its own @p scratch_bytes of scratch, and waits for it. */
template <typename distance_type_, typename backend_type_>
static nk_status_t warpingprocrustes_warps_(
    backend_type_ &backend, void (*kernel)(void const *const *, std::size_t, std::span<nk::byte_t>, distance_type_ *),
    std::size_t scratch_bytes, void const *const *packs, std::size_t chains, distance_type_ *results) noexcept {
    std::size_t const slot_bytes = nk_size_round_up_to_multiple_(scratch_bytes, 256);
    auto scratch = make_vector<nk::byte_t>(backend, chains * chains * slot_bytes);
    kernel<<<static_cast<unsigned>(chains * chains), 32, 0, reinterpret_cast<alignments_stream_t>(backend.stream)>>>(
        packs, chains, std::span<nk::byte_t> scratch, results);
    return backend.synchronize();
}

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_

nk_status_t warpingprocrustes_warps_f16_rocm(rocm_backend_t &backend, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f32_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f32_t, nk_warpingprocrustes_warp_packed_f16_rocm_>,
        nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(largest), packs, chains, results);
}

nk_status_t warpingprocrustes_warps_f32_rocm(rocm_backend_t &backend, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f64_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f64_t, nk_warpingprocrustes_warp_packed_f32_rocm_>,
        nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(largest), packs, chains, results);
}

void run_alignments_rocm_cases() {
    nk_capability_t const rocm = alignments_capability_k;
    run_kernel_case("test_alignments_device<f64_t, rocm_backend_t>", test_alignments_device<f64_t, rocm_backend_t>,
                    rocm, capability_best<alignments_capability_k, nk_alignment_workspace_f64_best>,
                    capability_best<alignments_capability_k, nk_alignment_f64_best>,
                    capability_best<alignments_capability_k, nk_warping_f64_best>,
                    cpu_best<nk_alignment_workspace_f64_best>, cpu_best<nk_alignment_f64_best>,
                    cpu_best<nk_warping_f64_best>);
    run_kernel_case("test_alignments_device<f32_t, rocm_backend_t>", test_alignments_device<f32_t, rocm_backend_t>,
                    rocm, capability_best<alignments_capability_k, nk_alignment_workspace_f32_best>,
                    capability_best<alignments_capability_k, nk_alignment_f32_best>,
                    capability_best<alignments_capability_k, nk_warping_f32_best>,
                    cpu_best<nk_alignment_workspace_f32_best>, cpu_best<nk_alignment_f32_best>,
                    cpu_best<nk_warping_f32_best>);
    run_kernel_case(
        "test_superposition_device<f64_t, rocm_backend_t>", test_superposition_device<f64_t, rocm_backend_t>, rocm,
        capability_best<alignments_capability_k, nk_superposition_f64_best>, cpu_best<nk_superposition_f64_best>);
    run_kernel_case(
        "test_superposition_device<f32_t, rocm_backend_t>", test_superposition_device<f32_t, rocm_backend_t>, rocm,
        capability_best<alignments_capability_k, nk_superposition_f32_best>, cpu_best<nk_superposition_f32_best>);
    run_kernel_case("test_warpingprocrustes_device<f32_t, rocm_backend_t>(warpingprocrustes_batched)",
                    test_warpingprocrustes_device<f32_t, rocm_backend_t>, rocm,
                    warpingprocrustes_batched<
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_workspace_f32_best>,
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_f32_best>>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("test_warpingprocrustes_device<f16_t, rocm_backend_t>(warpingprocrustes_batched)",
                    test_warpingprocrustes_device<f16_t, rocm_backend_t>, rocm,
                    warpingprocrustes_batched<
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_workspace_f16_best>,
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_f16_best>>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("test_warpingprocrustes_device<f32_t, rocm_backend_t>(warpingprocrustes_warps_f32_rocm)",
                    test_warpingprocrustes_device<f32_t, rocm_backend_t>, rocm, warpingprocrustes_warps_f32_rocm,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("test_warpingprocrustes_device<f16_t, rocm_backend_t>(warpingprocrustes_warps_f16_rocm)",
                    test_warpingprocrustes_device<f16_t, rocm_backend_t>, rocm, warpingprocrustes_warps_f16_rocm,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_f16_best>);
}

#endif // NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_CUDA_

nk_status_t warpingprocrustes_warps_f16_cuda(cuda_backend_t &backend, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f32_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f32_t, nk_warpingprocrustes_warp_packed_f16_cuda_>,
        nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(largest), packs, chains, results);
}

nk_status_t warpingprocrustes_warps_f32_cuda(cuda_backend_t &backend, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f64_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f64_t, nk_warpingprocrustes_warp_packed_f32_cuda_>,
        nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(largest), packs, chains, results);
}

void run_alignments_cuda_cases() {
    nk_capability_t const cuda = alignments_capability_k;
    run_kernel_case("test_alignments_device<f64_t, cuda_backend_t>", test_alignments_device<f64_t, cuda_backend_t>,
                    cuda, capability_best<alignments_capability_k, nk_alignment_workspace_f64_best>,
                    capability_best<alignments_capability_k, nk_alignment_f64_best>,
                    capability_best<alignments_capability_k, nk_warping_f64_best>,
                    cpu_best<nk_alignment_workspace_f64_best>, cpu_best<nk_alignment_f64_best>,
                    cpu_best<nk_warping_f64_best>);
    run_kernel_case("test_alignments_device<f32_t, cuda_backend_t>", test_alignments_device<f32_t, cuda_backend_t>,
                    cuda, capability_best<alignments_capability_k, nk_alignment_workspace_f32_best>,
                    capability_best<alignments_capability_k, nk_alignment_f32_best>,
                    capability_best<alignments_capability_k, nk_warping_f32_best>,
                    cpu_best<nk_alignment_workspace_f32_best>, cpu_best<nk_alignment_f32_best>,
                    cpu_best<nk_warping_f32_best>);
    run_kernel_case(
        "test_superposition_device<f64_t, cuda_backend_t>", test_superposition_device<f64_t, cuda_backend_t>, cuda,
        capability_best<alignments_capability_k, nk_superposition_f64_best>, cpu_best<nk_superposition_f64_best>);
    run_kernel_case(
        "test_superposition_device<f32_t, cuda_backend_t>", test_superposition_device<f32_t, cuda_backend_t>, cuda,
        capability_best<alignments_capability_k, nk_superposition_f32_best>, cpu_best<nk_superposition_f32_best>);
    run_kernel_case("test_warpingprocrustes_device<f32_t, cuda_backend_t>(warpingprocrustes_batched)",
                    test_warpingprocrustes_device<f32_t, cuda_backend_t>, cuda,
                    warpingprocrustes_batched<
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_workspace_f32_best>,
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_f32_best>>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("test_warpingprocrustes_device<f16_t, cuda_backend_t>(warpingprocrustes_batched)",
                    test_warpingprocrustes_device<f16_t, cuda_backend_t>, cuda,
                    warpingprocrustes_batched<
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_workspace_f16_best>,
                        capability_best<alignments_capability_k, nk_warpingprocrustes_packed_f16_best>>,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_f16_best>);
    run_kernel_case("test_warpingprocrustes_device<f32_t, cuda_backend_t>(warpingprocrustes_warps_f32_cuda)",
                    test_warpingprocrustes_device<f32_t, cuda_backend_t>, cuda, warpingprocrustes_warps_f32_cuda,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>,
                    cpu_best<nk_warpingprocrustes_packed_f32_best>);
    run_kernel_case("test_warpingprocrustes_device<f16_t, cuda_backend_t>(warpingprocrustes_warps_f16_cuda)",
                    test_warpingprocrustes_device<f16_t, cuda_backend_t>, cuda, warpingprocrustes_warps_f16_cuda,
                    cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>,
                    cpu_best<nk_warpingprocrustes_packed_f16_best>);
}

#endif // NUMKONG_ARCH_CUDA_
#if !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)
void run_alignments_cuda_cases() {}
#endif // !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)

} // namespace ashvardanian::numkong::test
