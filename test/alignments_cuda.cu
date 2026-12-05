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
#endif
#if NUMKONG_ARCH_ROCM_
static constexpr nk_capability_t alignments_capability_k = nk_cap_rocm_k;
#endif

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

/** The dispatch point @p best_ over this vendor's baseline capability alone. */
template <auto best_>
static constexpr auto alignments_best =
    [](auto... arguments) noexcept { return call_best<best_>(alignments_capability_k, arguments...); };

/** Alignment and warping on the device against serial over random, banded and affine programs: the
 *  device sweeps each cell in serial's order, so scores and paths match within the program's bound
 *  and the paths pair for pair. A NaN cell and a band past the columns both give NaN. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_alignments_device() {
    using raw_t = typename scalar_type_::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    std::size_t const largest = 96;
    nk_workspace_t record;
    stats.expect_status(alignments_best<nk_alignment_workspace_f64_best>(largest, largest, &record, backend.stream));
    auto matrix = make_vector<scalar_type_>(backend, largest * largest);
    auto begins = make_vector<nk::u32_t>(backend, largest), ends = make_vector<nk::u32_t>(backend, largest);
    auto path_rows = make_vector<nk::u32_t>(backend, 2 * largest),
         path_columns = make_vector<nk::u32_t>(backend, 2 * largest);
    auto counts = make_vector<nk::u64_t>(backend, 1);
    auto results = make_vector<f64_t>(backend, 1);
    auto workspace = make_vector<nk::u8_t>(backend, record.fastest_bytes + nk_default_alignment_k);
    void *aligned = (void *)(((std::uintptr_t)workspace.raw_values_data() + nk_default_alignment_k - 1) &
                             ~(std::uintptr_t)(nk_default_alignment_k - 1));
    std::vector<nk_u32_t> serial_rows(2 * largest), serial_columns(2 * largest);
    nk_workspace_t baseline_record;
    stats.expect_status(cpu_best<nk_alignment_workspace_f64_best>(largest, largest, &baseline_record, nullptr));
    std::vector<nk_u8_t> serial_workspace(baseline_record.fastest_bytes + nk_default_alignment_k);
    void *serial_aligned = (void *)(((std::uintptr_t)serial_workspace.data() + nk_default_alignment_k - 1) &
                                    ~(std::uintptr_t)(nk_default_alignment_k - 1));
    raw_t *cells = reinterpret_cast<raw_t *>(matrix.raw_values_data());
    nk_u32_t *band_begins = reinterpret_cast<nk_u32_t *>(begins.raw_values_data());
    nk_u32_t *band_ends = reinterpret_cast<nk_u32_t *>(ends.raw_values_data());
    nk_u32_t *rows_out = reinterpret_cast<nk_u32_t *>(path_rows.raw_values_data());
    nk_u32_t *columns_out = reinterpret_cast<nk_u32_t *>(path_columns.raw_values_data());
    nk_size_t *count_out = reinterpret_cast<nk_size_t *>(counts.raw_values_data());
    nk_f64_t *result_out = reinterpret_cast<nk_f64_t *>(results.raw_values_data());
    for (std::size_t trial = 0; trial != 48; ++trial) {
        std::size_t const rows = 1 + generator() % largest, columns = 1 + generator() % largest;
        bool const warping = trial & 1, banded = trial % 3 == 0, invalid = trial % 17 == 9;
        nk_f64_t const gap_open = trial % 4 < 2 ? 0.6 : 0.5, gap_extend = trial % 4 == 0 ? 0 : 0.125;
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
        if (invalid) band_ends[rows / 2] = (nk_u32_t)columns + 1;
        nk_u32_t const *device_begins = banded || invalid ? band_begins : nullptr;
        nk_u32_t const *device_ends = banded || invalid ? band_ends : nullptr;
        if constexpr (std::is_same_v<raw_t, nk_f64_t>) {
            if (warping)
                backend.call(alignments_best<nk_warping_f64_best>, cells, rows, columns, columns * sizeof(raw_t),
                             device_begins, device_ends, rows_out, columns_out, rows + columns, count_out, result_out,
                             aligned, record.fastest_bytes);
            else
                backend.call(alignments_best<nk_alignment_f64_best>, cells, rows, columns, columns * sizeof(raw_t),
                             device_begins, device_ends, gap_open, gap_extend, rows_out, columns_out, rows + columns,
                             count_out, result_out, aligned, record.fastest_bytes);
        }
        else {
            if (warping)
                backend.call(alignments_best<nk_warping_f32_best>, cells, rows, columns, columns * sizeof(raw_t),
                             device_begins, device_ends, rows_out, columns_out, rows + columns, count_out, result_out,
                             aligned, record.fastest_bytes);
            else
                backend.call(alignments_best<nk_alignment_f32_best>, cells, rows, columns, columns * sizeof(raw_t),
                             device_begins, device_ends, gap_open, gap_extend, rows_out, columns_out, rows + columns,
                             count_out, result_out, aligned, record.fastest_bytes);
        }
        if (!stats.expect_status(backend.synchronize())) return stats;
        if (invalid) {
            stats.expect_true(std::isnan(*result_out) && *count_out == 0, "an invalid band on a device gave a number");
            continue;
        }
        nk_size_t serial_count = 0;
        nk_f64_t serial_result = 0;
        nk_size_t const serial_bytes = baseline_record.fastest_bytes;
        if constexpr (std::is_same_v<raw_t, nk_f64_t>)
            stats.expect_status(
                warping ? cpu_best<nk_warping_f64_best>(cells, rows, columns, columns * sizeof(raw_t), device_begins,
                                                        device_ends, serial_rows.data(), serial_columns.data(),
                                                        rows + columns, &serial_count, &serial_result, serial_aligned,
                                                        serial_bytes, nullptr)
                        : cpu_best<nk_alignment_f64_best>(cells, rows, columns, columns * sizeof(raw_t), device_begins,
                                                          device_ends, gap_open, gap_extend, serial_rows.data(),
                                                          serial_columns.data(), rows + columns, &serial_count,
                                                          &serial_result, serial_aligned, serial_bytes, nullptr));
        else
            stats.expect_status(
                warping ? cpu_best<nk_warping_f32_best>(cells, rows, columns, columns * sizeof(raw_t), device_begins,
                                                        device_ends, serial_rows.data(), serial_columns.data(),
                                                        rows + columns, &serial_count, &serial_result, serial_aligned,
                                                        serial_bytes, nullptr)
                        : cpu_best<nk_alignment_f32_best>(cells, rows, columns, columns * sizeof(raw_t), device_begins,
                                                          device_ends, gap_open, gap_extend, serial_rows.data(),
                                                          serial_columns.data(), rows + columns, &serial_count,
                                                          &serial_result, serial_aligned, serial_bytes, nullptr));
        nk_error_bound_t const bound = nk_alignments_error_bound(scalar_type_::dtype(), rows, columns);
        stats.accumulate_bounded(f64_t(*result_out), serial_result,
                                 bound.relative * std::fabs(serial_result) + bound.magnitude * (nk_f64_t)magnitude);
        bool same_path = *count_out == serial_count;
        for (std::size_t index = 0; same_path && index != serial_count; ++index)
            same_path = rows_out[index] == serial_rows[index] && columns_out[index] == serial_columns[index];
        stats.expect_true(same_path, "a device path left serial's");
    }
    cells[0] = (raw_t)NAN;
    if constexpr (std::is_same_v<raw_t, nk_f64_t>)
        backend.call(alignments_best<nk_warping_f64_best>, cells, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, rows_out,
                     columns_out, 4, count_out, result_out, aligned, record.fastest_bytes);
    else
        backend.call(alignments_best<nk_warping_f32_best>, cells, 2, 2, 2 * sizeof(raw_t), nullptr, nullptr, rows_out,
                     columns_out, 4, count_out, result_out, aligned, record.fastest_bytes);
    if (stats.expect_status(backend.synchronize()))
        stats.expect_true(std::isnan(*result_out) && *count_out == 0, "a NaN cell on a device gave a number");
    return stats;
}

/** Superposition on the device against serial, within the superposition bound: the device sums the
 *  pairs in lanes, so only the order of its sums differs. */
template <typename scalar_type_, typename backend_type_>
error_stats_t test_superposition_device() {
    using raw_t = typename scalar_type_::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::size_t const points = 200;
    auto a = make_vector<scalar_type_>(backend, points * 3), b = make_vector<scalar_type_>(backend, points * 3);
    auto pairs_a = make_vector<nk::u32_t>(backend, points), pairs_b = make_vector<nk::u32_t>(backend, points);
    auto outputs = make_vector<f64_t>(backend, 13);
    raw_t *a_points = reinterpret_cast<raw_t *>(a.raw_values_data()),
          *b_points = reinterpret_cast<raw_t *>(b.raw_values_data());
    nk_u32_t *a_indices = reinterpret_cast<nk_u32_t *>(pairs_a.raw_values_data());
    nk_u32_t *b_indices = reinterpret_cast<nk_u32_t *>(pairs_b.raw_values_data());
    nk_f64_t *rotation = reinterpret_cast<nk_f64_t *>(outputs.raw_values_data());
    for (std::size_t trial = 0; trial != 24; ++trial) {
        std::size_t const pairs = trial ? 3 + generator() % (points - 3) : 0;
        for (std::size_t index = 0; index != points * 3; ++index)
            a_points[index] = (raw_t)(normal(generator) * 4), b_points[index] = (raw_t)(normal(generator) * 4);
        for (std::size_t index = 0; index != pairs; ++index)
            a_indices[index] = (nk_u32_t)(generator() % points), b_indices[index] = a_indices[index];
        for (std::size_t index = 0; index != points * 3; ++index)
            b_points[index] = (raw_t)((nk_f64_t)a_points[(index + 1) % (points * 3)] * 0.9 + normal(generator) * 0.1);
        if constexpr (std::is_same_v<raw_t, nk_f64_t>)
            backend.call(alignments_best<nk_superposition_f64_best>, a_points, points, b_points, points, a_indices,
                         b_indices, pairs, rotation, rotation + 9, rotation + 12);
        else
            backend.call(alignments_best<nk_superposition_f32_best>, a_points, points, b_points, points, a_indices,
                         b_indices, pairs, rotation, rotation + 9, rotation + 12);
        if (!stats.expect_status(backend.synchronize())) return stats;
        nk_f64_t serial_rotation[9], serial_translation[3], serial_rmsd;
        if constexpr (std::is_same_v<raw_t, nk_f64_t>)
            stats.expect_status(cpu_best<nk_superposition_f64_best>(a_points, points, b_points, points, a_indices,
                                                                    b_indices, pairs, serial_rotation,
                                                                    serial_translation, &serial_rmsd, nullptr));
        else
            stats.expect_status(cpu_best<nk_superposition_f32_best>(a_points, points, b_points, points, a_indices,
                                                                    b_indices, pairs, serial_rotation,
                                                                    serial_translation, &serial_rmsd, nullptr));
        nk_f64_t const bound = nk_superposition_error_bound(scalar_type_::dtype(), pairs).magnitude;
        for (std::size_t cell = 0; cell != 9; ++cell)
            stats.accumulate_bounded(f64_t(rotation[cell]), serial_rotation[cell], bound);
        for (std::size_t axis = 0; axis != 3; ++axis)
            stats.accumulate_bounded(f64_t(rotation[9 + axis]), serial_translation[axis], 64 * bound);
        stats.accumulate_bounded(f64_t(rotation[12]), serial_rmsd, 16 * bound);
    }
    return stats;
}

/** Fills @p results with the batched export's Warping-Procrustes distance between every pair of
 *  @p chains packs of up to @p largest points, and waits for it. */
template <typename scalar_type_, typename backend_type_>
nk_status_t warpingprocrustes_batched(backend_type_ &backend, void const *const *packs, std::size_t chains,
                                      std::size_t largest,
                                      typename scalar_type_::shapes_distance_t::raw_t *results) noexcept {
    nk_workspace_t record;
    nk_status_t status;
    if constexpr (std::is_same_v<scalar_type_, f16_t>)
        status = alignments_best<nk_warpingprocrustes_packed_workspace_f16_best>(largest, largest, &record,
                                                                                 backend.stream);
    else
        status = alignments_best<nk_warpingprocrustes_packed_workspace_f32_best>(largest, largest, &record,
                                                                                 backend.stream);
    if (status != nk_success_k) return status;
    auto workspace = make_vector<nk::u8_t>(backend, record.fastest_bytes + nk_default_alignment_k);
    void *aligned = (void *)(((std::uintptr_t)workspace.raw_values_data() + nk_default_alignment_k - 1) &
                             ~(std::uintptr_t)(nk_default_alignment_k - 1));
    if constexpr (std::is_same_v<scalar_type_, f16_t>)
        backend.call(alignments_best<nk_warpingprocrustes_packed_f16_best>, packs, chains, packs, chains, largest,
                     largest, results, chains * sizeof(*results), nullptr, aligned, record.fastest_bytes);
    else
        backend.call(alignments_best<nk_warpingprocrustes_packed_f32_best>, packs, chains, packs, chains, largest,
                     largest, results, chains * sizeof(*results), nullptr, aligned, record.fastest_bytes);
    return backend.synchronize();
}

/** Each block's warp scores pair @c blockIdx.x of @p chains packs, row pack by column pack,
 *  through the warp entry @p entry_ over its own @p scratch_bytes of @p scratch . */
template <typename distance_type_, auto entry_>
__global__ void warpingprocrustes_warps_kernel_(void const *const *packs, std::size_t chains, unsigned char *scratch,
                                                std::size_t scratch_bytes, distance_type_ *results) {
    unsigned const pair = blockIdx.x, lane = threadIdx.x;
    distance_type_ const distance = entry_(packs[pair / chains], packs[pair % chains], scratch + pair * scratch_bytes,
                                           lane);
    if (lane == 0) results[pair] = distance;
}

/** Warping-Procrustes on the device against the serial dispatch on the same packs, within the
 *  kind's bound, empty and NaN chains included. @p score_ fills the distance between every pair
 *  of chains and waits for it. */
template <typename scalar_type_, typename backend_type_, auto score_>
error_stats_t test_warpingprocrustes_device() {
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
    coordinates[5 * largest * 3 + 4] = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::quiet_NaN());
    std::vector<std::span<scalar_type_ const>> clouds;
    for (std::size_t chain = 0; chain != chains; ++chain)
        clouds.push_back(std::span<scalar_type_ const>(coordinates.data() + chain * largest * 3, counts[chain] * 3));
    auto const [packs, packs_status] = device_packs<scalar_type_, host_pack<scalar_type_>>(backend, clouds);
    stats.expect_status(packs_status);
    auto results = make_vector<distance_t>(backend, chains * chains);
    if (!stats.expect_status(score_(backend, packs.data(), chains, largest, results.raw_values_data()))) return stats;
    nk_workspace_t serial_record;
    std::vector<raw_distance_t> expected(chains * chains);
    if constexpr (std::is_same_v<scalar_type_, f16_t>)
        stats.expect_status(
            cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>(largest, largest, &serial_record, nullptr));
    else
        stats.expect_status(
            cpu_best<nk_warpingprocrustes_packed_workspace_f32_best>(largest, largest, &serial_record, nullptr));
    std::vector<nk_u8_t> serial_workspace(serial_record.fastest_bytes + nk_default_alignment_k);
    void *serial_aligned = (void *)(((std::uintptr_t)serial_workspace.data() + nk_default_alignment_k - 1) &
                                    ~(std::uintptr_t)(nk_default_alignment_k - 1));
    if constexpr (std::is_same_v<scalar_type_, f16_t>)
        stats.expect_status(cpu_best<nk_warpingprocrustes_packed_f16_best>(
            packs.data(), chains, packs.data(), chains, largest, largest, expected.data(),
            chains * sizeof(raw_distance_t), nullptr, serial_aligned, serial_record.fastest_bytes, nullptr));
    else
        stats.expect_status(cpu_best<nk_warpingprocrustes_packed_f32_best>(
            packs.data(), chains, packs.data(), chains, largest, largest, expected.data(),
            chains * sizeof(raw_distance_t), nullptr, serial_aligned, serial_record.fastest_bytes, nullptr));
    nk_f64_t const spread = 16 * largest;
    nk_f64_t const bound = std::sqrt(nk_warpingprocrustes_error_bound(scalar_type_::dtype(), 2 * largest).magnitude) *
                           spread;
    for (std::size_t cell = 0; cell != chains * chains; ++cell)
        stats.accumulate_bounded(results[cell], (nk_f64_t)expected[cell], bound);
    return stats;
}

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#if NUMKONG_ARCH_ROCM_

/** Scores every pair of @p chains packs on one wavefront each through @p kernel , each over its
 *  own @p scratch_bytes of scratch, and waits for it. */
template <typename distance_type_>
nk_status_t warpingprocrustes_warps_rocm_(void (*kernel)(void const *const *, std::size_t, unsigned char *, std::size_t,
                                                         distance_type_ *),
                                          std::size_t scratch_bytes, void const *const *packs, std::size_t chains,
                                          distance_type_ *results) noexcept {
    std::size_t const slot_bytes = nk_size_round_up_to_multiple_(scratch_bytes, 256);
    unsigned char *scratch = nullptr;
    if (hipMalloc(&scratch, chains * chains * slot_bytes) != hipSuccess) return nk_bad_alloc_k;
    kernel<<<static_cast<unsigned>(chains * chains), 32>>>(packs, chains, scratch, slot_bytes, results);
    bool const finished = hipDeviceSynchronize() == hipSuccess;
    static_cast<void>(hipFree(scratch));
    return finished ? nk_success_k : nk_missing_gpu_k;
}

nk_status_t warpingprocrustes_warps_f16_rocm(rocm_backend_t &, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f32_t *results) noexcept {
    return warpingprocrustes_warps_rocm_(
        warpingprocrustes_warps_kernel_<nk_f32_t, nk_warpingprocrustes_warp_packed_f16_rocm_>,
        nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(largest), packs, chains, results);
}

nk_status_t warpingprocrustes_warps_f32_rocm(rocm_backend_t &, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f64_t *results) noexcept {
    return warpingprocrustes_warps_rocm_(
        warpingprocrustes_warps_kernel_<nk_f64_t, nk_warpingprocrustes_warp_packed_f32_rocm_>,
        nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(largest), packs, chains, results);
}

void run_alignments_rocm_cases() {
    auto const rocm = nk_cap_rocm_k;
    run_kernel_case("test_alignments_device<f64_t, rocm_backend_t>", test_alignments_device<f64_t, rocm_backend_t>,
                    rocm);
    run_kernel_case("test_alignments_device<f32_t, rocm_backend_t>", test_alignments_device<f32_t, rocm_backend_t>,
                    rocm);
    run_kernel_case("test_superposition_device<f64_t, rocm_backend_t>",
                    test_superposition_device<f64_t, rocm_backend_t>, rocm);
    run_kernel_case("test_superposition_device<f32_t, rocm_backend_t>",
                    test_superposition_device<f32_t, rocm_backend_t>, rocm);
    run_kernel_case(
        "test_warpingprocrustes_device<f32_t, rocm_backend_t>(warpingprocrustes_batched)",
        test_warpingprocrustes_device<f32_t, rocm_backend_t, warpingprocrustes_batched<f32_t, rocm_backend_t>>, rocm);
    run_kernel_case(
        "test_warpingprocrustes_device<f16_t, rocm_backend_t>(warpingprocrustes_batched)",
        test_warpingprocrustes_device<f16_t, rocm_backend_t, warpingprocrustes_batched<f16_t, rocm_backend_t>>, rocm);
    run_kernel_case("test_warpingprocrustes_device<f32_t, rocm_backend_t>(warpingprocrustes_warps_f32_rocm)",
                    test_warpingprocrustes_device<f32_t, rocm_backend_t, warpingprocrustes_warps_f32_rocm>, rocm);
    run_kernel_case("test_warpingprocrustes_device<f16_t, rocm_backend_t>(warpingprocrustes_warps_f16_rocm)",
                    test_warpingprocrustes_device<f16_t, rocm_backend_t, warpingprocrustes_warps_f16_rocm>, rocm);
}

#endif // NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_CUDA_

/** Scores every pair of @p chains packs on one warp each through @p kernel , each over its own
 *  @p scratch_bytes of scratch, and waits for it. */
template <typename distance_type_>
nk_status_t warpingprocrustes_warps_cuda_(void (*kernel)(void const *const *, std::size_t, unsigned char *, std::size_t,
                                                         distance_type_ *),
                                          std::size_t scratch_bytes, void const *const *packs, std::size_t chains,
                                          distance_type_ *results) noexcept {
    std::size_t const slot_bytes = nk_size_round_up_to_multiple_(scratch_bytes, 256);
    unsigned char *scratch = nullptr;
    if (cudaMalloc(&scratch, chains * chains * slot_bytes) != cudaSuccess) return nk_bad_alloc_k;
    kernel<<<static_cast<unsigned>(chains * chains), 32>>>(packs, chains, scratch, slot_bytes, results);
    bool const finished = cudaDeviceSynchronize() == cudaSuccess;
    static_cast<void>(cudaFree(scratch));
    return finished ? nk_success_k : nk_missing_gpu_k;
}

nk_status_t warpingprocrustes_warps_f16_cuda(cuda_backend_t &, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f32_t *results) noexcept {
    return warpingprocrustes_warps_cuda_(
        warpingprocrustes_warps_kernel_<nk_f32_t, nk_warpingprocrustes_warp_packed_f16_cuda_>,
        nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(largest), packs, chains, results);
}

nk_status_t warpingprocrustes_warps_f32_cuda(cuda_backend_t &, void const *const *packs, std::size_t chains,
                                             std::size_t largest, nk_f64_t *results) noexcept {
    return warpingprocrustes_warps_cuda_(
        warpingprocrustes_warps_kernel_<nk_f64_t, nk_warpingprocrustes_warp_packed_f32_cuda_>,
        nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(largest), packs, chains, results);
}

void run_alignments_cuda_cases() {
    auto const cuda = nk_cap_cuda_k;
    run_kernel_case("test_alignments_device<f64_t, cuda_backend_t>", test_alignments_device<f64_t, cuda_backend_t>,
                    cuda);
    run_kernel_case("test_alignments_device<f32_t, cuda_backend_t>", test_alignments_device<f32_t, cuda_backend_t>,
                    cuda);
    run_kernel_case("test_superposition_device<f64_t, cuda_backend_t>",
                    test_superposition_device<f64_t, cuda_backend_t>, cuda);
    run_kernel_case("test_superposition_device<f32_t, cuda_backend_t>",
                    test_superposition_device<f32_t, cuda_backend_t>, cuda);
    run_kernel_case(
        "test_warpingprocrustes_device<f32_t, cuda_backend_t>(warpingprocrustes_batched)",
        test_warpingprocrustes_device<f32_t, cuda_backend_t, warpingprocrustes_batched<f32_t, cuda_backend_t>>, cuda);
    run_kernel_case(
        "test_warpingprocrustes_device<f16_t, cuda_backend_t>(warpingprocrustes_batched)",
        test_warpingprocrustes_device<f16_t, cuda_backend_t, warpingprocrustes_batched<f16_t, cuda_backend_t>>, cuda);
    run_kernel_case("test_warpingprocrustes_device<f32_t, cuda_backend_t>(warpingprocrustes_warps_f32_cuda)",
                    test_warpingprocrustes_device<f32_t, cuda_backend_t, warpingprocrustes_warps_f32_cuda>, cuda);
    run_kernel_case("test_warpingprocrustes_device<f16_t, cuda_backend_t>(warpingprocrustes_warps_f16_cuda)",
                    test_warpingprocrustes_device<f16_t, cuda_backend_t, warpingprocrustes_warps_f16_cuda>, cuda);
}

#endif // NUMKONG_ARCH_CUDA_
#if !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)
void run_alignments_cuda_cases() {}
#endif // !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)

} // namespace ashvardanian::numkong::test
