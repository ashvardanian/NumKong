/**
 *  @file test/alignments_metal.cpp
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief Alignment, warping, superposition and Warping-Procrustes on the Metal baseline against
 *      the serial dispatch.
 *
 *  Apple GPUs have no @c f64 , so every program here reduces in @c f32 , and the bounds are those
 *  of @c f32 sums over the same terms.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "cross_device.hpp" // `device_packs`, `make_backend`

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_METAL_

/** γ(n) of @c f32 arithmetic, the Metal programs' reduction type. */
inline nk_f64_t alignments_metal_gamma(std::size_t terms) noexcept {
    return nk_error_gamma_((nk_f64_t)terms, nk_accumulation_error_bound(nk_f32_k));
}

/** Alignment and warping of @c f32 cells on Metal against serial: scores within @c f32 sums over
 *  the matrix's magnitude, monotone paths, and NaN for a NaN cell or a band past the columns. */
error_stats_t test_alignments_metal() {
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<metal_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    std::size_t const largest = 96;
    nk_workspace_t record;
    stats.expect_status(
        capability_best<nk_cap_metal_k, nk_alignment_workspace_f32_best>(largest, largest, &record, backend.stream));
    auto matrix = make_vector<f32_t>(backend, largest * largest);
    auto begins = make_vector<nk::u32_t>(backend, largest), ends = make_vector<nk::u32_t>(backend, largest);
    auto path_rows = make_vector<nk::u32_t>(backend, 2 * largest);
    auto path_columns = make_vector<nk::u32_t>(backend, 2 * largest);
    auto counts = make_vector<nk::u64_t>(backend, 1);
    auto results = make_vector<f64_t>(backend, 1);
    auto workspace = make_vector<std::byte>(backend, record.fastest_bytes);
    nk_f32_t *cells = matrix.raw_values_data();
    nk_u32_t *band_begins = reinterpret_cast<nk_u32_t *>(begins.raw_values_data());
    nk_u32_t *band_ends = reinterpret_cast<nk_u32_t *>(ends.raw_values_data());
    nk_u32_t *rows_out = reinterpret_cast<nk_u32_t *>(path_rows.raw_values_data());
    nk_u32_t *columns_out = reinterpret_cast<nk_u32_t *>(path_columns.raw_values_data());
    nk_size_t *count_out = reinterpret_cast<nk_size_t *>(counts.raw_values_data());
    nk_f64_t *result_out = reinterpret_cast<nk_f64_t *>(results.raw_values_data());
    void *memory = static_cast<void *>(workspace.raw_values_data());
    std::vector<nk_u32_t> serial_rows(2 * largest), serial_columns(2 * largest);
    nk_workspace_t baseline_record;
    stats.expect_status(cpu_best<nk_alignment_workspace_f32_best>(largest, largest, &baseline_record, nullptr));
    std::vector<nk_u8_t> serial_workspace(baseline_record.fastest_bytes + nk_default_alignment_k);
    void *serial_aligned = (void *)(((std::uintptr_t)serial_workspace.data() + nk_default_alignment_k - 1) &
                                    ~(std::uintptr_t)(nk_default_alignment_k - 1));
    for (std::size_t trial = 0; trial != 32; ++trial) {
        std::size_t const rows = 1 + generator() % largest, columns = 1 + generator() % largest;
        bool const warping = trial & 1, banded = trial % 3 == 0, invalid = trial % 13 == 7;
        nk_f64_t const gap_open = trial % 4 < 2 ? 0.6 : 0.5, gap_extend = trial % 4 == 0 ? 0 : 0.125;
        nk_f64_t magnitude = 0;
        for (std::size_t cell = 0; cell != rows * columns; ++cell) {
            nk_f64_t const value = warping ? std::fabs(uniform(generator)) : uniform(generator);
            cells[cell] = (nk_f32_t)value, magnitude += std::fabs((nk_f64_t)cells[cell]);
        }
        for (std::size_t row = 0; row != rows; ++row) {
            std::size_t const center = row * columns / rows;
            band_begins[row] = (nk_u32_t)(center > 6 ? center - 6 : 0);
            band_ends[row] = (nk_u32_t)nk::min_of(center + 7, columns);
        }
        if (invalid) band_ends[rows / 2] = (nk_u32_t)columns + 1;
        nk_u32_t const *device_begins = banded || invalid ? band_begins : nullptr;
        nk_u32_t const *device_ends = banded || invalid ? band_ends : nullptr;
        if (warping)
            backend.call(capability_best<nk_cap_metal_k, nk_warping_f32_best>, cells, rows, columns,
                         columns * sizeof(nk_f32_t), device_begins, device_ends, rows_out, columns_out, rows + columns,
                         count_out, result_out, memory, record.fastest_bytes);
        else
            backend.call(capability_best<nk_cap_metal_k, nk_alignment_f32_best>, cells, rows, columns,
                         columns * sizeof(nk_f32_t), device_begins, device_ends, gap_open, gap_extend, rows_out,
                         columns_out, rows + columns, count_out, result_out, memory, record.fastest_bytes);
        if (!stats.expect_status(backend.synchronize())) return stats;
        if (invalid) {
            stats.expect_true(std::isnan(*result_out) && *count_out == 0, "an invalid band on Metal gave a number");
            continue;
        }
        nk_size_t serial_count = 0;
        nk_f64_t serial_result = 0;
        stats.expect_status(
            warping ? cpu_best<nk_warping_f32_best>(cells, rows, columns, columns * sizeof(nk_f32_t), device_begins,
                                                    device_ends, serial_rows.data(), serial_columns.data(),
                                                    rows + columns, &serial_count, &serial_result, serial_aligned,
                                                    baseline_record.fastest_bytes, nullptr)
                    : cpu_best<nk_alignment_f32_best>(
                          cells, rows, columns, columns * sizeof(nk_f32_t), device_begins, device_ends, gap_open,
                          gap_extend, serial_rows.data(), serial_columns.data(), rows + columns, &serial_count,
                          &serial_result, serial_aligned, baseline_record.fastest_bytes, nullptr));
        nk_f64_t const bound = nk_accumulation_error_bound(nk_f32_k) * std::fabs(serial_result) +
                               alignments_metal_gamma(rows + columns) *
                                   (magnitude + rows * columns * (gap_open + gap_extend));
        stats.accumulate_bounded(f64_t(*result_out), serial_result, bound);
        for (std::size_t index = 1; index < *count_out; ++index)
            stats.expect_true(rows_out[index] >= rows_out[index - 1] && columns_out[index] >= columns_out[index - 1],
                              "a Metal path stepped backwards");
    }
    cells[0] = std::numeric_limits<nk_f32_t>::quiet_NaN();
    backend.call(capability_best<nk_cap_metal_k, nk_warping_f32_best>, cells, 2, 2, 2 * sizeof(nk_f32_t), nullptr,
                 nullptr, rows_out, columns_out, 4, count_out, result_out, memory, record.fastest_bytes);
    if (stats.expect_status(backend.synchronize()))
        stats.expect_true(std::isnan(*result_out) && *count_out == 0, "a NaN cell on Metal gave a number");
    return stats;
}

/** Superposition of @c f32 chains on Metal against serial, within @c f32 sums over the pairs. */
error_stats_t test_superposition_metal() {
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<metal_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::size_t const points = 200;
    auto a = make_vector<f32_t>(backend, points * 3), b = make_vector<f32_t>(backend, points * 3);
    auto pairs_a = make_vector<nk::u32_t>(backend, points), pairs_b = make_vector<nk::u32_t>(backend, points);
    auto outputs = make_vector<f64_t>(backend, 13);
    nk_f32_t *a_points = a.raw_values_data(), *b_points = b.raw_values_data();
    nk_u32_t *a_indices = reinterpret_cast<nk_u32_t *>(pairs_a.raw_values_data());
    nk_u32_t *b_indices = reinterpret_cast<nk_u32_t *>(pairs_b.raw_values_data());
    nk_f64_t *rotation = reinterpret_cast<nk_f64_t *>(outputs.raw_values_data());
    for (std::size_t trial = 0; trial != 16; ++trial) {
        std::size_t const pairs = trial ? 3 + generator() % (points - 3) : 0;
        for (std::size_t index = 0; index != points * 3; ++index) a_points[index] = (nk_f32_t)(normal(generator) * 4);
        for (std::size_t index = 0; index != points * 3; ++index)
            b_points[index] = (nk_f32_t)(a_points[(index + 1) % (points * 3)] * 0.9 + normal(generator) * 0.1);
        for (std::size_t index = 0; index != pairs; ++index)
            a_indices[index] = (nk_u32_t)(generator() % points), b_indices[index] = a_indices[index];
        backend.call(capability_best<nk_cap_metal_k, nk_superposition_f32_best>, a_points, points, b_points, points,
                     a_indices, b_indices, pairs, rotation, rotation + 9, rotation + 12);
        if (!stats.expect_status(backend.synchronize())) return stats;
        nk_f64_t serial_rotation[9], serial_translation[3], serial_rmsd;
        stats.expect_status(cpu_best<nk_superposition_f32_best>(a_points, points, b_points, points, a_indices,
                                                                b_indices, pairs, serial_rotation, serial_translation,
                                                                &serial_rmsd, nullptr));
        // Metal reduces in F32 where the family reduces in F64, so each rounding takes F32's unit
        nk_f64_t const bound = nk_superposition_error_bound(nk_f32_k, pairs).magnitude /
                               nk_accumulation_error_bound(nk_f64_k) * nk_accumulation_error_bound(nk_f32_k);
        for (std::size_t cell = 0; cell != 9; ++cell)
            stats.accumulate_bounded(f64_t(rotation[cell]), serial_rotation[cell], bound);
        for (std::size_t axis = 0; axis != 3; ++axis)
            stats.accumulate_bounded(f64_t(rotation[9 + axis]), serial_translation[axis], 64 * bound);
        stats.accumulate_bounded(f64_t(rotation[12]), serial_rmsd, 16 * bound);
    }
    return stats;
}

/** Batched Warping-Procrustes of f16 packs on Metal against serial on the same packs, empty and NaN
 *  chains included, within @c f32 sums over the paths. */
error_stats_t test_warpingprocrustes_metal() {
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<metal_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const largest = 48, chains = 6;
    std::size_t const counts[chains] = {48, 30, 48, 17, 0, 41};
    nk::vector<f16_t> coordinates = make_vector<f16_t>(chains * largest * 3);
    fill_random(generator, coordinates);
    coordinates[5 * largest * 3 + 4] = narrow<f16_t>(std::numeric_limits<nk_f64_t>::quiet_NaN());
    std::vector<std::span<f16_t const>> clouds;
    for (std::size_t chain = 0; chain != chains; ++chain)
        clouds.push_back(std::span<f16_t const>(coordinates.data() + chain * largest * 3, counts[chain] * 3));
    auto const [packs, packs_status] = device_packs<f16_t, host_pack<f16_t>>(backend, clouds);
    stats.expect_status(packs_status);
    nk_workspace_t record;
    stats.expect_status(capability_best<nk_cap_metal_k, nk_warpingprocrustes_packed_workspace_f16_best>(
        largest, largest, &record, backend.stream));
    auto workspace = make_vector<std::byte>(backend, record.fastest_bytes);
    auto results = make_vector<f32_t>(backend, chains * chains);
    backend.call(capability_best<nk_cap_metal_k, nk_warpingprocrustes_packed_f16_best>, packs.data(), chains,
                 packs.data(), chains, largest, largest, results.raw_values_data(), chains * sizeof(nk_f32_t), nullptr,
                 static_cast<void *>(workspace.raw_values_data()), record.fastest_bytes);
    if (!stats.expect_status(backend.synchronize())) return stats;
    nk_workspace_t serial_record;
    stats.expect_status(
        cpu_best<nk_warpingprocrustes_packed_workspace_f16_best>(largest, largest, &serial_record, nullptr));
    std::vector<nk_u8_t> serial_workspace(serial_record.fastest_bytes + nk_default_alignment_k);
    void *serial_aligned = (void *)(((std::uintptr_t)serial_workspace.data() + nk_default_alignment_k - 1) &
                                    ~(std::uintptr_t)(nk_default_alignment_k - 1));
    std::vector<nk_f32_t> expected(chains * chains);
    stats.expect_status(cpu_best<nk_warpingprocrustes_packed_f16_best>(
        packs.data(), chains, packs.data(), chains, largest, largest, expected.data(), chains * sizeof(nk_f32_t),
        nullptr, serial_aligned, serial_record.fastest_bytes, nullptr));
    nk_f64_t const spread = 16 * largest;
    nk_f64_t const bound = std::sqrt(alignments_metal_gamma(2 * largest)) * spread;
    for (std::size_t cell = 0; cell != chains * chains; ++cell)
        stats.accumulate_bounded(results[cell], (nk_f64_t)expected[cell], bound);
    return stats;
}

void run_alignments_metal_cases() {
    auto const metal = nk_cap_metal_k;
    run_kernel_case("test_alignments_metal(nk_alignment_f32_best, nk_warping_f32_best)", test_alignments_metal, metal);
    run_kernel_case("test_superposition_metal(nk_superposition_f32_best)", test_superposition_metal, metal);
    run_kernel_case("test_warpingprocrustes_metal(nk_warpingprocrustes_packed_f16_best)", test_warpingprocrustes_metal,
                    metal);
}

#else  // !NUMKONG_ARCH_METAL_
void run_alignments_metal_cases() {}
#endif // NUMKONG_ARCH_METAL_

} // namespace ashvardanian::numkong::test
