/**
 *  @file test/shapes_metal.cpp
 *  @author Ash Vardanian
 *  @date October 24, 2026
 *  @brief RMSD and transport exports through the shared device scenarios, and the transport
 *      workspace's slots, refusals and side swaps.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "cross_device.hpp" // `test_rmsds_packed`, `device_transport_packs`

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_METAL_

/** The Metal transport workspace: a misaligned one and one a byte below the record's least are
 *  refused, one of exactly its least walks the 35 pairs, and ones of 1 and 5 slots more walk them
 *  with sides swapped, within the bound of two kernels on the same packs. */
template <nk_kernel_kind_t kind_>
error_stats_t test_transport_packed_metal() {
    constexpr bool procrustes_k = kind_ == nk_kernel_wassersteinprocrustes_packed_k;
    constexpr nk_capability_t capabilities = nk_cap_metal_k | nk_cap_apple10_k;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<metal_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const points = test_run.settings.shape_points, rows = 5, columns = 7, largest = points + 3;
    nk_workspace_t record;
    stats.expect_status(procrustes_k ? nk_wassersteinprocrustes_packed_workspace_f16_best(largest, largest, &record,
                                                                                          capabilities, backend.stream)
                                     : nk_gromovwassersteins_packed_workspace_f16_best(largest, largest, &record,
                                                                                       capabilities, backend.stream));
    auto workspace = make_vector<std::byte>(backend, record.fastest_bytes);
    auto results = make_vector<f32_t>(backend, 2 * rows * columns);
    auto rotations = make_vector<f32_t>(backend, 2 * rows * columns * 9);
    nk_f32_t *distances = results.raw_values_data(), *swapped_distances = distances + rows * columns;
    nk_f32_t *turns = rotations.raw_values_data(), *swapped_turns = turns + rows * columns * 9;
    auto const launch = [&](auto const &row_packs, std::size_t row_count, auto const &column_packs,
                            std::size_t column_count, nk_f32_t *scores, nk_f32_t *flips, std::byte *memory,
                            nk_size_t memory_bytes) {
        auto const kernel = procrustes_k ? nk_wassersteinprocrustes_packed_f16_best
                                         : nk_gromovwassersteins_packed_f16_best;
        return kernel(row_packs.data(), row_count, column_packs.data(), column_count, row_packs.max_points(),
                      column_packs.max_points(), scores, column_count * sizeof(nk_f32_t), flips,
                      static_cast<void *>(memory), memory_bytes, capabilities, backend.stream);
    };
    nk::vector<f16_t> row_coordinates, column_coordinates;
    auto const row_packs = device_transport_packs<f16_t>(backend, generator, transport_layout_t::random_k, rows, points,
                                                         row_coordinates, stats);
    auto const column_packs = device_transport_packs<f16_t>(backend, generator, transport_layout_t::random_k, columns,
                                                            largest, column_coordinates, stats);
    std::byte *memory = workspace.raw_values_data();
    stats.expect_true(launch(row_packs, rows, column_packs, columns, distances, turns, memory,
                             record.smallest_bytes - 1) == nk_unexpected_dimensions_k,
                      "a workspace a byte below the record's least passed");
    stats.expect_status(
        launch(row_packs, rows, column_packs, columns, distances, turns, memory, record.smallest_bytes));
    for (nk_size_t const slots : {1, 5}) {
        nk_size_t const memory_bytes = nk::min_of(record.fastest_bytes,
                                                  record.smallest_bytes + slots * record.bytes_per_slot);
        stats.expect_status(
            launch(column_packs, columns, row_packs, rows, swapped_distances, swapped_turns, memory, memory_bytes));
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t row = 0; row != rows; ++row)
            for (std::size_t column = 0; column != columns; ++column) {
                nk_f32_t const distance = distances[row * columns + column];
                stats.accumulate_bounded(f32_t(swapped_distances[column * rows + row]), distance,
                                         shapes_distance_bound<f16_t, kind_>(
                                             points, largest, shapes_packed_radius<f16_t>(row_packs[row]),
                                             shapes_packed_radius<f16_t>(column_packs[column]), distance, 0));
                for (std::size_t cell = 0; cell != 9; ++cell)
                    stats.accumulate_bounded(f32_t(swapped_turns[(column * rows + row) * 9 + cell % 3 * 3 + cell / 3]),
                                             turns[(row * columns + column) * 9 + cell],
                                             2 * shapes_rotation_bound<f16_t, kind_>(0));
            }
    }
    return stats;
}

/** The Metal baseline and its Apple10 kits, so a transport's workspace query and kernel pick the
 *  same kit. */
static constexpr nk_capability_t shapes_metal_capability_k = nk_cap_metal_k | nk_cap_apple10_k;

void run_shapes_metal_cases() {
    auto const metal = nk_cap_metal_k;
    run_kernel_case("test_rmsds_packed<f16_t, metal_backend_t>(capability_best<nk_rmsds_packed_f16_best>)",
                    test_rmsds_packed<f16_t, metal_backend_t>, metal,
                    capability_best<shapes_metal_capability_k, nk_rmsds_packed_f16_best>);
    run_kernel_case("test_transport_packed<f16_t, nk_kernel_wassersteinprocrustes_packed_k, metal_backend_t>",
                    test_transport_packed<f16_t, nk_kernel_wassersteinprocrustes_packed_k, metal_backend_t>, metal,
                    capability_best<shapes_metal_capability_k, nk_wassersteinprocrustes_packed_workspace_f16_best>,
                    capability_best<shapes_metal_capability_k, nk_wassersteinprocrustes_packed_f16_best>);
    run_kernel_case("test_transport_packed<f16_t, nk_kernel_gromovwassersteins_packed_k, metal_backend_t>",
                    test_transport_packed<f16_t, nk_kernel_gromovwassersteins_packed_k, metal_backend_t>, metal,
                    capability_best<shapes_metal_capability_k, nk_gromovwassersteins_packed_workspace_f16_best>,
                    capability_best<shapes_metal_capability_k, nk_gromovwassersteins_packed_f16_best>);
    run_kernel_case("test_transport_packed_metal<nk_kernel_wassersteinprocrustes_packed_k>",
                    test_transport_packed_metal<nk_kernel_wassersteinprocrustes_packed_k>, metal);
    run_kernel_case("test_transport_packed_metal<nk_kernel_gromovwassersteins_packed_k>",
                    test_transport_packed_metal<nk_kernel_gromovwassersteins_packed_k>, metal);
}

#else  // !NUMKONG_ARCH_METAL_
void run_shapes_metal_cases() {}
#endif // NUMKONG_ARCH_METAL_

} // namespace ashvardanian::numkong::test
