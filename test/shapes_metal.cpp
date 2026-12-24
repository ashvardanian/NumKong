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
    nk_workspace_t workspace;
    if (!stats.expect_status(procrustes_k ? nk_wassersteinprocrustes_packed_workspace_f16_best(
                                                largest, largest, &workspace, capabilities, backend.stream)
                                          : nk_gromovwassersteins_packed_workspace_f16_best(
                                                largest, largest, &workspace, capabilities, backend.stream)))
        return stats;
    auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    auto results = make_vector<f32_t>(backend, 2 * rows * columns);
    auto rotations = make_vector<f32_t>(backend, 2 * rows * columns * 9);
    nk_f32_t *distances = results.raw_values_data(), *swapped_distances = distances + rows * columns;
    nk_f32_t *turns = rotations.raw_values_data(), *swapped_turns = turns + rows * columns * 9;
    nk::matrix_view<nk_f32_t> const scores {distances, rows, columns},
        reverse_scores {swapped_distances, columns, rows};
    nk::tensor_view<nk_f32_t, 4> const rotations_ab {turns, {rows, columns, 3, 3}},
        rotations_ba {swapped_turns, {columns, rows, 3, 3}};
    auto const launch = [&](auto const &row_packs, auto const &column_packs, nk_f32_t *output, nk_f32_t *flips,
                            std::span<nk::byte_t> memory) {
        auto const kernel = procrustes_k ? nk_wassersteinprocrustes_packed_f16_best
                                         : nk_gromovwassersteins_packed_f16_best;
        return shapes_verb(kernel, row_packs, column_packs, output, column_packs.size() * sizeof(nk_f32_t), flips,
                           static_cast<void *>(memory.data()), memory.size(), capabilities, backend.stream);
    };
    nk::vector<f16_t> row_coordinates, column_coordinates;
    auto const row_packs = device_transport_packs<f16_t>(backend, generator, transport_layout_t::random_k, rows, points,
                                                         row_coordinates, stats);
    auto const column_packs = device_transport_packs<f16_t>(backend, generator, transport_layout_t::random_k, columns,
                                                            largest, column_coordinates, stats);
    std::span<nk::byte_t> const memory = scratch;
    stats.expect_true(launch(row_packs, column_packs, distances, turns,
                             memory.first(workspace.device.smallest_bytes - 1)) == nk_unexpected_dimensions_k,
                      "a workspace a byte below the record's least passed");
    stats.expect_status(
        launch(row_packs, column_packs, distances, turns, memory.first(workspace.device.smallest_bytes)));
    for (nk_size_t const slots : {1, 5}) {
        nk_size_t const memory_bytes = nk::min_of(
            workspace.device.fastest_bytes, workspace.device.smallest_bytes + slots * workspace.device.bytes_per_slot);
        stats.expect_status(
            launch(column_packs, row_packs, swapped_distances, swapped_turns, memory.first(memory_bytes)));
        if (!stats.expect_status(backend.synchronize())) return stats;
        for (std::size_t row = 0; row != rows; ++row)
            for (std::size_t column = 0; column != columns; ++column) {
                nk_f32_t const distance = scores[row, column];
                stats.accumulate_bounded(f32_t(reverse_scores[column, row]), distance,
                                         shapes_distance_bound<f16_t, kind_>(
                                             points, largest, shapes_packed_radius<f16_t>(row_packs[row]),
                                             shapes_packed_radius<f16_t>(column_packs[column]), distance, 0));
                for (std::size_t i = 0; i != 3; ++i)
                    for (std::size_t j = 0; j != 3; ++j)
                        stats.accumulate_bounded(f32_t(rotations_ba[column, row, j, i]),
                                                 rotations_ab[row, column, i, j],
                                                 2 * shapes_rotation_bound<f16_t, kind_>(0));
            }
    }
    return stats;
}

/** Clouds of @p counts points, each stretched along x, y and z by 4, 2 and 1 so its spreads stay
 *  apart, back to back in @p backend memory, and the first point of each in @p offsets . */
template <typename backend_type_>
auto stretched_clouds_metal(backend_type_ const &backend, std::span<std::uint32_t const> counts,
                            std::vector<std::uint32_t> &offsets) {
    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<nk_f64_t> uniform(-1, 1);
    offsets.assign(counts.size() + 1, 0);
    for (std::size_t cloud = 0; cloud != counts.size(); ++cloud) offsets[cloud + 1] = offsets[cloud] + counts[cloud];
    auto points = make_vector<f16_t>(backend, std::size_t(offsets.back()) * 3);
    f16_t *const values = points.values_data();
    for (std::size_t point = 0; point != offsets.back(); ++point)
        for (std::size_t axis = 0; axis != 3; ++axis)
            values[point * 3 + axis] = narrow<f16_t>(uniform(generator) * nk_f64_t(4 >> axis) + 8);
    return points;
}

/** The Metal pack of clouds of 0 to 100 points, packed in two ranges the later first, writes the
 *  CPU pack's host block and head byte for byte, the same point counts, and zeros past each pack's
 *  last nonzero CPU byte. Its poses agree within the square root of F32's rounding and its unpacked
 *  points within a few roundings of F16 of the originals, as on CUDA, and Hausdorff on Metal scores
 *  both packs alike within the bound that moves each cloud by twice its storage bound. */
template <nk_kernel_kind_t kind_>
error_stats_t test_shapes_pack_metal() {
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<metal_backend_t>();
    std::uint32_t const counts[] = {17, 0, 1, 64, 33, 3, 100};
    std::size_t const clouds = std::size(counts), split = 3;
    std::vector<std::uint32_t> offsets;
    auto points = stretched_clouds_metal(backend, counts, offsets);
    nk_workspace_t workspace {};
    if (!stats.expect_status(nk_shapes_pack_size_f16_metal(offsets.data(), clouds, &workspace))) return stats;
    nk_size_t const host_bytes = workspace.host.fastest_bytes, device_bytes = workspace.device.fastest_bytes;
    auto cpu_host = make_vector<nk::byte_t>(host_bytes);
    auto metal_host = make_vector<nk::byte_t>(backend, host_bytes);
    auto cpu_device = make_vector<nk::byte_t>(backend, device_bytes);
    auto metal_device = make_vector<nk::byte_t>(backend, device_bytes);
    std::memset(metal_host.raw_values_data(), 0xA5, host_bytes);
    std::memset(metal_device.raw_values_data(), 0xA5, device_bytes);
    auto whole_host = make_vector<nk::byte_t>(backend, host_bytes),
         whole_device = make_vector<nk::byte_t>(backend, device_bytes);
    stats.expect_status(host_kernel<f16_t::shapes_pack_kernel_t, f16_t>(kind_)(
        points.raw_values_data(), offsets.data(), clouds, cpu_host.raw_values_data(), cpu_device.raw_values_data(), 0,
        clouds, nullptr));
    auto const metal_pack = kind_ == nk_kernel_shapes_pack_k ? nk_shapes_pack_f16_metal
                                                             : nk_shapes_pack_normalized_f16_metal;
    // The device writes the poses into the host block, so it refuses a pageable one
    stats.expect_true(
        metal_pack(points.raw_values_data(), offsets.data(), clouds, cpu_host.raw_values_data(),
                   metal_device.raw_values_data(), 0, clouds, backend.stream) == nk_device_memory_mismatch_k,
        "a Metal pack took a host block its device cannot write");
    backend.call(metal_pack, points.raw_values_data(), offsets.data(), clouds, metal_host.raw_values_data(),
                 metal_device.raw_values_data(), split, clouds);
    // A window's queued copies read and write its host block, so the next one waits for them
    if (!stats.expect_status(backend.synchronize())) return stats;
    backend.call(metal_pack, points.raw_values_data(), offsets.data(), clouds, metal_host.raw_values_data(),
                 metal_device.raw_values_data(), nk_size_t(0), split);
    backend.call(metal_pack, points.raw_values_data(), offsets.data(), clouds, whole_host.raw_values_data(),
                 whole_device.raw_values_data(), nk_size_t(0), clouds);
    if (!stats.expect_status(backend.synchronize())) return stats;
    stats.expect_true(std::memcmp(metal_device.data(), whole_device.data(), device_bytes) == 0,
                      "a Metal pack in ranges left bytes a whole one writes otherwise");

    nk::byte_t const *cpu_block = cpu_device.data(), *metal_block = metal_device.data();
    // The poses come from Metal's arithmetic, so they meet the bounds below
    nk_size_t cpu_shape[3], metal_shape[3];
    nk_shapes_packed_shape(cpu_host.data(), cpu_shape, cpu_shape + 1, cpu_shape + 2);
    nk_shapes_packed_shape(metal_host.data(), metal_shape, metal_shape + 1, metal_shape + 2);
    stats.expect_true(std::equal(cpu_shape, cpu_shape + 3, metal_shape),
                      "the Metal host block differs from the CPU one");
    auto const poses = host_kernel<f16_t::shapes_packed_poses_kernel_t, f16_t>(nk_kernel_shapes_packed_poses_k);
    auto const unpack = host_kernel<f16_t::shapes_unpack_kernel_t, f16_t>(nk_kernel_shapes_unpack_k);
    nk_f64_t const pose_bound = std::sqrt(std::ldexp(1.0, -static_cast<int>(f32_t::mantissa_bits())));
    nk_f64_t const point_bound = 8 * std::ldexp(1.0, -static_cast<int>(f16_t::mantissa_bits()));
    std::vector<nk_f64_t> displacements(clouds), radii(clouds);
    for (std::size_t cloud = 0; cloud != clouds; ++cloud) {
        nk_size_t cpu_points = 0, metal_points = 0;
        nk_f32_t cpu_pose[12], metal_pose[12];
        stats.expect_status(poses(cpu_host.data(), &cpu_points, cpu_pose, cpu_pose + 3, cpu_pose + 7, cpu_pose + 8,
                                  cpu_pose + 11, cloud, cloud + 1));
        stats.expect_status(poses(metal_host.data(), &metal_points, metal_pose, metal_pose + 3, metal_pose + 7,
                                  metal_pose + 8, metal_pose + 11, cloud, cloud + 1));
        stats.expect_true(cpu_points == metal_points && metal_points == counts[cloud],
                          "a Metal pack counts other points");
        for (std::size_t entry = 0; entry != 12; ++entry)
            stats.accumulate_bounded(f32_t(metal_pose[entry]), cpu_pose[entry],
                                     pose_bound * (1 + std::fabs(nk_f64_t(cpu_pose[entry]))));
        std::size_t const count = counts[cloud];
        if (!count) continue;
        f16_t const *original = points.values_data() + std::size_t(offsets[cloud]) * 3;
        auto restored = make_vector<f16_t>(count * 3);
        stats.expect_status(unpack(metal_host.data(), metal_block, cloud, restored.raw_values_data(), nullptr));
        nk_f64_t centroid[3] = {0, 0, 0}, reach = 0;
        for (std::size_t index = 0; index != count * 3; ++index)
            centroid[index % 3] += to_double(original[index]) / nk_f64_t(count);
        for (std::size_t point = 0; point != count; ++point) {
            nk_f64_t squares = 0;
            for (std::size_t axis = 0; axis != 3; ++axis) {
                nk_f64_t const centered = to_double(original[point * 3 + axis]) - centroid[axis];
                squares += centered * centered;
            }
            reach = nk::max_of(reach, std::sqrt(squares));
        }
        reach += std::sqrt(centroid[0] * centroid[0] + centroid[1] * centroid[1] + centroid[2] * centroid[2]);
        for (std::size_t index = 0; index != count * 3; ++index)
            stats.accumulate_bounded(restored[index], to_double(original[index]), point_bound * reach);
        auto const reference = shapes_pack_reference<f16_t, kind_>(nk::matrix_view<f16_t>(original, count, 3));
        displacements[cloud] = 2 * shapes_storage_bound<f16_t, nk_kernel_chamfers_packed_k>(reference);
        radii[cloud] = cpu_pose[11];
    }

    auto cpu_results = make_vector<f32_t>(backend, clouds * clouds);
    auto metal_results = make_vector<f32_t>(backend, clouds * clouds);
    nk_f32_t const limit = NUMKONG_F32_INF;
    for (auto [host, device, results] : {std::tuple {cpu_host.data(), cpu_block, cpu_results.raw_values_data()},
                                         std::tuple {metal_host.data(), metal_block, metal_results.raw_values_data()}})
        backend.call(nk_hausdorffs_packed_f16_metal, static_cast<void const *>(host), static_cast<void const *>(device),
                     static_cast<void const *>(host), static_cast<void const *>(device), results,
                     clouds * sizeof(nk_f32_t), nk_size_t(0), clouds, static_cast<nk_f32_t *>(nullptr), &limit);
    if (!stats.expect_status(backend.synchronize())) return stats;
    for (std::size_t row = 0; row != clouds; ++row)
        for (std::size_t column = 0; column != clouds; ++column) {
            nk_f32_t const expected = cpu_results[row * clouds + column].raw_;
            f32_t const actual = metal_results[row * clouds + column];
            if (!counts[row] || !counts[column]) {
                stats.expect_true(std::memcmp(&expected, &actual, sizeof(expected)) == 0,
                                  "an empty Metal pack scores unlike an empty CPU one");
                continue;
            }
            stats.accumulate_bounded(actual, expected,
                                     shapes_distance_bound<f16_t, nk_kernel_hausdorffs_packed_k>(
                                         counts[row], counts[column], radii[row], radii[column], expected,
                                         displacements[row] + displacements[column]));
        }
    return stats;
}

void run_shapes_metal_cases() {
    auto const metal = nk_cap_metal_k;
    run_kernel_case("test_rmsds_packed<f16_t, metal_backend_t>(nk_rmsds_packed_f16_metal)",
                    test_rmsds_packed<f16_t, metal_backend_t>, metal, nk_rmsds_packed_f16_metal);
    run_kernel_case("test_transport_packed<f16_t, nk_kernel_wassersteinprocrustes_packed_k, metal_backend_t>",
                    test_transport_packed<f16_t, nk_kernel_wassersteinprocrustes_packed_k, metal_backend_t>, metal,
                    nk_wassersteinprocrustes_packed_workspace_f16_metal, nk_wassersteinprocrustes_packed_f16_metal);
    run_kernel_case("test_transport_packed<f16_t, nk_kernel_gromovwassersteins_packed_k, metal_backend_t>",
                    test_transport_packed<f16_t, nk_kernel_gromovwassersteins_packed_k, metal_backend_t>, metal,
                    nk_gromovwassersteins_packed_workspace_f16_metal, nk_gromovwassersteins_packed_f16_metal);
    run_kernel_case("test_transport_packed_metal<nk_kernel_wassersteinprocrustes_packed_k>",
                    test_transport_packed_metal<nk_kernel_wassersteinprocrustes_packed_k>, metal);
    run_kernel_case("test_transport_packed_metal<nk_kernel_gromovwassersteins_packed_k>",
                    test_transport_packed_metal<nk_kernel_gromovwassersteins_packed_k>, metal);
    run_kernel_case("test_shapes_pack_metal<nk_kernel_shapes_pack_k>(nk_shapes_pack_f16_metal)",
                    test_shapes_pack_metal<nk_kernel_shapes_pack_k>, metal);
    run_kernel_case("test_shapes_pack_metal<nk_kernel_shapes_pack_normalized_k>(nk_shapes_pack_normalized_f16_metal)",
                    test_shapes_pack_metal<nk_kernel_shapes_pack_normalized_k>, metal);
    run_kernel_case("test_shapes_rows<f16_t, metal_backend_t>(nk_hausdorffs_packed_f16_metal)",
                    test_shapes_rows<f16_t, nk_kernel_hausdorffs_packed_k, metal_backend_t>, metal, nullptr,
                    nk_hausdorffs_packed_f16_metal);
}

#else  // !NUMKONG_ARCH_METAL_
void run_shapes_metal_cases() {}
#endif // NUMKONG_ARCH_METAL_

} // namespace ashvardanian::numkong::test
