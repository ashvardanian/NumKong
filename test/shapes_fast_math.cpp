/**
 *  @file test/shapes_fast_math.cpp
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief Shapes' non-finite guards compiled inline under consumer fast-math flags.
 *
 *  The header-only test builds this unit with -ffast-math -fno-finite-math-only, which lets Clang
 *  fold x - x == 0, so guards on exponent bits tell NaN and infinite clouds from finite ones there,
 *  at any range.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath>   // `std::fabs`, `std::isfinite`, `std::isnan`, `std::sqrt`
#include <cstddef> // `std::byte`

#include <limits> // `std::numeric_limits`

#include "numkong/shapes.h" // `nk_hausdorffs_error_bound`

#include "harness.hpp"

namespace ashvardanian::numkong::test {
namespace {

/** Packs @p points of @p scalar_type_ from @p coordinates into @p storage, and returns the pack, or
 *  null. */
template <typename scalar_type_>
void const *pack_cloud(nk_f64_t const *coordinates, std::size_t points, nk::vector<std::byte> &storage,
                       typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                       typename scalar_type_::shapes_pack_kernel_t pack) {
    nk::vector<scalar_type_> cloud = make_vector<scalar_type_>(points * 3);
    for (std::size_t index = 0; index != points * 3; ++index) cloud[index] = narrow<scalar_type_>(coordinates[index]);
    nk_size_t bytes = 0;
    if (pack_size(points, &bytes) != nk_success_k) return nullptr;
    resize_vector(storage, bytes);
    void *packed = storage.raw_values_data();
    return pack(cloud.raw_values_data(), points, packed, nullptr) == nk_success_k ? packed : nullptr;
}

/** Packing rescales clouds in the top binade of @p scalar_type_ , whose binade starts at @p top ,
 *  where their rotated points or their centering overflow: each scores half its largest centered
 *  norm against its half-size copy, and its largest normalized norm against a point at the origin.
 *  A NaN or infinite cloud scores NaN with a NaN rotation against a finite one, in either pack.
 *  Every kernel here is compiled inline in this unit. */
template <typename scalar_type_>
error_stats_t test_shapes_fast_math(nk_f64_t top, typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                                    typename scalar_type_::shapes_pack_kernel_t pack,
                                    typename scalar_type_::shapes_pack_kernel_t pack_normalized,
                                    typename scalar_type_::hausdorffs_packed_kernel_t hausdorffs) {
    using distance_t = typename scalar_type_::shapes_distance_t::raw_t;
    error_stats_t stats(comparison_family_t::exact_k);
    nk::vector<std::byte> row_storage, column_storage;
    distance_t const unbounded = std::numeric_limits<distance_t>::infinity();
    distance_t distance;
    nk_f32_t rotation[9];
    nk_f64_t const relative_bound = nk_hausdorffs_error_bound(scalar_type_::dtype()).relative +
                                    4 * half_ulp<scalar_type_>(1.0);
    nk_f64_t const origin[3] = {0, 0, 0};

    // In units of their edge: one centred with its principal axis on (1, 1, 1), whose rotated
    // points reach √3 edges, and one tilted off-centre, whose last point lies 1.375 edges below
    // its centroid on two axes and 1.5 on the third
    nk_f64_t const patterns[2][4 * 3] = {{1, 1, 1, 1, -1, 0, -1, -1, -1, -1, 1, 0},
                                         {1, 1, 1, 1, 0.5, 1, 0.5, 1, 1, -1, -1, -1}};
    nk_f64_t const edges[2] = {top * 1.5, top * 1.25};
    for (std::size_t shape = 0; shape != 2; ++shape) {
        nk_f64_t cloud[4 * 3], half[4 * 3], centroid[3] = {0, 0, 0}, largest = 0, squares = 0;
        for (std::size_t index = 0; index != 4 * 3; ++index) {
            cloud[index] = patterns[shape][index] * edges[shape], half[index] = cloud[index] / 2;
            centroid[index % 3] += patterns[shape][index] / 4;
        }
        for (std::size_t point = 0; point != 4; ++point) {
            nk_f64_t norm_squared = 0;
            for (std::size_t axis = 0; axis != 3; ++axis) {
                nk_f64_t const offset = patterns[shape][point * 3 + axis] - centroid[axis];
                norm_squared += offset * offset;
            }
            largest = nk::max_of(largest, std::sqrt(norm_squared)), squares += norm_squared;
        }
        for (bool const normalized : {false, true}) {
            typename scalar_type_::shapes_pack_kernel_t const packer = normalized ? pack_normalized : pack;
            void const *row = pack_cloud<scalar_type_>(cloud, 4, row_storage, pack_size, packer);
            void const *column = normalized ? pack_cloud<scalar_type_>(origin, 1, column_storage, pack_size, packer)
                                            : pack_cloud<scalar_type_>(half, 4, column_storage, pack_size, packer);
            if (!stats.expect_true(row && column, "a range-edge cloud did not pack")) return stats;
            nk_f64_t const expected = normalized ? largest / std::sqrt(squares / 4) : (edges[shape] / 2) * largest;
            distance = std::numeric_limits<distance_t>::quiet_NaN();
            stats.expect_status(hausdorffs(&row, 1, &column, 1, 4, normalized ? 1 : 4, &distance, sizeof(distance),
                                           rotation, &unbounded, nullptr));
            stats.expect_true(std::isfinite(distance) && std::fabs(distance - expected) <= relative_bound * expected,
                              "a range-edge cloud scores off its exact distance");
        }
    }

    nk_f64_t cloud[4 * 3] = {1, 2, 3, -1, 0, 2, 0, -2, 1, 3, 1, -1};
    for (bool const normalized : {false, true}) {
        typename scalar_type_::shapes_pack_kernel_t const packer = normalized ? pack_normalized : pack;
        cloud[7] = -2;
        void const *finite = pack_cloud<scalar_type_>(cloud, 4, row_storage, pack_size, packer);
        if (!stats.expect_true(finite != nullptr, "a finite cloud did not pack")) return stats;
        for (nk_f64_t poison : {std::numeric_limits<nk_f64_t>::quiet_NaN(), std::numeric_limits<nk_f64_t>::infinity(),
                                -std::numeric_limits<nk_f64_t>::infinity()}) {
            cloud[7] = poison;
            void const *poisoned = pack_cloud<scalar_type_>(cloud, 4, column_storage, pack_size, packer);
            if (!stats.expect_true(poisoned != nullptr, "a non-finite cloud did not pack")) return stats;
            distance = 0;
            for (nk_f32_t &entry : rotation) entry = 0;
            stats.expect_status(
                hausdorffs(&finite, 1, &poisoned, 1, 4, 4, &distance, sizeof(distance), rotation, &unbounded, nullptr));
            stats.expect_true(std::isnan(distance), "a non-finite cloud's distance is a number");
            for (nk_f32_t entry : rotation)
                stats.expect_true(std::isnan(entry), "a non-finite cloud's rotation is a number");
        }
    }
    return stats;
}

} // namespace

void run_shapes_fast_math_cases() {
    auto const serial = nk_cap_serial_k;
    run_kernel_case("test_shapes_fast_math<f64_t>(nk_hausdorffs_packed_f64_serial)", test_shapes_fast_math<f64_t>,
                    serial, 0x1p1023, nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial,
                    nk_shapes_pack_normalized_f64_serial, nk_hausdorffs_packed_f64_serial);
    run_kernel_case("test_shapes_fast_math<f32_t>(nk_hausdorffs_packed_f32_serial)", test_shapes_fast_math<f32_t>,
                    serial, 0x1p127, nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial,
                    nk_shapes_pack_normalized_f32_serial, nk_hausdorffs_packed_f32_serial);
    run_kernel_case("test_shapes_fast_math<f16_t>(nk_hausdorffs_packed_f16_serial)", test_shapes_fast_math<f16_t>,
                    serial, 0x1p15, nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial,
                    nk_shapes_pack_normalized_f16_serial, nk_hausdorffs_packed_f16_serial);
}

} // namespace ashvardanian::numkong::test
