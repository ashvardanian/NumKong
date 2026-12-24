/**
 *  @file test/shapes_fast_math.cpp
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief The non-finite guards of shapes and of compensated sums, compiled inline under a
 *      consumer's fast-math flags.
 *
 *  The header-only test builds this unit with -ffast-math -fno-finite-math-only, which lets Clang
 *  fold x - x == 0, so guards on exponent bits tell NaN and infinite clouds from finite ones there,
 *  at any range.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cmath> // `std::fabs`, `std::isfinite`, `std::isnan`, `std::sqrt`

#include <limits> // `std::numeric_limits`

#include "numkong/shapes.h" // `nk_hausdorffs_error_bound`

#include "harness.hpp" // `error_stats_t`

namespace ashvardanian::numkong::test {
namespace {

/** Packs @p points of @p scalar_type_ from @p cloud into @p storage, and returns the pack, or
 *  null. */
template <typename scalar_type_>
void const *pack_points(typename scalar_type_::raw_t const *cloud, std::size_t points, nk::vector<nk::byte_t> &storage,
                        typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                        typename scalar_type_::shapes_pack_kernel_t pack) {
    nk_workspace_t workspace {};
    if (pack_size(points, &workspace) != nk_success_k) return nullptr;
    resize_vector(storage, workspace.device.fastest_bytes);
    void *packed = storage.raw_values_data();
    return pack(cloud, points, packed, nullptr) == nk_success_k ? packed : nullptr;
}

/** Packs @p points of @p scalar_type_ from @p coordinates into @p storage, as @ref pack_points
 *  does. */
template <typename scalar_type_>
void const *pack_cloud(nk_f64_t const *coordinates, std::size_t points, nk::vector<nk::byte_t> &storage,
                       typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                       typename scalar_type_::shapes_pack_kernel_t pack) {
    nk::vector<scalar_type_> cloud = make_vector<scalar_type_>(points * 3);
    for (std::size_t index = 0; index != points * 3; ++index) cloud[index] = narrow<scalar_type_>(coordinates[index]);
    return pack_points<scalar_type_>(cloud.raw_values_data(), points, storage, pack_size, pack);
}

/** Packing rescales clouds in the top binade of @p scalar_type_ , where their rotated points or
 *  their centering overflow: each scores half its largest centered norm against its half-size copy,
 *  and its largest normalized norm against a point at the origin.
 *  Every special value keeps the pack contract in either pack.
 *  Every kernel here is compiled inline in this unit. */
template <typename scalar_type_>
error_stats_t test_shapes_fast_math(typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                                    typename scalar_type_::shapes_pack_kernel_t pack,
                                    typename scalar_type_::shapes_pack_kernel_t pack_normalized,
                                    typename scalar_type_::hausdorffs_packed_kernel_t hausdorffs) {
    using distance_wrapper_t = typename scalar_type_::shapes_distance_t;
    using distance_t = typename distance_wrapper_t::raw_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    nk::vector<nk::byte_t> row_storage, column_storage;
    distance_t const unbounded = std::numeric_limits<distance_t>::infinity();
    distance_t distance;
    nk_f32_t rotation[9];
    nk_f64_t const relative_bound = nk_hausdorffs_error_bound(scalar_type_::dtype()).relative +
                                    4 * half_ulp<scalar_type_>(1.0);
    nk_f64_t const origin[3] = {0, 0, 0}, top = std::ldexp(1.0, scalar_type_::max_exponent() - 1);

    // In units of their edge: one centred with its principal axis on (1, 1, 1), whose rotated
    // points reach √3 edges, and one tilted off-centre, whose last point lies 1.375 edges below
    // its centroid on two axes and 1.5 on the third
    nk_f64_t const patterns[2][4 * 3] = {{1, 1, 1, 1, -1, 0, -1, -1, -1, -1, 1, 0},
                                         {1, 1, 1, 1, 0.5, 1, 0.5, 1, 1, -1, -1, -1}};
    nk_f64_t const edges[2] = {top * 1.5, top * 1.25};
    for (std::size_t shape = 0; shape != 2; ++shape) {
        nk::matrix_view<nk_f64_t> const pattern {patterns[shape], 4, 3};
        nk_f64_t cloud[4 * 3], half[4 * 3], centroid[3] = {0, 0, 0}, largest = 0, squares = 0;
        for (std::size_t index = 0; index != 4 * 3; ++index) {
            cloud[index] = patterns[shape][index] * edges[shape], half[index] = cloud[index] / 2;
            centroid[index % 3] += patterns[shape][index] / 4;
        }
        for (std::size_t point = 0; point != 4; ++point) {
            nk_f64_t norm_squared = 0;
            for (std::size_t axis = 0; axis != 3; ++axis) {
                nk_f64_t const offset = pattern[point, axis] - centroid[axis];
                norm_squared += offset * offset;
            }
            largest = nk::max_of(largest, std::sqrt(norm_squared)), squares += norm_squared;
        }
        struct case_t {
            typename scalar_type_::shapes_pack_kernel_t packer;
            nk_f64_t const *coordinates;
            std::size_t points;
            nk_f64_t expected;
        };
        for (case_t const &test_case : {case_t {pack, half, 4, (edges[shape] / 2) * largest},
                                        case_t {pack_normalized, origin, 1, largest / std::sqrt(squares / 4)}}) {
            void const *row = pack_cloud<scalar_type_>(cloud, 4, row_storage, pack_size, test_case.packer);
            void const *column = pack_cloud<scalar_type_>(test_case.coordinates, test_case.points, column_storage,
                                                          pack_size, test_case.packer);
            if (!stats.expect_true(row && column, "a range-edge cloud did not pack")) return stats;
            distance = std::numeric_limits<distance_t>::quiet_NaN();
            stats.expect_status(hausdorffs(&row, 1, &column, 1, 4, test_case.points, &distance, sizeof(distance),
                                           rotation, &unbounded, nullptr));
            stats.expect_true(std::isfinite(distance) &&
                                  std::fabs(distance - test_case.expected) <= relative_bound * test_case.expected,
                              "a range-edge cloud scores off its exact distance");
        }
    }

    // Each special value sits in clouds read up to their count. A NaN or an infinite coordinate
    // read in the row or the column scores NaN with a NaN rotation against a finite cloud, and a
    // finite one sits in both, which score zero against each other within the bound
    for (special_case_t const &sweep : special_cases()) {
        std::size_t const points = nk::divide_round_up(special_width(sweep), 3), width = points * 3;
        std::size_t const stride = width + 3;
        nk::vector<scalar_type_> clean = make_vector<scalar_type_>(2 * stride);
        nk::vector<scalar_type_> special = make_vector<scalar_type_>(2 * stride);
        for (std::size_t index = 0; index != 2 * stride; ++index)
            clean[index] = special[index] = narrow<scalar_type_>(static_cast<nk_f64_t>(index * 7 % 17) / 16 - 0.5);
        if (!place_special(sweep, special, 1, width, stride)) continue;
        bool finite = true;
        nk_f64_t largest = 0;
        for (std::size_t index = 0; index != width; ++index) {
            nk_f64_t const value = to_double(special[index]);
            finite &= std::isfinite(value), largest = nk::max_of(largest, std::fabs(value));
        }
        nk::vector<scalar_type_> const &row_cloud = finite || sweep.index % 2 == 0 ? special : clean;
        nk::vector<scalar_type_> const &column_cloud = finite || sweep.index % 2 == 1 ? special : clean;
        for (typename scalar_type_::shapes_pack_kernel_t const packer : {pack, pack_normalized}) {
            void const *row = pack_points<scalar_type_>(row_cloud.raw_values_data(), points, row_storage, pack_size,
                                                        packer);
            void const *column = pack_points<scalar_type_>(column_cloud.raw_values_data(), points, column_storage,
                                                           pack_size, packer);
            if (!stats.expect_true(row && column, "a special-values cloud did not pack")) return stats;
            distance = 0;
            for (nk_f32_t &entry : rotation) entry = 0;
            stats.expect_status(hausdorffs(&row, 1, &column, 1, points, points, &distance, sizeof(distance), rotation,
                                           &unbounded, nullptr));
            nk_f64_t const expected = finite ? 0 : std::numeric_limits<nk_f64_t>::quiet_NaN();
            nk_f64_t const bound = finite ? relative_bound * (packer == pack ? largest : 1) : 0;
            if (!special_value_holds(distance_wrapper_t::from_raw(distance), expected, bound))
                report_special_failure("hausdorffs", sweep, 0, distance, expected);
            for (nk_f32_t entry : rotation)
                stats.expect_true(finite != std::isnan(entry),
                                  "a rotation is NaN past finite clouds or a number past non-finite ones");
        }
    }
    return stats;
}

/** Coincident clouds of 2 and 3 points pack to zero radii, the tiniest grid transport costs can lie
 *  on, and the @p transport between them returns, at a zero distance. */
error_stats_t test_coincident_fast_math(f16_t::shapes_pack_size_kernel_t pack_size, f16_t::shapes_pack_kernel_t pack,
                                        f16_t::shapes_packed_workspace_kernel_t workspace_query,
                                        f16_t::wassersteinprocrustes_packed_kernel_t transport) {
    error_stats_t stats(comparison_family_t::exact_k);
    nk_f64_t const points[3 * 3] = {1, 2, -3, 1, 2, -3, 1, 2, -3};
    nk::vector<nk::byte_t> row_storage, column_storage, scratch;
    void const *row = pack_cloud<f16_t>(points, 2, row_storage, pack_size, pack);
    void const *column = pack_cloud<f16_t>(points, 3, column_storage, pack_size, pack);
    if (!stats.expect_true(row && column, "a coincident cloud did not pack")) return stats;
    nk_workspace_t workspace {};
    if (!stats.expect_status(workspace_query(2, 3, &workspace, nullptr))) return stats;
    resize_vector(scratch, workspace.device.fastest_bytes);
    nk_f32_t distance = std::numeric_limits<nk_f32_t>::quiet_NaN();
    stats.expect_status(transport(&row, 1, &column, 1, 2, 3, &distance, sizeof(distance), nullptr, scratch.data(),
                                  scratch.size_bytes(), nullptr));
    stats.expect_true(distance == 0, "coincident clouds score above zero");
    return stats;
}

/** A compensated sum whose compensation subtracted infinities returns its plain sum, ±∞, as its
 *  NaN test reads the total's bits, which these flags leave alone. */
error_stats_t test_compensated_sum_fast_math() {
    error_stats_t stats(comparison_family_t::bounded_k);
    nk_f64_t volatile infinity = std::numeric_limits<nk_f64_t>::infinity();
    for (nk_f64_t sign : {1.0, -1.0}) {
        nk_f64_t const sum = sign * infinity, compensation = infinity - infinity;
        stats.expect_true(std::isnan(compensation), "infinity minus infinity gave a number");
        stats.expect_true(nk_f64_compensated_sum_(sum, compensation) == sum,
                          "an f64 compensated sum let a NaN compensation through");
        stats.expect_true(nk_f32_compensated_sum_((nk_f32_t)sum, (nk_f32_t)compensation) == (nk_f32_t)sum,
                          "an f32 compensated sum let a NaN compensation through");
    }
    return stats;
}

} // namespace

void run_shapes_fast_math_cases() {
    auto const serial = nk_cap_serial_k;
    run_kernel_case("test_compensated_sum_fast_math", test_compensated_sum_fast_math, serial);
    run_kernel_case("test_shapes_fast_math<f64_t>(nk_hausdorffs_packed_f64_serial)", test_shapes_fast_math<f64_t>,
                    serial, nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial,
                    nk_shapes_pack_normalized_f64_serial, nk_hausdorffs_packed_f64_serial);
    run_kernel_case("test_shapes_fast_math<f32_t>(nk_hausdorffs_packed_f32_serial)", test_shapes_fast_math<f32_t>,
                    serial, nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial,
                    nk_shapes_pack_normalized_f32_serial, nk_hausdorffs_packed_f32_serial);
    run_kernel_case("test_shapes_fast_math<f16_t>(nk_hausdorffs_packed_f16_serial)", test_shapes_fast_math<f16_t>,
                    serial, nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial,
                    nk_shapes_pack_normalized_f16_serial, nk_hausdorffs_packed_f16_serial);
    run_kernel_case("test_coincident_fast_math(nk_wassersteinprocrustes_packed_f16_serial)", test_coincident_fast_math,
                    serial, nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial,
                    nk_wassersteinprocrustes_packed_workspace_f16_serial, nk_wassersteinprocrustes_packed_f16_serial);
    run_kernel_case("test_coincident_fast_math(nk_gromovwassersteins_packed_f16_serial)", test_coincident_fast_math,
                    serial, nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial,
                    nk_gromovwassersteins_packed_workspace_f16_serial, nk_gromovwassersteins_packed_f16_serial);
#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("test_coincident_fast_math(nk_wassersteinprocrustes_packed_f16_haswell)", test_coincident_fast_math,
                    haswell, nk_shapes_pack_size_f16_haswell, nk_shapes_pack_f16_haswell,
                    nk_wassersteinprocrustes_packed_workspace_f16_haswell, nk_wassersteinprocrustes_packed_f16_haswell);
    run_kernel_case("test_coincident_fast_math(nk_gromovwassersteins_packed_f16_haswell)", test_coincident_fast_math,
                    haswell, nk_shapes_pack_size_f16_haswell, nk_shapes_pack_f16_haswell,
                    nk_gromovwassersteins_packed_workspace_f16_haswell, nk_gromovwassersteins_packed_f16_haswell);
#endif // NUMKONG_TARGET_HASWELL
}

} // namespace ashvardanian::numkong::test
