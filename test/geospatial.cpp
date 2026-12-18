/**
 *  @file test/geospatial.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief Many-to-many 3D squares, Haversine, Vincenty and terrain clearance tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "geospatial.hpp" // `test_geodesics_packed`, `test_terrain_packed`

namespace ashvardanian::numkong::test {

using sqeuclideans3d_i32_kernel_t = nk_status_t (*)(nk_i32_t const *, nk_size_t, nk_i32_t const *, nk_size_t,
                                                    nk_u64_t *, nk_size_t, nk_stream_t);
using sqeuclideans3d_f64_kernel_t = nk_status_t (*)(nk_f64_t const *, nk_size_t, nk_f64_t const *, nk_size_t,
                                                    nk_f64_t *, nk_size_t, nk_stream_t);

/** One case: squared distances shaped @b [rows,columns] between row and column points in 3D. */
struct sqeuclideans3d_case_t {

    /** Row points. */
    std::size_t rows;

    /** Column points. */
    std::size_t columns;
};

/** The row a failed case prints, like "17×33". */
std::string format_as(sqeuclideans3d_case_t const &test_case) {
    return fmt::format("{}×{}", test_case.rows, test_case.columns);
}

/** The configured shape, then single cells and odd edges off every vector width. */
std::vector<sqeuclideans3d_case_t> sqeuclideans3d_cases() {
    return {{test_run.settings.matrix_height, test_run.settings.matrix_width}, {1, 1}, {2, 3}, {3, 2}, {17, 33}};
}

/** One @c test_sqeuclideans3d_i32 case: random Earth-fixed centimetres, the first column on the
 *  first row to pin the zero. */
void check_sqeuclideans3d_i32_case(error_stats_t &stats, sqeuclideans3d_i32_kernel_t kernel,
                                   split_mix_generator_t &generator, sqeuclideans3d_case_t const &test_case) {
    // Earth-fixed centimetres reach ±6.4e8 on the surface, so their differences fit 32 bits.
    std::uniform_int_distribution<nk_i32_t> coordinate(-680'000'000, 680'000'000);
    std::size_t const rows = test_case.rows, columns = test_case.columns;
    nk::matrix<nk_i32_t> a_storage, b_storage;
    nk::matrix<nk_u64_t> result_storage;
    auto a = resize_matrix(a_storage, rows, 3), b = resize_matrix(b_storage, columns, 3);
    auto results = resize_matrix(result_storage, rows, columns);
    // A cell the kernel skips reads as zero.
    std::fill_n(results.data(), results.numel(), 0);
    for (auto &value : a.dims()) value = coordinate(generator);
    for (auto &value : b.dims()) value = coordinate(generator);
    for (std::size_t axis = 0; axis != 3; ++axis) b[0, axis] = a[0, axis];
    if (!stats.expect_status(
            kernel(a.data(), rows, b.data(), columns, results.data(), columns * sizeof(nk_u64_t), nullptr)))
        return;
    for (std::size_t row = 0; row != rows; ++row)
        for (std::size_t column = 0; column != columns; ++column) {
            nk_u64_t expected = 0;
            for (std::size_t axis = 0; axis != 3; ++axis) {
                nk_i64_t const difference = (nk_i64_t)a[row, axis] - (nk_i64_t)b[column, axis];
                expected += (nk_u64_t)(difference * difference);
            }
            stats.accumulate(results[row, column], expected);
        }
}

/** Exact squares of Earth-fixed centimetres against brute force in 64-bit integers, over
 *  @c sqeuclideans3d_cases through @c check_sqeuclideans3d_i32_case until the deadline. */
error_stats_t test_sqeuclideans3d_i32(sqeuclideans3d_i32_kernel_t kernel) {
    error_stats_t stats(comparison_family_t::exact_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<sqeuclideans3d_case_t> const cases = sqeuclideans3d_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        sqeuclideans3d_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_sqeuclideans3d_i32_case(stats, kernel, generator, test_case);
    }
    return stats;
}

/** One @c test_sqeuclideans3d_f64 case: random doubles within 10⁷ of the origin. */
void check_sqeuclideans3d_f64_case(error_stats_t &stats, sqeuclideans3d_f64_kernel_t kernel,
                                   split_mix_generator_t &generator, sqeuclideans3d_case_t const &test_case) {
    using reference_t = reference_for<f64_t>;
    std::uniform_real_distribution<double> coordinate(-1e7, 1e7);
    std::size_t const rows = test_case.rows, columns = test_case.columns;
    nk::matrix<nk_f64_t> a_storage, b_storage, result_storage;
    auto a = resize_matrix(a_storage, rows, 3), b = resize_matrix(b_storage, columns, 3);
    auto results = resize_matrix(result_storage, rows, columns);
    // A cell the kernel skips reads as zero.
    std::fill_n(results.data(), results.numel(), 0);
    for (auto &value : a.dims()) value = coordinate(generator);
    for (auto &value : b.dims()) value = coordinate(generator);
    if (!stats.expect_status(
            kernel(a.data(), rows, b.data(), columns, results.data(), columns * sizeof(nk_f64_t), nullptr)))
        return;
    for (std::size_t row = 0; row != rows; ++row)
        for (std::size_t column = 0; column != columns; ++column) {
            reference_t expected {};
            for (std::size_t axis = 0; axis != 3; ++axis) {
                reference_t const difference = reference_t(a[row, axis]) - reference_t(b[column, axis]);
                expected = expected + difference * difference;
            }
            // Squares are non-negative, so the distance is its own magnitude
            stats.accumulate(f64_t(results[row, column]), tracked<reference_t>(expected, to_double(expected)));
        }
}

/** Dot2 squares of doubles against the double-double sum of exact differences, over
 *  @c sqeuclideans3d_cases through @c check_sqeuclideans3d_f64_case until the deadline. */
error_stats_t test_sqeuclideans3d_f64(sqeuclideans3d_f64_kernel_t kernel) {
    error_stats_t stats(nk_sqeuclidean_error_bound(nk_f64_k, 3));
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<sqeuclideans3d_case_t> const cases = sqeuclideans3d_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        sqeuclideans3d_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_sqeuclideans3d_f64_case(stats, kernel, generator, test_case);
    }
    return stats;
}

void run_geospatial_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("nk_sqeuclideans3d_i32_serial", test_sqeuclideans3d_i32, serial, nk_sqeuclideans3d_i32_serial);
    run_kernel_case("nk_sqeuclideans3d_f64_serial", test_sqeuclideans3d_f64, serial, nk_sqeuclideans3d_f64_serial);
    run_kernel_case("nk_haversines_packed_f64_serial", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>,
                    serial, nk_haversines_pack_size_f64_serial, nk_haversines_pack_f64_serial,
                    nk_haversines_packed_f64_serial);
    run_kernel_case("nk_vincentys_packed_f64_serial", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>,
                    serial, nk_vincentys_pack_size_f64_serial, nk_vincentys_pack_f64_serial,
                    nk_vincentys_packed_f64_serial);
    run_kernel_case("nk_clearances_packed_f32_serial", test_terrain_packed<f32_t>, serial,
                    nk_terrain_pack_size_f32_serial, nk_terrain_pack_f32_serial, nk_terrain_heights_packed_f32_serial,
                    nk_clearances_packed_f32_serial);

    run_kernel_case("nk_sqeuclideans3d_i32_best", test_sqeuclideans3d_i32, serial,
                    cpu_best<nk_sqeuclideans3d_i32_best>);
    run_kernel_case("nk_sqeuclideans3d_f64_best", test_sqeuclideans3d_f64, serial,
                    cpu_best<nk_sqeuclideans3d_f64_best>);
    run_kernel_case("nk_haversines_packed_f64_best", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>,
                    serial, nk_haversines_pack_size_f64_serial, nk_haversines_pack_f64_serial,
                    cpu_best<nk_haversines_packed_f64_best>);
    run_kernel_case("nk_haversines_pack_f64_best", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>, serial,
                    cpu_best<nk_haversines_pack_size_f64_best>, cpu_best<nk_haversines_pack_f64_best>,
                    cpu_best<nk_haversines_packed_f64_best>);
    run_kernel_case("nk_vincentys_packed_f64_best", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>, serial,
                    nk_vincentys_pack_size_f64_serial, nk_vincentys_pack_f64_serial,
                    cpu_best<nk_vincentys_packed_f64_best>);
    run_kernel_case("nk_vincentys_pack_f64_best", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>, serial,
                    cpu_best<nk_vincentys_pack_size_f64_best>, cpu_best<nk_vincentys_pack_f64_best>,
                    cpu_best<nk_vincentys_packed_f64_best>);
    run_kernel_case("nk_clearances_packed_f32_best", test_terrain_packed<f32_t>, serial,
                    nk_terrain_pack_size_f32_serial, nk_terrain_pack_f32_serial, nk_terrain_heights_packed_f32_serial,
                    cpu_best<nk_clearances_packed_f32_best>);
    run_kernel_case("nk_terrain_pack_f32_best", test_terrain_packed<f32_t>, serial,
                    cpu_best<nk_terrain_pack_size_f32_best>, cpu_best<nk_terrain_pack_f32_best>,
                    cpu_best<nk_terrain_heights_packed_f32_best>, cpu_best<nk_clearances_packed_f32_best>);

#if NUMKONG_TARGET_NEON
    auto const neon = nk_cap_neon_k;
    run_kernel_case("nk_sqeuclideans3d_i32_neon", test_sqeuclideans3d_i32, neon, nk_sqeuclideans3d_i32_neon);
    run_kernel_case("nk_sqeuclideans3d_f64_neon", test_sqeuclideans3d_f64, neon, nk_sqeuclideans3d_f64_neon);
    run_kernel_case("nk_haversines_packed_f64_neon", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>, neon,
                    nk_haversines_pack_size_f64_neon, nk_haversines_pack_f64_neon, nk_haversines_packed_f64_neon);
    run_kernel_case("nk_vincentys_packed_f64_neon", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>, neon,
                    nk_vincentys_pack_size_f64_neon, nk_vincentys_pack_f64_neon, nk_vincentys_packed_f64_neon);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("nk_sqeuclideans3d_i32_haswell", test_sqeuclideans3d_i32, haswell, nk_sqeuclideans3d_i32_haswell);
    run_kernel_case("nk_sqeuclideans3d_f64_haswell", test_sqeuclideans3d_f64, haswell, nk_sqeuclideans3d_f64_haswell);
    run_kernel_case("nk_haversines_packed_f64_haswell", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>,
                    haswell, nk_haversines_pack_size_f64_haswell, nk_haversines_pack_f64_haswell,
                    nk_haversines_packed_f64_haswell);
    run_kernel_case("nk_vincentys_packed_f64_haswell", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>,
                    haswell, nk_vincentys_pack_size_f64_haswell, nk_vincentys_pack_f64_haswell,
                    nk_vincentys_packed_f64_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
    auto const skylake = nk_cap_skylake_k;
    run_kernel_case("nk_sqeuclideans3d_i32_skylake", test_sqeuclideans3d_i32, skylake, nk_sqeuclideans3d_i32_skylake);
    run_kernel_case("nk_sqeuclideans3d_f64_skylake", test_sqeuclideans3d_f64, skylake, nk_sqeuclideans3d_f64_skylake);
    run_kernel_case("nk_haversines_packed_f64_skylake", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>,
                    skylake, nk_haversines_pack_size_f64_skylake, nk_haversines_pack_f64_skylake,
                    nk_haversines_packed_f64_skylake);
    run_kernel_case("nk_vincentys_packed_f64_skylake", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>,
                    skylake, nk_vincentys_pack_size_f64_skylake, nk_vincentys_pack_f64_skylake,
                    nk_vincentys_packed_f64_skylake);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_RVV
    auto const rvv = nk_cap_rvv_k;
    run_kernel_case("nk_sqeuclideans3d_i32_rvv", test_sqeuclideans3d_i32, rvv, nk_sqeuclideans3d_i32_rvv);
    run_kernel_case("nk_sqeuclideans3d_f64_rvv", test_sqeuclideans3d_f64, rvv, nk_sqeuclideans3d_f64_rvv);
    run_kernel_case("nk_haversines_packed_f64_rvv", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>, rvv,
                    nk_haversines_pack_size_f64_rvv, nk_haversines_pack_f64_rvv, nk_haversines_packed_f64_rvv);
    run_kernel_case("nk_vincentys_packed_f64_rvv", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>, rvv,
                    nk_vincentys_pack_size_f64_rvv, nk_vincentys_pack_f64_rvv, nk_vincentys_packed_f64_rvv);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
    auto const v128relaxed = nk_cap_v128relaxed_k;
    run_kernel_case("nk_sqeuclideans3d_i32_v128relaxed", test_sqeuclideans3d_i32, v128relaxed,
                    nk_sqeuclideans3d_i32_v128relaxed);
    run_kernel_case("nk_sqeuclideans3d_f64_v128relaxed", test_sqeuclideans3d_f64, v128relaxed,
                    nk_sqeuclideans3d_f64_v128relaxed);
    run_kernel_case("nk_haversines_packed_f64_v128relaxed", test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k>,
                    v128relaxed, nk_haversines_pack_size_f64_v128relaxed, nk_haversines_pack_f64_v128relaxed,
                    nk_haversines_packed_f64_v128relaxed);
    run_kernel_case("nk_vincentys_packed_f64_v128relaxed", test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k>,
                    v128relaxed, nk_vincentys_pack_size_f64_v128relaxed, nk_vincentys_pack_f64_v128relaxed,
                    nk_vincentys_packed_f64_v128relaxed);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_POWERVSX
    auto const powervsx = nk_cap_powervsx_k;
    run_kernel_case("nk_sqeuclideans3d_i32_powervsx", test_sqeuclideans3d_i32, powervsx,
                    nk_sqeuclideans3d_i32_powervsx);
    run_kernel_case("nk_sqeuclideans3d_f64_powervsx", test_sqeuclideans3d_f64, powervsx,
                    nk_sqeuclideans3d_f64_powervsx);
#endif // NUMKONG_TARGET_POWERVSX
}

} // namespace ashvardanian::numkong::test
