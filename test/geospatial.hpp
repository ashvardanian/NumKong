/**
 *  @file test/geospatial.hpp
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief Backend-neutral geodesic and terrain scenarios, run on the host and on devices alike.
 *
 *  Every scenario is a template over its kernels and a backend owning where the operands live and
 *  when results become readable, @c host_backend_t by default. Each judges a backend against the
 *  same references: geodesics against their formulas in double-double, and heights and clearances
 *  against their templates, visiting every crossing without the pyramid in the kernels' arithmetic.
 */
#pragma once
#ifndef NUMKONG_TEST_GEOSPATIAL_HPP
#define NUMKONG_TEST_GEOSPATIAL_HPP

#include <cmath>   // `std::sqrt`, `std::floor`
#include <cstring> // `std::memcmp`, `std::memcpy`

#include <limits>      // `std::numeric_limits`
#include <random>      // `std::normal_distribution`, `std::uniform_real_distribution`
#include <string>      // `std::string`
#include <string_view> // `std::string_view`
#include <vector>      // `std::vector`

#include "numkong/geospatial.h" // `nk_haversines_error_bound`, `nk_vincentys_error_bound`
#include "numkong/geospatial.hpp" // `matrix_view`
#include "numkong/random.hpp" // `nk::fill_coordinates`

#include "harness.hpp" // `error_stats_t`, `to_double`

namespace ashvardanian::numkong::test {

/**
 *  @brief Great-circle metres between every row and every column point on the mean sphere,
 *      through the haversine 2R · atan2(√h, √(1 − h)) evaluated in the reference type of
 *      @p scalar_type_, where h = sin²(Δφ / 2) + cos φ₁ · cos φ₂ · sin²(Δλ / 2).
 *  @param[in] a_latitudes Row latitudes, in radians.
 *  @param[in] a_longitudes Row longitudes, in radians.
 *  @param[in] b_latitudes Column latitudes, in radians.
 *  @param[in] b_longitudes Column longitudes, in radians.
 *  @param[out] results The @b [rows,columns] distances in metres.
 */
template <a_numeric_dtype scalar_type_>
void haversines_reference(nk::vector_view<scalar_type_> a_latitudes, nk::vector_view<scalar_type_> a_longitudes,
                          nk::vector_view<scalar_type_> b_latitudes, nk::vector_view<scalar_type_> b_longitudes,
                          nk::matrix_span<reference_for<scalar_type_>> results) noexcept {
    using precision_t = reference_for<scalar_type_>;
    precision_t const earth_radius = precision_t(NUMKONG_EARTH_MEAN_RADIUS);
    precision_t const half = precision_t(0.5), one = precision_t(1.0), two = precision_t(2.0);
    for (std::size_t row = 0; row != a_latitudes.size(); ++row) {
        precision_t const first_latitude = precision_t(a_latitudes[row]);
        precision_t const first_longitude = precision_t(a_longitudes[row]);
        for (std::size_t column = 0; column != b_latitudes.size(); ++column) {
            precision_t const second_latitude = precision_t(b_latitudes[column]);
            precision_t const second_longitude = precision_t(b_longitudes[column]);
            precision_t const sin_latitude_half = ((second_latitude - first_latitude) * half).sin();
            precision_t const sin_longitude_half = ((second_longitude - first_longitude) * half).sin();
            precision_t const haversine = sin_latitude_half * sin_latitude_half +
                                          first_latitude.cos() * second_latitude.cos() * sin_longitude_half *
                                              sin_longitude_half;
            precision_t const angle = two *
                                      square_root_reference(haversine).atan2(square_root_reference(one - haversine));
            results.operator[](row, column) = earth_radius * angle;
        }
    }
}

/** Geodesic metres on the WGS-84 ellipsoid between two points, given the sines and cosines of
 *  their reduced latitudes and the @p longitude_difference from the first to the second, through
 *  Vincenty's inverse formula in @p precision_type_. */
template <a_numeric_dtype precision_type_>
precision_type_ vincenty_reference_(precision_type_ sin_reduced_first, precision_type_ cos_reduced_first,
                                    precision_type_ sin_reduced_second, precision_type_ cos_reduced_second,
                                    precision_type_ longitude_difference) noexcept {
    using precision_t = precision_type_;
    precision_t const equatorial_radius = precision_t(NUMKONG_EARTH_ELLIPSOID_EQUATORIAL_RADIUS);
    precision_t const flattening = precision_t(1.0) / precision_t(NUMKONG_EARTH_ELLIPSOID_INVERSE_FLATTENING);
    precision_t const polar_radius = equatorial_radius * (precision_t(1.0) - flattening);
    precision_t const convergence_threshold = precision_t(NUMKONG_VINCENTY_CONVERGENCE_THRESHOLD_F64);
    precision_t lambda = longitude_difference;
    precision_t sin_angular_distance, cos_angular_distance, angular_distance;
    precision_t cos_squared_azimuth, cos_double_angular_midpoint;
    bool coincident = false;
    for (int iteration = 0; iteration != NUMKONG_VINCENTY_MAX_ITERATIONS; ++iteration) {
        precision_t const sin_lambda = lambda.sin(), cos_lambda = lambda.cos();
        precision_t const cross_term = cos_reduced_second * sin_lambda;
        precision_t const mixed_term = cos_reduced_first * sin_reduced_second -
                                       sin_reduced_first * cos_reduced_second * cos_lambda;
        sin_angular_distance = square_root_reference(cross_term * cross_term + mixed_term * mixed_term);
        if (sin_angular_distance == precision_t(0.0)) {
            coincident = true;
            break;
        }
        cos_angular_distance = sin_reduced_first * sin_reduced_second +
                               cos_reduced_first * cos_reduced_second * cos_lambda;
        angular_distance = sin_angular_distance.atan2(cos_angular_distance);
        precision_t const sin_azimuth = cos_reduced_first * cos_reduced_second * sin_lambda / sin_angular_distance;
        cos_squared_azimuth = precision_t(1.0) - sin_azimuth * sin_azimuth;
        cos_double_angular_midpoint = cos_squared_azimuth != precision_t(0.0)
                                          ? cos_angular_distance - precision_t(2.0) * sin_reduced_first *
                                                                       sin_reduced_second / cos_squared_azimuth
                                          : precision_t(0.0);
        precision_t const correction_factor =
            flattening / precision_t(16.0) * cos_squared_azimuth *
            (precision_t(4.0) + flattening * (precision_t(4.0) - precision_t(3.0) * cos_squared_azimuth));
        precision_t const lambda_previous = lambda;
        lambda = longitude_difference +
                 (precision_t(1.0) - correction_factor) * flattening * sin_azimuth *
                     (angular_distance + correction_factor * sin_angular_distance *
                                             (cos_double_angular_midpoint +
                                              correction_factor * cos_angular_distance *
                                                  (precision_t(-1.0) + precision_t(2.0) * cos_double_angular_midpoint *
                                                                           cos_double_angular_midpoint)));
        if (!((lambda - lambda_previous).abs() > convergence_threshold)) break;
    }
    if (coincident) return precision_t(0.0);
    precision_t const u_squared = cos_squared_azimuth *
                                  (equatorial_radius * equatorial_radius - polar_radius * polar_radius) /
                                  (polar_radius * polar_radius);
    precision_t const series_a =
        precision_t(1.0) +
        u_squared / precision_t(16384.0) *
            (precision_t(4096.0) +
             u_squared * (precision_t(-768.0) + u_squared * (precision_t(320.0) - precision_t(175.0) * u_squared)));
    precision_t const series_b =
        u_squared / precision_t(1024.0) *
        (precision_t(256.0) +
         u_squared * (precision_t(-128.0) + u_squared * (precision_t(74.0) - precision_t(47.0) * u_squared)));
    precision_t const angular_correction =
        series_b * sin_angular_distance *
        (cos_double_angular_midpoint +
         series_b / precision_t(4.0) *
             (cos_angular_distance *
                  (precision_t(-1.0) + precision_t(2.0) * cos_double_angular_midpoint * cos_double_angular_midpoint) -
              series_b / precision_t(6.0) * cos_double_angular_midpoint *
                  (precision_t(-3.0) + precision_t(4.0) * sin_angular_distance * sin_angular_distance) *
                  (precision_t(-3.0) + precision_t(4.0) * cos_double_angular_midpoint * cos_double_angular_midpoint)));
    return polar_radius * series_a * (angular_distance - angular_correction);
}

/** Geodesic metres on the WGS-84 ellipsoid between every row and every column point, through
 *  Vincenty's inverse formula in the reference type of @p scalar_type_, with the reduced latitudes
 *  taken through atan2 to stay finite at the poles; parameters as @c haversines_reference. */
template <a_numeric_dtype scalar_type_>
void vincentys_reference(nk::vector_view<scalar_type_> a_latitudes, nk::vector_view<scalar_type_> a_longitudes,
                         nk::vector_view<scalar_type_> b_latitudes, nk::vector_view<scalar_type_> b_longitudes,
                         nk::matrix_span<reference_for<scalar_type_>> results) noexcept {
    using precision_t = reference_for<scalar_type_>;
    precision_t const flattening = precision_t(1.0) / precision_t(NUMKONG_EARTH_ELLIPSOID_INVERSE_FLATTENING);
    auto reduced = [&](scalar_type_ latitude) noexcept {
        precision_t const angle = precision_t(latitude);
        return ((precision_t(1.0) - flattening) * angle.sin()).atan2(angle.cos());
    };

    for (std::size_t row = 0; row != a_latitudes.size(); ++row) {
        precision_t const reduced_first = reduced(a_latitudes[row]);
        for (std::size_t column = 0; column != b_latitudes.size(); ++column) {
            precision_t const reduced_second = reduced(b_latitudes[column]);
            precision_t const longitude_difference = precision_t(b_longitudes[column]) - precision_t(a_longitudes[row]);
            results.operator[](row, column) = vincenty_reference_<precision_t>(
                reduced_first.sin(), reduced_first.cos(), reduced_second.sin(), reduced_second.cos(),
                longitude_difference);
        }
    }
}

/** Bilinear heights at the @b [column,row] coordinates of @p points on the grid @p heights.
 *  Interpolate the four surrounding samples in F64, using the last cell for a point on the far edge
 *  and repeating a sample along a singleton axis. Write NaN for points off the grid. */
inline void terrain_heights_reference(nk::matrix_view<f32_t> heights, nk::matrix_view<f32_t> points,
                                      nk::vector_span<f64_t> results) noexcept {
    using math_t = f64_t;
    std::size_t const rows = heights.extent(0), columns = heights.extent(1);
    math_t const zero(0.0), last_row(to_double(rows - 1)), last_column(to_double(columns - 1));
    auto const height = [&](std::size_t row, std::size_t column) noexcept {
        return widen<math_t>(heights.operator[](row, column));
    };
    // The index of the cell a coordinate on the grid falls in, its fraction left to interpolate
    auto const cell = [](math_t coordinate) noexcept {
        std::size_t index = static_cast<std::size_t>(to_double(coordinate));
        if (coordinate < math_t(to_double(index))) --index;
        return index;
    };
    for (std::size_t point = 0; point != points.extent(0); ++point) {
        math_t const column(to_double(points.operator[](point, 0)));
        math_t const row(to_double(points.operator[](point, 1)));
        if (!(zero <= column && column <= last_column && zero <= row && row <= last_row)) {
            results[point] = math_t(std::numeric_limits<double>::quiet_NaN());
            continue;
        }
        std::size_t column_first = cell(column), row_first = cell(row);
        if (column_first + 1 == columns && columns > 1) --column_first;
        if (row_first + 1 == rows && rows > 1) --row_first;
        std::size_t const column_second = columns > 1 ? column_first + 1 : column_first;
        std::size_t const row_second = rows > 1 ? row_first + 1 : row_first;
        math_t const column_fraction = column - math_t(to_double(column_first));
        math_t const row_fraction = row - math_t(to_double(row_first));
        math_t const north_west = height(row_first, column_first), north_east = height(row_first, column_second);
        math_t const south_west = height(row_second, column_first), south_east = height(row_second, column_second);
        math_t const north = north_west + column_fraction * (north_east - north_west);
        math_t const south = south_west + column_fraction * (south_east - south_west);
        results[point] = north + row_fraction * (south - north);
    }
}

/** Clearances from every row viewpoint to every column target over @p heights, in metres. Evaluate
 *  the sight line at every grid crossing in F64, including curvature and @p refraction, and retain
 *  its lowest gap above the terrain without using the kernel's height pyramid. An endpoint off the
 *  grid gives NaN. A target outside the viewpoint's field of view gives −∞. */
inline void clearances_reference(nk::matrix_view<f32_t> heights, f64_t grid_row_metres, f64_t grid_column_metres,
                                 nk::matrix_view<f32_t> viewpoints, nk::matrix_view<f32_t> views,
                                 nk::matrix_view<f32_t> targets, f64_t refraction,
                                 nk::matrix_span<f64_t> results) noexcept {
    using math_t = f64_t;
    std::size_t const grid_rows = heights.extent(0), grid_columns = heights.extent(1);
    std::size_t const rows = viewpoints.extent(0), columns = targets.extent(0);
    math_t const zero(0.0), one(1.0), two(2.0);
    math_t const last_row(to_double(grid_rows - 1)), last_column(to_double(grid_columns - 1));
    math_t const row_metres(grid_row_metres.raw_), column_metres(grid_column_metres.raw_);
    math_t const drop_scale = (one - math_t(refraction.raw_)) / (two * math_t(NUMKONG_EARTH_MEAN_RADIUS));
    math_t const full_turn(2 * 3.14159265358979323846);
    auto const height = [&](std::size_t row, std::size_t column) noexcept {
        return widen<math_t>(heights.operator[](row, column));
    };
    auto const cell = [](math_t coordinate) noexcept {
        std::size_t index = static_cast<std::size_t>(to_double(coordinate));
        if (coordinate < math_t(to_double(index))) --index;
        return index;
    };
    // Both ends lie on the grid, so only a rounding near an edge can step a crossing outside it
    auto const clamp = [&](math_t coordinate, math_t last) noexcept {
        return coordinate < zero ? zero : (last < coordinate ? last : coordinate);
    };
    // A view of azimuth, elevation, field and range, all optional, hides what falls outside it
    auto const outside = [&](math_t east, math_t north, math_t up, std::size_t row) noexcept {
        math_t const azimuth = widen<math_t>(views.operator[](row, 0)),
                     elevation = widen<math_t>(views.operator[](row, 1)),
                     field = widen<math_t>(views.operator[](row, 2));
        math_t const range = widen<math_t>(views.operator[](row, 3));
        math_t const slant = square_root_reference(east * east + north * north + up * up);
        if (range == range && range < slant) return true;
        if (azimuth != azimuth || !(field < full_turn)) return false;
        math_t const half_field = field / two;
        if (elevation != elevation) {
            math_t const ground = square_root_reference(east * east + north * north);
            if (ground == zero) return false;
            return (east * azimuth.sin() + north * azimuth.cos()) / ground < half_field.cos();
        }
        if (slant == zero) return false;
        math_t const cos_elevation = elevation.cos();
        math_t const along = east * azimuth.sin() * cos_elevation + north * azimuth.cos() * cos_elevation +
                             up * elevation.sin();
        return along / slant < half_field.cos();
    };
    for (std::size_t row = 0; row != rows; ++row)
        for (std::size_t column = 0; column != columns; ++column) {
            math_t const column_start = widen<math_t>(viewpoints.operator[](row, 0)),
                         row_start = widen<math_t>(viewpoints.operator[](row, 1));
            math_t const height_start = widen<math_t>(viewpoints.operator[](row, 2));
            bool const viewpoint_on_grid = zero <= column_start && column_start <= last_column && zero <= row_start &&
                                           row_start <= last_row;
            math_t const column_end = widen<math_t>(targets.operator[](column, 0)),
                         row_end = widen<math_t>(targets.operator[](column, 1));
            if (!viewpoint_on_grid ||
                !(zero <= column_end && column_end <= last_column && zero <= row_end && row_end <= last_row)) {
                results.operator[](row, column) = math_t(std::numeric_limits<double>::quiet_NaN());
                continue;
            }
            math_t const column_delta = column_end - column_start, row_delta = row_end - row_start;
            math_t const east = column_delta * column_metres, south = row_delta * row_metres;
            math_t const distance = square_root_reference(east * east + south * south);
            math_t const height_delta = widen<math_t>(targets.operator[](column, 2)) -
                                        drop_scale * distance * distance - height_start;
            if (views && outside(east, -south, height_delta, row)) {
                results.operator[](row, column) = math_t(-std::numeric_limits<double>::infinity());
                continue;
            }
            math_t clearance(std::numeric_limits<double>::infinity());
            auto const fold = [&](math_t u, math_t first, math_t second, math_t fraction) noexcept {
                math_t const ground = fraction == zero ? first : first + fraction * (second - first);
                if (ground != ground) return;
                math_t const along = u * distance;
                math_t const gap = height_start + u * height_delta - (ground - drop_scale * along * along);
                if (gap < clearance) clearance = gap;
            };
            for (std::size_t line = 0; line != grid_columns && column_delta != zero; ++line) {
                math_t const u = (math_t(to_double(line)) - column_start) / column_delta;
                if (!(zero < u && u < one)) continue;
                math_t const crossing = clamp(row_start + u * row_delta, last_row);
                std::size_t const first = cell(crossing), second = first + 1 < grid_rows ? first + 1 : first;
                fold(u, height(first, line), height(second, line), crossing - math_t(to_double(first)));
            }
            for (std::size_t line = 0; line != grid_rows && row_delta != zero; ++line) {
                math_t const u = (math_t(to_double(line)) - row_start) / row_delta;
                if (!(zero < u && u < one)) continue;
                math_t const crossing = clamp(column_start + u * column_delta, last_column);
                std::size_t const first = cell(crossing), second = first + 1 < grid_columns ? first + 1 : first;
                fold(u, height(line, first), height(line, second), crossing - math_t(to_double(first)));
            }
            results.operator[](row, column) = clearance;
        }
}

/** Where the points of one geodesics case lie. */
enum class geodesics_values_t {

    /** Anywhere within the cap of a common centre, each paired column within its separation of
     *  its row. */
    anywhere_k,

    /** Within the cap, each paired column within a nanoradian of its row. */
    nearby_k,

    /** Within the cap, each paired column on its row. */
    coincident_k,

    /** Within the cap, each paired column opposite its row. */
    antipodal_k,

    /** On the poles, the equator and the antimeridian. */
    landmarks_k,

    /** On the two poles, half a meridian apart, which no kernel may zero. */
    poles_k,
};

inline std::string_view format_as(geodesics_values_t values) noexcept {
    constexpr std::string_view names[] = {"anywhere", "nearby", "coincident", "antipodal", "landmarks", "poles"};
    return names[static_cast<std::size_t>(values)];
}

/** One case: distances shaped @b [rows,columns] between row and column points, the first
 *  min(rows, columns) of each paired. */
struct geodesics_case_t {

    /** Row points. */
    std::size_t rows;

    /** Column points. */
    std::size_t columns;

    /** Where the points lie. */
    geodesics_values_t values;

    /** Radians around a common centre that every point lies within, π for the whole sphere. */
    double cap;

    /** Radians around its row that a paired column lies within, for anywhere and nearby points. */
    double separation = 0;
};

/** The row a failed geodesics case prints, like "17×33, nearby, cap 3.14, separation 1e-09". */
inline std::string format_as(geodesics_case_t const &test_case) {
    return fmt::format("{}×{}, {}, cap {}, separation {}", test_case.rows, test_case.columns, test_case.values,
                       test_case.cap, test_case.separation);
}

/** Every placement over the configured shape, then single cells and odd edges off every vector
 *  width. Vincenty's points stay within a hemisphere, as its iteration need not converge near the
 *  antipode, so it skips opposite points and landmarks and takes the poles as one cell instead. */
template <nk_kernel_kind_t kind_>
std::vector<geodesics_case_t> geodesics_cases() {
    constexpr bool spherical = kind_ == nk_kernel_haversines_packed_k;
    double const pi = 3.14159265358979323846, angle = double(test_run.settings.max_coord_angle_degrees) * pi / 180;
    double const cap = spherical ? pi : nk::min_of(angle, pi / 2) / 2;
    std::size_t const shapes[][2] = {{test_run.settings.matrix_height, test_run.settings.matrix_width},
                                     {1, 1},
                                     {2, 3},
                                     {3, 2},
                                     {17, 33}};
    std::vector<geodesics_case_t> cases;
    for (auto const &[rows, columns] : shapes) {
        cases.push_back({rows, columns, geodesics_values_t::anywhere_k, cap, spherical ? angle : cap});
        cases.push_back({rows, columns, geodesics_values_t::nearby_k, cap, 1e-9});
        cases.push_back({rows, columns, geodesics_values_t::coincident_k, cap});
        if constexpr (spherical) {
            cases.push_back({rows, columns, geodesics_values_t::antipodal_k, cap});
            cases.push_back({rows, columns, geodesics_values_t::landmarks_k, cap});
        }
    }
    if constexpr (!spherical) cases.push_back({1, 1, geodesics_values_t::poles_k, cap});
    return cases;
}

/** One @c test_geodesics_packed case: packs the points it places, measures every row against
 *  every column, and holds each distance to its reference within the family's error bound. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_, typename pack_size_type_,
          typename pack_type_, typename kernel_type_>
void check_geodesics_case(error_stats_t &stats, backend_type_ &backend, pack_size_type_ pack_size, pack_type_ pack,
                          kernel_type_ kernel, split_mix_generator_t &generator, geodesics_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using reference_t = reference_for<scalar_t>;
    constexpr bool spherical = kind_ == nk_kernel_haversines_packed_k;
    double const pi = 3.14159265358979323846;
    std::size_t const rows = test_case.rows, columns = test_case.columns, paired = nk::min_of(rows, columns);
    geodesics_values_t const values = test_case.values;
    auto a_latitudes = make_vector<scalar_t>(backend, rows), a_longitudes = make_vector<scalar_t>(backend, rows);
    auto b_latitudes = make_vector<scalar_t>(backend, columns);
    auto b_longitudes = make_vector<scalar_t>(backend, columns);
    std::span<scalar_t> const a_lat(a_latitudes), a_lon(a_longitudes);
    std::span<scalar_t> const b_lat(b_latitudes), b_lon(b_longitudes);
    if (test_case.cap < pi) {
        scalar_t centre_latitude, centre_longitude;
        if (!stats.expect_status(
                nk::fill_coordinates(generator, std::span(&centre_latitude, 1), std::span(&centre_longitude, 1))))
            return;
        std::vector<scalar_t> centre_latitudes(nk::max_of(rows, columns), centre_latitude),
            centre_longitudes(centre_latitudes.size(), centre_longitude);
        auto const nearby = [&](std::span<scalar_t> latitudes, std::span<scalar_t> longitudes) {
            return stats.expect_status(nk::fill_nearby_coordinates(
                generator, std::span(centre_latitudes).first(latitudes.size()),
                std::span(centre_longitudes).first(longitudes.size()), latitudes, longitudes, test_case.cap));
        };
        if (!nearby(a_lat, a_lon) || !nearby(b_lat, b_lon)) return;
    }
    else if (!stats.expect_status(nk::fill_coordinates(generator, a_lat, a_lon)) ||
             !stats.expect_status(nk::fill_coordinates(generator, b_lat, b_lon)))
        return;
    if ((values == geodesics_values_t::anywhere_k || values == geodesics_values_t::nearby_k) &&
        !stats.expect_status(nk::fill_nearby_coordinates(generator, a_lat.first(paired), a_lon.first(paired),
                                                         b_lat.first(paired), b_lon.first(paired),
                                                         test_case.separation)))
        return;
    for (std::size_t index = 0; index != paired && values == geodesics_values_t::coincident_k; ++index)
        b_lat[index] = a_lat[index], b_lon[index] = a_lon[index];
    for (std::size_t index = 0; index != paired && values == geodesics_values_t::antipodal_k; ++index) {
        double const longitude = double(a_lon[index]) + pi;
        b_lat[index] = -double(a_lat[index]);
        b_lon[index] = longitude > pi ? longitude - 2 * pi : longitude;
    }
    double const latitudes[] = {pi / 2, -pi / 2, 0.0, -0.0, pi / 4, -pi / 3};
    double const longitudes[] = {0.0, pi, -pi, pi / 2, -0.0, 3.0};
    for (std::size_t index = 0; index != rows && values == geodesics_values_t::landmarks_k; ++index)
        a_lat[index] = latitudes[index % 6], a_lon[index] = longitudes[index / 6 % 6];
    for (std::size_t index = 0; index != columns && values == geodesics_values_t::landmarks_k; ++index)
        b_lat[index] = latitudes[index * 5 % 6], b_lon[index] = longitudes[(index + index / 6) % 6];
    if (values == geodesics_values_t::poles_k) a_lat[0] = pi / 2, b_lat[0] = -pi / 2, a_lon[0] = b_lon[0] = 0.0;

    nk_workspace_t a_workspace {};
    nk_workspace_t b_workspace {};
    if (!stats.expect_status(pack_size(rows, &a_workspace)) || !stats.expect_status(pack_size(columns, &b_workspace)))
        return;
    auto a_packed = make_vector<nk::byte_t>(backend, a_workspace.device.fastest_bytes);
    auto b_packed = make_vector<nk::byte_t>(backend, b_workspace.device.fastest_bytes);
    auto results = make_vector<scalar_t>(backend, rows * columns);
    backend.call(pack, a_latitudes.raw_values_data(), a_longitudes.raw_values_data(), rows,
                 static_cast<void *>(a_packed.raw_values_data()));
    backend.call(pack, b_latitudes.raw_values_data(), b_longitudes.raw_values_data(), columns,
                 static_cast<void *>(b_packed.raw_values_data()));
    backend.call(kernel, static_cast<void const *>(a_packed.raw_values_data()), rows,
                 static_cast<void const *>(b_packed.raw_values_data()), columns, results.raw_values_data(),
                 columns * sizeof(raw_t));
    if (!stats.expect_status(backend.synchronize())) return;
    std::vector<reference_t> reference(rows * columns);
    nk::matrix_span<reference_t> const expected {reference.data(), rows, columns};
    if constexpr (spherical)
        haversines_reference(a_latitudes.view(), a_longitudes.view(), b_latitudes.view(), b_longitudes.view(),
                             expected);
    else
        vincentys_reference(a_latitudes.view(), a_longitudes.view(), b_latitudes.view(), b_longitudes.view(), expected);
    double const radius = spherical ? NUMKONG_EARTH_MEAN_RADIUS : NUMKONG_EARTH_ELLIPSOID_EQUATORIAL_RADIUS;
    for (std::size_t cell = 0; cell != reference.size(); ++cell) {
        double const bound = stats.error_bound.relative * to_double(reference[cell]) +
                             stats.error_bound.absolute * radius;
        stats.accumulate_bounded(results[cell], reference[cell], bound);
    }
}

/**
 *  @brief A geodesic family's @p pack and @p kernel against its formula in double-double.
 *
 *  Runs @c geodesics_cases through @c check_geodesics_case until the deadline, after the CPU
 *  contract that a kernel refuses a column count its pack does not hold.
 */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename backend_type_ = host_backend_t,
          typename pack_size_type_, typename pack_type_, typename kernel_type_>
error_stats_t test_geodesics_packed(pack_size_type_ pack_size, pack_type_ pack, kernel_type_ kernel) {
    using raw_t = typename scalar_type_::raw_t;
    error_stats_t stats(kind_ == nk_kernel_haversines_packed_k ? nk_haversines_error_bound(scalar_type_::dtype())
                                                               : nk_vincentys_error_bound(scalar_type_::dtype()));
    auto backend = make_backend<backend_type_>();
    check_host_contract(backend, [&] {
        nk_workspace_t workspace {};
        if (!stats.expect_status(pack_size(2, &workspace))) return;
        auto packed = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
        raw_t const coordinates[2] {};
        raw_t results[4] {};
        backend.call(pack, coordinates, coordinates, nk_size_t(2), static_cast<void *>(packed.raw_values_data()));
        if (!stats.expect_status(backend.synchronize())) return;
        void const *data = packed.raw_values_data();
        backend.call(kernel, data, nk_size_t(2), data, nk_size_t(1), results, 2 * sizeof(raw_t));
        stats.expect_true(backend.synchronize() == nk_unexpected_dimensions_k,
                          "geodesics accepted a different column count");
    });
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<geodesics_case_t> const cases = geodesics_cases<kind_>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        geodesics_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_geodesics_case<scalar_type_, kind_>(stats, backend, pack_size, pack, kernel, generator, test_case);
    }
    return stats;
}

/** The heights of one terrain case's grid. */
enum class terrain_values_t {

    /** A random walk from 100 m, missing one cell as NaN. */
    random_walk_k,

    /** A flat sea of alternating positive and negative zeros. */
    signed_zeros_k,
};

inline std::string_view format_as(terrain_values_t values) noexcept {
    return values == terrain_values_t::random_walk_k ? "random-walk" : "signed-zeros";
}

/** One case: heights, viewpoints and targets over a north-up grid shaped @b [rows,columns]. */
struct terrain_case_t {

    /** Rows of the grid. */
    std::size_t rows;

    /** Columns of the grid. */
    std::size_t columns;

    /** The heights the grid holds. */
    terrain_values_t values = terrain_values_t::random_walk_k;
};

/** The row a failed terrain case prints, like "97×83, random-walk". */
inline std::string format_as(terrain_case_t const &test_case) {
    return fmt::format("{}×{}, {}", test_case.rows, test_case.columns, test_case.values);
}

/** Grids of many pyramid blocks, a wide strip, a single block, single rows, columns and cells, then
 *  a sea of signed zeros one row high. */
inline std::vector<terrain_case_t> terrain_cases() {
    return {{97, 83}, {257, 129}, {5, 300}, {3, 3}, {2, 1}, {1, 2}, {1, 1}, {1, 501, terrain_values_t::signed_zeros_k}};
}

/** One @c test_terrain_packed case: heights within F64 rounding of @c terrain_heights_reference,
 *  and clearances under four refractions, one with views, within F64 rounding of
 *  @c clearances_reference, a view hiding a target only as minus infinity. Points fall off the
 *  grid, onto its edges, onto their viewpoints and into their cells. */
template <typename scalar_type_, typename backend_type_, typename pack_size_type_, typename pack_type_,
          typename heights_type_, typename clearances_type_>
void check_terrain_case(error_stats_t &stats, backend_type_ &backend, pack_size_type_ pack_size, pack_type_ pack_kernel,
                        heights_type_ heights_kernel, clearances_type_ clearances_kernel,
                        split_mix_generator_t &generator, terrain_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    std::normal_distribution<raw_t> step(0.0f, 4.0f);
    std::uniform_real_distribution<raw_t> unit(0.0f, 1.0f);
    raw_t const not_a_number = std::numeric_limits<raw_t>::quiet_NaN();
    raw_t const infinity = std::numeric_limits<raw_t>::infinity();
    // Kernels compute in F64 and round once into F32, so the F64 unit bounds the template's order
    auto const judge = [&](raw_t actual, nk_f64_t expected) {
        stats.accumulate_bounded(scalar_t(actual), expected,
                                 nk_accumulation_error_bound(nk_f64_k) * (1 + std::fabs(expected)));
    };
    std::size_t const viewpoints_count = 13, targets_count = 29, points_count = 257;
    nk_f64_t const refractions[] = {1.0 / 7, 1.0 / 7, 0.0, 1.0};
    std::size_t const passes = sizeof(refractions) / sizeof(refractions[0]), cells = viewpoints_count * targets_count;
    nk_f64_t const row_metres = 30.0, column_metres = 21.0;
    std::size_t const rows = test_case.rows, columns = test_case.columns, padded = columns + 3;
    bool const flat = test_case.values == terrain_values_t::signed_zeros_k;
    auto heights = make_vector<scalar_t>(backend, rows * padded);
    auto terrain = strided_matrix(heights.raw_values_data(), rows, columns, padded);
    for (std::size_t row = 0; row != rows; ++row)
        for (std::size_t column = 0; column != columns; ++column) {
            raw_t const north = row ? terrain.operator[](row - 1, column) : 100.0f;
            raw_t const west = column ? terrain.operator[](row, column - 1) : north;
            terrain.operator[](row, column) = flat ? ((row + column) % 2 ? -0.0f : 0.0f)
                                                   : (north + west) / 2 + step(generator);
        }
    if (!flat) terrain.operator[](rows / 2, columns / 3) = not_a_number;
    auto place = [&](nk::matrix_span<raw_t> points, std::size_t index) {
        // Some points fall off the grid, some onto its edges, the rest 2-60 m above it.
        points.operator[](index, 0) = unit(generator) * raw_t(columns + 1) - 1.0f;
        points.operator[](index, 1) = unit(generator) * raw_t(rows + 1) - 1.0f;
        if (index % 5 == 1) points.operator[](index, 0) = raw_t(columns - 1);
        if (index % 7 == 2) points.operator[](index, 1) = 0.0f;
        std::size_t const row = nk::min_of<std::size_t>(rows - 1,
                                                        std::size_t(nk::max_of(points.operator[](index, 1), raw_t(0))));
        std::size_t const column = nk::min_of<std::size_t>(
            columns - 1, std::size_t(nk::max_of(points.operator[](index, 0), raw_t(0))));
        raw_t const ground = terrain.operator[](row, column);
        points.operator[](index, 2) = (ground == ground ? ground : 100.0f) + 2.0f + unit(generator) * 58.0f;
    };
    auto points = make_vector<scalar_t>(backend, points_count * 2);
    auto viewpoints = make_vector<scalar_t>(backend, viewpoints_count * 3);
    auto views = make_vector<scalar_t>(backend, viewpoints_count * 4);
    auto targets = make_vector<scalar_t>(backend, targets_count * 3);
    nk::matrix_span<raw_t> point_values {points.raw_values_data(), points_count, 2};
    nk::matrix_span<raw_t> viewpoint_values {viewpoints.raw_values_data(), viewpoints_count, 3};
    nk::matrix_span<raw_t> view_values {views.raw_values_data(), viewpoints_count, 4};
    nk::matrix_span<raw_t> target_values {targets.raw_values_data(), targets_count, 3};
    for (std::size_t point = 0; point != points_count; ++point) {
        auto coordinates = point_values.row(point);
        coordinates[0] = unit(generator) * raw_t(columns + 1) - 1.0f;
        coordinates[1] = unit(generator) * raw_t(rows + 1) - 1.0f;
        if (point % 5 == 1) coordinates[0] = raw_t(columns - 1);
        if (point % 7 == 2) coordinates[1] = raw_t(rows - 1);
        if (point % 11 == 3) coordinates[0] = std::floor(nk::max_of(coordinates[0], raw_t(0)));
        if (point % 13 == 4) coordinates[1] = not_a_number;
    }
    for (std::size_t viewpoint = 0; viewpoint != viewpoints_count; ++viewpoint) {
        place(viewpoint_values, viewpoint);
        view_values.operator[](viewpoint, 0) = viewpoint % 6 == 5 ? not_a_number : unit(generator) * 6.2831853f;
        view_values.operator[](viewpoint, 1) = viewpoint % 3 ? unit(generator) - 0.5f : not_a_number;
        view_values.operator[](viewpoint, 2) = viewpoint % 5 == 4 ? 7.0f : 0.3f + unit(generator) * 3.0f;
        view_values.operator[](viewpoint, 3) = viewpoint % 4 ? 3000.0f * unit(generator)
                                                             : (viewpoint % 8 ? infinity : not_a_number);
    }
    for (std::size_t target = 0; target != targets_count; ++target) place(target_values, target);
    // Some targets coincide with their viewpoint, and some share its cell.
    for (std::size_t target = 0; target < viewpoints_count; target += 4)
        std::copy_n(viewpoint_values.row(target).data(), 3, target_values.row(target).data());
    for (std::size_t target = 1; target < viewpoints_count; target += 4) {
        target_values.operator[](target, 0) = viewpoint_values.operator[](target, 0) + 0.25f;
        target_values.operator[](target, 1) = viewpoint_values.operator[](target, 1);
    }

    nk_workspace_t workspace {};
    if (!stats.expect_status(pack_size(rows, columns, &workspace))) return;
    auto packed = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    auto point_heights = make_vector<scalar_t>(backend, points_count);
    auto clearances = make_vector<scalar_t>(backend, passes * cells);
    void const *pack = packed.raw_values_data();
    nk::tensor_span<scalar_t, 3> const gaps {clearances.values_data(), {passes, viewpoints_count, targets_count}};
    backend.call(pack_kernel, heights.raw_values_data(), rows, columns, padded * sizeof(raw_t), row_metres,
                 column_metres, static_cast<void *>(packed.raw_values_data()));
    backend.call(heights_kernel, heights.raw_values_data(), pack, points.raw_values_data(), nk_size_t(points_count),
                 point_heights.raw_values_data());
    for (std::size_t pass = 0; pass != passes; ++pass)
        backend.call(clearances_kernel, heights.raw_values_data(), pack, viewpoints.raw_values_data(),
                     pass == 1 ? views.raw_values_data() : nullptr, nk_size_t(viewpoints_count),
                     targets.raw_values_data(), nk_size_t(targets_count), refractions[pass],
                     gaps.row(pass).raw_values_data(), targets_count * sizeof(raw_t));
    if (!stats.expect_status(backend.synchronize())) return;

    // Heights and viewed clearances against their templates in f64, as the kernels compute
    std::vector<f64_t> expected(nk::max_of(points_count, cells));
    nk::matrix_view<scalar_t> const grid_heights = strided_matrix(heights.values_data(), rows, columns, padded);
    terrain_heights_reference(grid_heights, {points.values_data(), points_count, 2}, {expected.data(), points_count});
    for (std::size_t point = 0; point != points_count; ++point) judge(point_heights[point].raw_, expected[point].raw_);
    nk::matrix_view<scalar_t> const fields {views.values_data(), viewpoints_count, 4};
    for (std::size_t pass = 0; pass != passes; ++pass) {
        clearances_reference(grid_heights, row_metres, column_metres, {viewpoints.values_data(), viewpoints_count, 3},
                             pass == 1 ? fields : nk::matrix_view<scalar_t> {},
                             {targets.values_data(), targets_count, 3}, refractions[pass],
                             {expected.data(), viewpoints_count, targets_count});
        auto const pyramided = gaps.row(pass);
        for (std::size_t cell = 0; cell != cells; ++cell) judge(pyramided[cell].raw_, expected[cell].raw_);
    }
    // Passes 0 and 1 share a refraction, so a view may only hide a target as minus infinity
    auto const unviewed = gaps.row(0), viewed = gaps.row(1);
    for (std::size_t cell = 0; cell != cells; ++cell)
        if (viewed[cell].raw_ != -infinity) judge(viewed[cell].raw_, unviewed[cell].raw_);
}

/** The flat sea of @c test_terrain_packed, 50 km wide: two 10 m masts see each other across twice
 *  the distance to the horizon from 10 m, 22.58 km without refraction and 24.38 km with the 1/7 of
 *  light, a view facing east sees east and not west and reaches no farther than its range, and
 *  heights interpolate bilinearly. */
template <typename scalar_type_, typename backend_type_, typename pack_size_type_, typename pack_type_,
          typename heights_type_, typename clearances_type_>
void check_terrain_sea(error_stats_t &stats, backend_type_ &backend, pack_size_type_ pack_size, pack_type_ pack_kernel,
                       heights_type_ heights_kernel, clearances_type_ clearances_kernel) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    // Cells 100 m apart, with a viewpoint, two targets and a view in 13 values
    raw_t const infinity = std::numeric_limits<raw_t>::infinity();
    std::size_t const sea_columns = 501;
    auto sea = make_vector<scalar_t>(backend, sea_columns);
    nk_workspace_t sea_workspace {};
    if (!stats.expect_status(pack_size(1, sea_columns, &sea_workspace))) return;
    auto sea_packed = make_vector<nk::byte_t>(backend, sea_workspace.device.fastest_bytes);
    auto sea_points = make_vector<scalar_t>(backend, 13);
    auto sea_results = make_vector<scalar_t>(backend, 2);
    raw_t *sea_heights = sea.raw_values_data(), *sea_values = sea_points.raw_values_data();
    raw_t *seen = sea_results.raw_values_data();
    std::fill_n(sea_heights, sea_columns, 0.0f);
    auto const clear = [&](nk_size_t targets, raw_t const *view, double refraction) {
        backend.call(clearances_kernel, static_cast<raw_t const *>(sea_heights),
                     static_cast<void const *>(sea_packed.raw_values_data()), static_cast<raw_t const *>(sea_values),
                     view, nk_size_t(1), static_cast<raw_t const *>(sea_values + 3), targets, refraction, seen,
                     targets * sizeof(raw_t));
        return stats.expect_status(backend.synchronize());
    };
    backend.call(pack_kernel, static_cast<raw_t const *>(sea_heights), nk_size_t(1), sea_columns,
                 sea_columns * sizeof(raw_t), 100.0, 100.0, static_cast<void *>(sea_packed.raw_values_data()));
    struct mast_case_t {
        float column;
        double refraction;
        bool visible;
    };
    for (mast_case_t const mast :
         {mast_case_t {224.0f, 0.0, true}, mast_case_t {228.0f, 0.0, false}, mast_case_t {228.0f, 1.0 / 7, true}}) {
        raw_t const masts[6] = {0.0f, 0.0f, 10.0f, mast.column, 0.0f, 10.0f};
        std::memcpy(sea_values, masts, sizeof(masts));
        if (clear(1, nullptr, mast.refraction))
            stats.expect_true((seen[0] > 0) == mast.visible,
                              "masts over a flat sea break the horizon at their distance");
    }
    sea_values[3] = 490.0f;
    if (clear(1, nullptr, 1.0)) stats.accumulate_bounded(scalar_t(seen[0]), 10.0, 0.0);
    raw_t const facing_east[13] = {250.0f, 0.0f,  10.0f,      300.0f, 0.0f, 10.0f,   200.0f,
                                   0.0f,   10.0f, 1.5707964f, 0.0f,   0.5f, infinity};
    std::memcpy(sea_values, facing_east, sizeof(facing_east));
    if (clear(2, sea_values + 9, 1.0)) {
        stats.accumulate_bounded(scalar_t(seen[0]), 10.0, 0.0);
        stats.expect_true(seen[1] == -infinity, "a view facing east sees east and not west");
    }
    sea_values[12] = 1000.0f;
    if (clear(2, sea_values + 9, 1.0))
        stats.expect_true(seen[0] == -infinity, "a view reaches no farther than its range");
    sea_heights[10] = 4.0f, sea_heights[11] = 8.0f;
    backend.call(pack_kernel, static_cast<raw_t const *>(sea_heights), nk_size_t(1), sea_columns,
                 sea_columns * sizeof(raw_t), 100.0, 100.0, static_cast<void *>(sea_packed.raw_values_data()));
    raw_t const probes[4] = {10.25f, 0.0f, 600.0f, 0.0f};
    std::memcpy(sea_values, probes, sizeof(probes));
    backend.call(heights_kernel, static_cast<raw_t const *>(sea_heights),
                 static_cast<void const *>(sea_packed.raw_values_data()), static_cast<raw_t const *>(sea_values),
                 nk_size_t(2), seen);
    if (stats.expect_status(backend.synchronize())) {
        stats.accumulate_bounded(scalar_t(seen[0]), 5.0, 0.0);
        stats.expect_true(seen[1] != seen[1], "heights leave the grid as NaN");
    }
}

/**
 *  @brief A terrain @p pack_kernel, @p heights_kernel and @p clearances_kernel over random walks
 *      with a missing cell, a flat sea of signed zeros, and single cells, rows and columns.
 *
 *  Runs @c terrain_cases through @c check_terrain_case until the deadline, as skipping pyramid
 *  blocks may change nothing, then @c check_terrain_sea once.
 */
template <typename scalar_type_, typename backend_type_ = host_backend_t, typename pack_size_type_, typename pack_type_,
          typename heights_type_, typename clearances_type_>
error_stats_t test_terrain_packed(pack_size_type_ pack_size, pack_type_ pack_kernel, heights_type_ heights_kernel,
                                  clearances_type_ clearances_kernel) {
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<terrain_case_t> const cases = terrain_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        terrain_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_terrain_case<scalar_type_>(stats, backend, pack_size, pack_kernel, heights_kernel, clearances_kernel,
                                         generator, test_case);
    }
    check_terrain_sea<scalar_type_>(stats, backend, pack_size, pack_kernel, heights_kernel, clearances_kernel);
    return stats;
}

} // namespace ashvardanian::numkong::test

#endif // NUMKONG_TEST_GEOSPATIAL_HPP
