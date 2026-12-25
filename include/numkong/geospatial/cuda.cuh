/**
 *  @file include/numkong/geospatial/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief Many-to-many geodesics and terrain clearances on the SIMT cores of every CUDA device, the
 *      @c cuda exports.
 *
 *  @sa c/numkong/geospatial.h
 *  @sa include/numkong/geospatial/simt.cuh
 *
 *  The kernels run the bodies in @c simt.cuh , and this file sets their bounds and launches them.
 */
#ifndef NUMKONG_GEOSPATIAL_CUDA_CUH
#define NUMKONG_GEOSPATIAL_CUDA_CUH

#if NUMKONG_ARCH_CUDA_

#include "numkong/cuda.cuh"            // `nk_launch_resident_cuda_`
#include "numkong/geospatial/simt.cuh" // `nk_geodesics_pack_arguments_simt_t`

#if defined(__cplusplus)
extern "C" {
#endif

/** @c nk_sin_f64_serial_ , rounded one operation at a time. */
NUMKONG_DEVICE nk_f64_t nk_sin_f64_cuda_(nk_f64_t const angle_radians) {
    nk_f64_t const pi_high = 3.141592653589793116, pi_low = 1.2246467991473532072e-16;
    nk_f64_t const pi_reciprocal = 0.318309886183790671537767526745028724;
    nk_f64_t const coeff_0 = +0.00833333333333332974823815, coeff_1 = -0.000198412698412696162806809;
    nk_f64_t const coeff_2 = +2.75573192239198747630416e-06, coeff_3 = -2.50521083763502045810755e-08;
    nk_f64_t const coeff_4 = +1.60590430605664501629054e-10, coeff_5 = -7.64712219118158833288484e-13;
    nk_f64_t const coeff_6 = +2.81009972710863200091251e-15, coeff_7 = -7.97255955009037868891952e-18;
    nk_f64_t const coeff_8 = -0.166666666666666657414808;

    nk_f64_t const quotient = __dmul_rn(angle_radians, pi_reciprocal);
    int const multiple_of_pi = (int)(quotient < 0 ? quotient - 0.5 : quotient + 0.5);
    nk_f64_t angle = __dsub_rn(angle_radians, __dmul_rn((nk_f64_t)multiple_of_pi, pi_high));
    angle = __dsub_rn(angle, __dmul_rn((nk_f64_t)multiple_of_pi, pi_low));
    if ((multiple_of_pi & 1) != 0) angle = -angle;
    nk_f64_t const angle_squared = __dmul_rn(angle, angle);
    nk_f64_t const angle_cubed = __dmul_rn(angle, angle_squared);
    nk_f64_t const angle_quartic = __dmul_rn(angle_squared, angle_squared);
    nk_f64_t const angle_octic = __dmul_rn(angle_quartic, angle_quartic);

    nk_f64_t const poly_67 = __fma_rn(angle_squared, coeff_7, coeff_6);
    nk_f64_t const poly_45 = __fma_rn(angle_squared, coeff_5, coeff_4);
    nk_f64_t const poly_4567 = __fma_rn(angle_quartic, poly_67, poly_45);
    nk_f64_t const poly_23 = __fma_rn(angle_squared, coeff_3, coeff_2);
    nk_f64_t const poly_01 = __fma_rn(angle_squared, coeff_1, coeff_0);
    nk_f64_t const poly_0123 = __fma_rn(angle_quartic, poly_23, poly_01);
    nk_f64_t result = __fma_rn(angle_octic, poly_4567, poly_0123);
    result = __fma_rn(result, angle_squared, coeff_8);
    result = __fma_rn(result, angle_cubed, angle);

    nk_fui64_t converter;
    converter.f = angle_radians;
    return converter.u == 0x8000000000000000ull ? angle : result;
}

/** @c nk_cos_f64_serial_ , rounded one operation at a time. */
NUMKONG_DEVICE nk_f64_t nk_cos_f64_cuda_(nk_f64_t const angle_radians) {
    nk_f64_t const pi_high_half = 3.141592653589793116 * 0.5, pi_low_half = 1.2246467991473532072e-16 * 0.5;
    nk_f64_t const pi_reciprocal = 0.318309886183790671537767526745028724;
    nk_f64_t const coeff_0 = +0.00833333333333332974823815, coeff_1 = -0.000198412698412696162806809;
    nk_f64_t const coeff_2 = +2.75573192239198747630416e-06, coeff_3 = -2.50521083763502045810755e-08;
    nk_f64_t const coeff_4 = +1.60590430605664501629054e-10, coeff_5 = -7.64712219118158833288484e-13;
    nk_f64_t const coeff_6 = +2.81009972710863200091251e-15, coeff_7 = -7.97255955009037868891952e-18;
    nk_f64_t const coeff_8 = -0.166666666666666657414808;

    nk_f64_t const quotient = __dsub_rn(__dmul_rn(angle_radians, pi_reciprocal), 0.5);
    int const multiple_of_pi = 2 * (int)(quotient < 0 ? quotient - 0.5 : quotient + 0.5) + 1;
    nk_f64_t angle = __dsub_rn(angle_radians, __dmul_rn((nk_f64_t)multiple_of_pi, pi_high_half));
    angle = __dsub_rn(angle, __dmul_rn((nk_f64_t)multiple_of_pi, pi_low_half));
    if ((multiple_of_pi & 2) == 0) angle = -angle;
    nk_f64_t const angle_squared = __dmul_rn(angle, angle);
    nk_f64_t const angle_cubed = __dmul_rn(angle, angle_squared);
    nk_f64_t const angle_quartic = __dmul_rn(angle_squared, angle_squared);
    nk_f64_t const angle_octic = __dmul_rn(angle_quartic, angle_quartic);

    nk_f64_t const poly_67 = __fma_rn(angle_squared, coeff_7, coeff_6);
    nk_f64_t const poly_45 = __fma_rn(angle_squared, coeff_5, coeff_4);
    nk_f64_t const poly_4567 = __fma_rn(angle_quartic, poly_67, poly_45);
    nk_f64_t const poly_23 = __fma_rn(angle_squared, coeff_3, coeff_2);
    nk_f64_t const poly_01 = __fma_rn(angle_squared, coeff_1, coeff_0);
    nk_f64_t const poly_0123 = __fma_rn(angle_quartic, poly_23, poly_01);
    nk_f64_t result = __fma_rn(angle_octic, poly_4567, poly_0123);
    result = __fma_rn(result, angle_squared, coeff_8);
    return __fma_rn(result, angle_cubed, angle);
}

/** @c nk_atan2_f64_serial_ , rounded one operation at a time. */
NUMKONG_DEVICE nk_f64_t nk_atan2_f64_cuda_(nk_f64_t const y_input, nk_f64_t const x_input) {
    nk_f64_t const coeff_19 = -1.88796008463073496563746e-05, coeff_18 = +0.000209850076645816976906797;
    nk_f64_t const coeff_17 = -0.00110611831486672482563471, coeff_16 = +0.00370026744188713119232403;
    nk_f64_t const coeff_15 = -0.00889896195887655491740809, coeff_14 = +0.016599329773529201970117;
    nk_f64_t const coeff_13 = -0.0254517624932312641616861, coeff_12 = +0.0337852580001353069993897;
    nk_f64_t const coeff_11 = -0.0407629191276836500001934, coeff_10 = +0.0466667150077840625632675;
    nk_f64_t const coeff_9 = -0.0523674852303482457616113, coeff_8 = +0.0587666392926673580854313;
    nk_f64_t const coeff_7 = -0.0666573579361080525984562, coeff_6 = +0.0769219538311769618355029;
    nk_f64_t const coeff_5 = -0.090908995008245008229153, coeff_4 = +0.111111105648261418443745;
    nk_f64_t const coeff_3 = -0.14285714266771329383765, coeff_2 = +0.199999999996591265594148;
    nk_f64_t const coeff_1 = -0.333333333333311110369124;

    nk_fui64_t x_bits, y_bits, x_abs, y_abs;
    x_bits.f = x_input, y_bits.f = y_input;
    y_abs.u = y_bits.u & 0x7FFFFFFFFFFFFFFFull;
    int quadrant = 0;
    if (x_input < 0) x_abs.f = -x_input, quadrant = -2;
    else x_abs.f = x_input;
    if (y_abs.f > x_abs.f) {
        nk_f64_t const previous_x_abs = x_abs.f;
        x_abs.f = y_abs.f;
        y_abs.f = -previous_x_abs;
        quadrant += 1;
    }

    nk_f64_t const ratio = y_abs.f / x_abs.f;
    nk_f64_t const ratio_squared = __dmul_rn(ratio, ratio);
    nk_f64_t const ratio_cubed = __dmul_rn(ratio, ratio_squared);
    nk_f64_t polynomial = __fma_rn(coeff_19, ratio_squared, coeff_18);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_17);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_16);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_15);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_14);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_13);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_12);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_11);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_10);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_9);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_8);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_7);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_6);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_5);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_4);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_3);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_2);
    polynomial = __fma_rn(polynomial, ratio_squared, coeff_1);

    nk_f64_t const pi = 3.14159265358979323846, pi_half = 1.5707963267948966, pi_quarter = 0.7853981633974483;
    nk_f64_t result = __fma_rn(polynomial, ratio_cubed, ratio);
    result = __fma_rn((nk_f64_t)quadrant, pi_half, result);

    int const x_is_inf = (x_bits.u == 0x7FF0000000000000ull) | (x_bits.u == 0xFFF0000000000000ull);
    int const y_is_inf = (y_bits.u == 0x7FF0000000000000ull) | (y_bits.u == 0xFFF0000000000000ull);
    nk_fui64_t result_bits;
    result_bits.f = result;
    result_bits.u ^= x_bits.u & 0x8000000000000000ull;
    if (x_is_inf | (x_bits.f == 0)) result_bits.f = pi_half - (x_is_inf ? (x_bits.f < 0 ? pi_half : 0) : 0);
    if (y_is_inf) result_bits.f = pi_half - (x_is_inf ? (x_bits.f < 0 ? pi_half : pi_quarter) : 0);
    if (y_bits.f == 0) result_bits.f = (x_bits.f < 0 ? pi : 0);
    if (x_is_inf | y_is_inf) result_bits.u = 0x7FF8000000000000ull;
    else result_bits.u ^= y_bits.u & 0x8000000000000000ull;
    return result_bits.f;
}

/** Great-circle metres between unit vectors @p a and @p b, both norms summed in Dot2. */
NUMKONG_DEVICE nk_f64_t nk_haversine_f64_cuda_(nk_f64_t a_x, nk_f64_t a_y, nk_f64_t a_z, nk_f64_t b_x, nk_f64_t b_y,
                                               nk_f64_t b_z) {
    nk_f64_t const difference_x = a_x - b_x, difference_y = a_y - b_y, difference_z = a_z - b_z;
    nk_f64_t const sum_x = a_x + b_x, sum_y = a_y + b_y, sum_z = a_z + b_z;
    /* From zero, the first Dot2 step leaves the product and its TwoProd error */
    nk_f64_t chord = __dmul_rn(difference_x, difference_x);
    nk_f64_t chord_compensation = __fma_rn(difference_x, difference_x, -chord);
    nk_f64_t span = __dmul_rn(sum_x, sum_x), span_compensation = __fma_rn(sum_x, sum_x, -span);
    nk_dot2_f64_cuda_(&chord, &chord_compensation, difference_y, difference_y);
    nk_dot2_f64_cuda_(&chord, &chord_compensation, difference_z, difference_z);
    nk_dot2_f64_cuda_(&span, &span_compensation, sum_y, sum_y);
    nk_dot2_f64_cuda_(&span, &span_compensation, sum_z, sum_z);
    nk_f64_t const angle = 2.0 * nk_atan2_f64_cuda_(__dsqrt_rn(chord + chord_compensation),
                                                    __dsqrt_rn(span + span_compensation));
    return NUMKONG_EARTH_MEAN_RADIUS * angle;
}

/** Geodesic metres on the WGS-84 ellipsoid between two points, @p longitude_difference apart, of
 *  the given sines and cosines of reduced latitude, iterated as the serial kernel iterates. */
NUMKONG_DEVICE nk_f64_t nk_vincenty_f64_cuda_(nk_f64_t longitude_difference, nk_f64_t sin_reduced_first,
                                              nk_f64_t cos_reduced_first, nk_f64_t sin_reduced_second,
                                              nk_f64_t cos_reduced_second) {
    nk_f64_t const equatorial_radius = NUMKONG_EARTH_ELLIPSOID_EQUATORIAL_RADIUS;
    nk_f64_t const flattening = 1.0 / NUMKONG_EARTH_ELLIPSOID_INVERSE_FLATTENING;
    nk_f64_t const polar_radius = equatorial_radius * (1.0 - flattening);
    nk_f64_t lambda = longitude_difference, lambda_previous;
    nk_f64_t sin_angular_distance = 0, cos_angular_distance = 1, angular_distance = 0;
    nk_f64_t cos_squared_azimuth = 1, cos_double_angular_midpoint = 0;
    nk_u32_t iteration = 0;
    do {
        nk_f64_t const sin_lambda = nk_sin_f64_cuda_(lambda), cos_lambda = nk_cos_f64_cuda_(lambda);
        nk_f64_t const cross_term = cos_reduced_second * sin_lambda;
        nk_f64_t const mixed_term = cos_reduced_first * sin_reduced_second -
                                    sin_reduced_first * cos_reduced_second * cos_lambda;
        sin_angular_distance = __dsqrt_rn(cross_term * cross_term + mixed_term * mixed_term);
        if (sin_angular_distance == 0.0) return 0.0;
        cos_angular_distance = sin_reduced_first * sin_reduced_second +
                               cos_reduced_first * cos_reduced_second * cos_lambda;
        angular_distance = nk_atan2_f64_cuda_(sin_angular_distance, cos_angular_distance);
        nk_f64_t const sin_azimuth = cos_reduced_first * cos_reduced_second * sin_lambda / sin_angular_distance;
        cos_squared_azimuth = 1.0 - sin_azimuth * sin_azimuth;
        /* An equatorial geodesic has no midpoint term */
        cos_double_angular_midpoint = cos_squared_azimuth != 0.0
                                          ? cos_angular_distance -
                                                2.0 * sin_reduced_first * sin_reduced_second / cos_squared_azimuth
                                          : 0.0;
        nk_f64_t const correction_factor = flattening / 16.0 * cos_squared_azimuth *
                                           (4.0 + flattening * (4.0 - 3.0 * cos_squared_azimuth));
        lambda_previous = lambda;
        lambda = longitude_difference + (1.0 - correction_factor) * flattening * sin_azimuth *
                                            (angular_distance + correction_factor * sin_angular_distance *
                                                                    (cos_double_angular_midpoint +
                                                                     correction_factor * cos_angular_distance *
                                                                         (-1.0 + 2.0 * cos_double_angular_midpoint *
                                                                                     cos_double_angular_midpoint)));
        iteration++;
    } while (nk_f64_abs_(lambda - lambda_previous) > NUMKONG_VINCENTY_CONVERGENCE_THRESHOLD_F64 &&
             iteration < NUMKONG_VINCENTY_MAX_ITERATIONS);

    nk_f64_t const u_squared = cos_squared_azimuth *
                               (equatorial_radius * equatorial_radius - polar_radius * polar_radius) /
                               (polar_radius * polar_radius);
    nk_f64_t const series_a = 1.0 + u_squared / 16384.0 *
                                        (4096.0 + u_squared * (-768.0 + u_squared * (320.0 - 175.0 * u_squared)));
    nk_f64_t const series_b = u_squared / 1024.0 *
                              (256.0 + u_squared * (-128.0 + u_squared * (74.0 - 47.0 * u_squared)));
    nk_f64_t const angular_correction =
        series_b * sin_angular_distance *
        (cos_double_angular_midpoint +
         series_b / 4.0 *
             (cos_angular_distance * (-1.0 + 2.0 * cos_double_angular_midpoint * cos_double_angular_midpoint) -
              series_b / 6.0 * cos_double_angular_midpoint *
                  (-3.0 + 4.0 * sin_angular_distance * sin_angular_distance) *
                  (-3.0 + 4.0 * cos_double_angular_midpoint * cos_double_angular_midpoint)));
    return polar_radius * series_a * (angular_distance - angular_correction);
}

/** Fills a haversine pack with unit vectors, a thread per point, and its header on the first. */
NUMKONG_DEVICE void nk_haversines_pack_f64_cuda_(nk_geodesics_pack_arguments_simt_t arguments) {
    nk_size_t const count = arguments.count;
    nk_size_t const axis_stride = nk_size_round_up_to_multiple_(count, nk_default_alignment_k / sizeof(nk_f64_t));
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        nk_geospatial_packed_header_t *header = (nk_geospatial_packed_header_t *)arguments.packed;
        header->points = count, header->axis_stride = axis_stride;
    }
    nk_f64_t *packed_x = (nk_f64_t *)nk_advance_bytes_(arguments.packed, nk_default_alignment_k);
    nk_f64_t *packed_y = packed_x + axis_stride, *packed_z = packed_y + axis_stride;
    nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;
    for (nk_size_t point = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; point < count; point += stride) {
        nk_f64_t const latitude = arguments.latitudes[point], longitude = arguments.longitudes[point];
        nk_f64_t const cos_latitude = nk_cos_f64_cuda_(latitude);
        packed_x[point] = cos_latitude * nk_cos_f64_cuda_(longitude);
        packed_y[point] = cos_latitude * nk_sin_f64_cuda_(longitude);
        packed_z[point] = nk_sin_f64_cuda_(latitude);
    }
}

/** Fills a Vincenty pack with longitudes and reduced latitudes' sines and cosines, a thread per
 *  point. */
NUMKONG_DEVICE void nk_vincentys_pack_f64_cuda_(nk_geodesics_pack_arguments_simt_t arguments) {
    nk_f64_t const flattening = 1.0 / NUMKONG_EARTH_ELLIPSOID_INVERSE_FLATTENING;
    nk_size_t const count = arguments.count;
    nk_size_t const axis_stride = nk_size_round_up_to_multiple_(count, nk_default_alignment_k / sizeof(nk_f64_t));
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        nk_geospatial_packed_header_t *header = (nk_geospatial_packed_header_t *)arguments.packed;
        header->points = count, header->axis_stride = axis_stride;
    }
    nk_f64_t *packed_longitudes = (nk_f64_t *)nk_advance_bytes_(arguments.packed, nk_default_alignment_k);
    nk_f64_t *packed_sines = packed_longitudes + axis_stride, *packed_cosines = packed_sines + axis_stride;
    nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;
    for (nk_size_t point = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; point < count; point += stride) {
        nk_f64_t const latitude = arguments.latitudes[point];
        /* atan2 keeps the reduced latitude finite at the poles, where tan(φ) does not. */
        nk_f64_t const reduced = nk_atan2_f64_cuda_((1.0 - flattening) * nk_sin_f64_cuda_(latitude),
                                                    nk_cos_f64_cuda_(latitude));
        packed_longitudes[point] = arguments.longitudes[point];
        packed_sines[point] = nk_sin_f64_cuda_(reduced);
        packed_cosines[point] = nk_cos_f64_cuda_(reduced);
    }
}

/** Haversine metres between packs, each team of lanes taking adjacent columns of a few rows. */
NUMKONG_DEVICE void nk_haversines_packed_f64_cuda_(nk_geodesics_arguments_simt_t arguments) {
    nk_geospatial_packed_header_t const *a_header = (nk_geospatial_packed_header_t const *)arguments.a_packed;
    nk_geospatial_packed_header_t const *b_header = (nk_geospatial_packed_header_t const *)arguments.b_packed;
    nk_size_t const rows = arguments.rows, a_stride = (nk_size_t)a_header->axis_stride;
    nk_size_t const columns = arguments.columns, b_stride = (nk_size_t)b_header->axis_stride;
    nk_f64_t const *a_x = (nk_f64_t const *)nk_advance_bytes_const_(arguments.a_packed, nk_default_alignment_k);
    nk_f64_t const *b_x = (nk_f64_t const *)nk_advance_bytes_const_(arguments.b_packed, nk_default_alignment_k);
    nk_f64_t const *a_y = a_x + a_stride, *a_z = a_y + a_stride;
    nk_f64_t const *b_y = b_x + b_stride, *b_z = b_y + b_stride;
    nk_size_t const team_lanes = nk_geospatial_team_lanes_simt_k, block_teams = blockDim.x / team_lanes;
    nk_size_t const column_tiles = nk_size_divide_round_up_(columns, team_lanes);
    nk_size_t const tiles = nk_size_divide_round_up_(rows, nk_geodesics_rows_simt_k) * column_tiles;
    nk_size_t const teams = (nk_size_t)gridDim.x * block_teams;
    for (nk_size_t tile = (nk_size_t)blockIdx.x * block_teams + threadIdx.x / team_lanes; tile < tiles; tile += teams) {
        nk_size_t const column = tile % column_tiles * team_lanes + threadIdx.x % team_lanes;
        nk_size_t const row_begin = tile / column_tiles * nk_geodesics_rows_simt_k;
        if (column >= columns) continue;
        nk_f64_t const column_x = b_x[column], column_y = b_y[column], column_z = b_z[column];
        for (nk_size_t row = row_begin; row < row_begin + nk_geodesics_rows_simt_k && row < rows; ++row) {
            nk_f64_t *output = (nk_f64_t *)nk_advance_bytes_(arguments.results, row * arguments.results_stride);
            output[column] = nk_haversine_f64_cuda_(a_x[row], a_y[row], a_z[row], column_x, column_y, column_z);
        }
    }
}

/** Vincenty metres between packs, each team of lanes taking adjacent columns of a few rows. */
NUMKONG_DEVICE void nk_vincentys_packed_f64_cuda_(nk_geodesics_arguments_simt_t arguments) {
    nk_geospatial_packed_header_t const *a_header = (nk_geospatial_packed_header_t const *)arguments.a_packed;
    nk_geospatial_packed_header_t const *b_header = (nk_geospatial_packed_header_t const *)arguments.b_packed;
    nk_size_t const rows = arguments.rows, a_stride = (nk_size_t)a_header->axis_stride;
    nk_size_t const columns = arguments.columns, b_stride = (nk_size_t)b_header->axis_stride;
    nk_f64_t const *a_longitudes = (nk_f64_t const *)nk_advance_bytes_const_(arguments.a_packed,
                                                                             nk_default_alignment_k);
    nk_f64_t const *b_longitudes = (nk_f64_t const *)nk_advance_bytes_const_(arguments.b_packed,
                                                                             nk_default_alignment_k);
    nk_f64_t const *a_sines = a_longitudes + a_stride, *a_cosines = a_sines + a_stride;
    nk_f64_t const *b_sines = b_longitudes + b_stride, *b_cosines = b_sines + b_stride;
    nk_size_t const team_lanes = nk_geospatial_team_lanes_simt_k, block_teams = blockDim.x / team_lanes;
    nk_size_t const column_tiles = nk_size_divide_round_up_(columns, team_lanes);
    nk_size_t const tiles = nk_size_divide_round_up_(rows, nk_geodesics_rows_simt_k) * column_tiles;
    nk_size_t const teams = (nk_size_t)gridDim.x * block_teams;
    for (nk_size_t tile = (nk_size_t)blockIdx.x * block_teams + threadIdx.x / team_lanes; tile < tiles; tile += teams) {
        nk_size_t const column = tile % column_tiles * team_lanes + threadIdx.x % team_lanes;
        nk_size_t const row_begin = tile / column_tiles * nk_geodesics_rows_simt_k;
        if (column >= columns) continue;
        nk_f64_t const column_longitude = b_longitudes[column];
        nk_f64_t const column_sine = b_sines[column], column_cosine = b_cosines[column];
        for (nk_size_t row = row_begin; row < row_begin + nk_geodesics_rows_simt_k && row < rows; ++row) {
            nk_f64_t *output = (nk_f64_t *)nk_advance_bytes_(arguments.results, row * arguments.results_stride);
            output[column] = nk_vincenty_f64_cuda_(column_longitude - a_longitudes[row], a_sines[row], a_cosines[row],
                                                   column_sine, column_cosine);
        }
    }
}
nk_define_geospatial_terrain_simt_(cuda)

enum {

    /** Clearance blocks each multiprocessor keeps resident: the walk waits on memory, so it trades
     *  registers for occupancy. */
    nk_clearances_blocks_cuda_k = 3,
};

#pragma region Geodesics

/** Copies the point count of a device-resident geodesic pack back. */
NUMKONG_INLINE nk_status_t nk_geodesics_packed_shape_cuda_(void const *packed, nk_size_t *points, nk_stream_t stream) {
    if ((nk_size_t)packed & 7) return nk_misaligned_k;
    return nk_read_cuda_(points, &((nk_geospatial_packed_header_t const *)packed)->points, sizeof(*points), stream);
}

/** Validates a geodesic pack and launches @p kernel with a thread per point, at least one block
 *  wide, so the header lands even for no points. */
NUMKONG_INLINE nk_status_t nk_geodesics_pack_launch_cuda_(void const *kernel, nk_f64_t const *latitudes,
                                                          nk_f64_t const *longitudes, nk_size_t count, void *packed,
                                                          nk_stream_t stream) {
    if ((((nk_size_t)latitudes) | ((nk_size_t)longitudes) | ((nk_size_t)packed)) & 7) return nk_misaligned_k;
    nk_geodesics_pack_arguments_simt_t arguments;
    arguments.latitudes = latitudes, arguments.longitudes = longitudes;
    arguments.count = count, arguments.packed = packed;
    nk_size_t const blocks = nk_size_divide_round_up_(count, nk_geospatial_threads_simt_k);
    return nk_launch_resident_cuda_(kernel, nk_geospatial_threads_simt_k, 0, blocks ? blocks : 1, &arguments, stream);
}

/** Launches the resident grid over the requested rectangle. */
NUMKONG_INLINE nk_status_t nk_geodesics_launch_cuda_(void const *kernel, void const *a_packed, nk_size_t rows,
                                                     void const *b_packed, nk_size_t columns, nk_f64_t *results,
                                                     nk_size_t results_stride, nk_stream_t stream) {
    if ((((nk_size_t)a_packed) | ((nk_size_t)b_packed) | ((nk_size_t)results) | results_stride) & 7)
        return nk_misaligned_k;
    nk_geodesics_arguments_simt_t arguments;
    arguments.a_packed = a_packed, arguments.b_packed = b_packed;
    arguments.rows = rows, arguments.columns = columns;
    arguments.results = results, arguments.results_stride = results_stride;
    return nk_launch_resident_cuda_(kernel, nk_geospatial_threads_simt_k, 0, NUMKONG_SIZE_MAX, &arguments, stream);
}

#pragma endregion Geodesics

#if NUMKONG_TARGET_CUDA
#if NUMKONG_FAMILY_GEOSPATIAL

#if NUMKONG_DTYPE_F64
static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_haversines_pack_f64_cuda_kernel_(nk_geodesics_pack_arguments_simt_t arguments) {
    nk_haversines_pack_f64_cuda_(arguments);
}

static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_vincentys_pack_f64_cuda_kernel_(nk_geodesics_pack_arguments_simt_t arguments) {
    nk_vincentys_pack_f64_cuda_(arguments);
}

static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_haversines_packed_f64_cuda_kernel_(nk_geodesics_arguments_simt_t arguments) {
    nk_haversines_packed_f64_cuda_(arguments);
}

static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_vincentys_packed_f64_cuda_kernel_(nk_geodesics_arguments_simt_t arguments) {
    nk_vincentys_packed_f64_cuda_(arguments);
}
#endif

#if NUMKONG_DTYPE_F32
static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_terrain_pack_heights_f32_cuda_kernel_(nk_terrain_pack_arguments_simt_t arguments) {
    nk_terrain_pack_heights_f32_simt_(arguments);
}

static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_terrain_pack_maxima_f32_cuda_kernel_(nk_terrain_pack_arguments_simt_t arguments) {
    nk_terrain_pack_maxima_f32_simt_(arguments);
}

static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, 1)
    nk_terrain_heights_packed_f32_cuda_kernel_(nk_terrain_heights_arguments_simt_t arguments) {
    nk_terrain_heights_packed_f32_cuda_(arguments);
}

static __global__ void __launch_bounds__(nk_geospatial_threads_simt_k, nk_clearances_blocks_cuda_k)
    nk_clearances_packed_f32_cuda_kernel_(nk_clearances_arguments_simt_t arguments) {
    nk_clearances_packed_f32_cuda_(arguments);
}
#endif

#if NUMKONG_DTYPE_F64
NUMKONG_API nk_status_t nk_haversines_pack_size_f64_cuda(nk_size_t points, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    bytes = nk_default_alignment_k +
            3 * nk_size_round_up_to_multiple_(points, nk_default_alignment_k / sizeof(nk_f64_t)) * sizeof(nk_f64_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_vincentys_pack_size_f64_cuda(nk_size_t points, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    bytes = nk_default_alignment_k +
            3 * nk_size_round_up_to_multiple_(points, nk_default_alignment_k / sizeof(nk_f64_t)) * sizeof(nk_f64_t);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_haversines_pack_f64_cuda(nk_f64_t const *latitudes, nk_f64_t const *longitudes,
                                                    nk_size_t count, void *packed, nk_stream_t stream) {
    return nk_geodesics_pack_launch_cuda_((void const *)&nk_haversines_pack_f64_cuda_kernel_, latitudes, longitudes,
                                          count, packed, stream);
}

NUMKONG_API nk_status_t nk_vincentys_pack_f64_cuda(nk_f64_t const *latitudes, nk_f64_t const *longitudes,
                                                   nk_size_t count, void *packed, nk_stream_t stream) {
    return nk_geodesics_pack_launch_cuda_((void const *)&nk_vincentys_pack_f64_cuda_kernel_, latitudes, longitudes,
                                          count, packed, stream);
}

NUMKONG_API nk_status_t nk_haversines_packed_shape_f64_cuda(void const *packed, nk_size_t *points, nk_stream_t stream) {
    return nk_geodesics_packed_shape_cuda_(packed, points, stream);
}

NUMKONG_API nk_status_t nk_vincentys_packed_shape_f64_cuda(void const *packed, nk_size_t *points, nk_stream_t stream) {
    return nk_geodesics_packed_shape_cuda_(packed, points, stream);
}

NUMKONG_API nk_status_t nk_haversines_packed_f64_cuda(void const *a_packed, nk_size_t rows, void const *b_packed,
                                                      nk_size_t columns, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_stream_t stream) {
    return nk_geodesics_launch_cuda_((void const *)&nk_haversines_packed_f64_cuda_kernel_, a_packed, rows, b_packed,
                                     columns, results, results_stride, stream);
}

NUMKONG_API nk_status_t nk_vincentys_packed_f64_cuda(void const *a_packed, nk_size_t rows, void const *b_packed,
                                                     nk_size_t columns, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_stream_t stream) {
    return nk_geodesics_launch_cuda_((void const *)&nk_vincentys_packed_f64_cuda_kernel_, a_packed, rows, b_packed,
                                     columns, results, results_stride, stream);
}
#endif

#if NUMKONG_DTYPE_F32
NUMKONG_API nk_status_t nk_terrain_pack_size_f32_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    nk_size_t const levels = nk_terrain_levels_f32_serial_(rows, columns);
    if (levels > nk_terrain_levels_simt_k)
        return nk_workspace_fill_pack_(workspace, &bytes, nk_unexpected_dimensions_k);
    nk_size_t total = nk_default_alignment_k;
    for (nk_size_t level = 1; level <= levels; ++level)
        total += nk_terrain_level_blocks_f32_serial_(rows, level) *
                 nk_terrain_level_blocks_f32_serial_(columns, level) * sizeof(nk_f32_t);
    bytes = total;
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_terrain_pack_f32_cuda(nk_f32_t const *heights, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t heights_stride, nk_f64_t row_metres, nk_f64_t column_metres,
                                                 void *packed, nk_stream_t stream) {
    if (!rows || !columns) return nk_unexpected_dimensions_k;
    nk_size_t const levels = nk_terrain_levels_f32_serial_(rows, columns);
    if (levels > nk_terrain_levels_simt_k) return nk_unexpected_dimensions_k;
    if ((((nk_size_t)heights) | heights_stride) & 3 || (nk_size_t)packed & 7) return nk_misaligned_k;
    nk_terrain_pack_arguments_simt_t arguments;
    arguments.heights = heights, arguments.heights_stride = heights_stride;
    arguments.rows = rows, arguments.columns = columns, arguments.packed = packed;
    arguments.header.rows = rows, arguments.header.columns = columns, arguments.header.heights_stride = heights_stride;
    arguments.header.levels = levels, arguments.header.row_metres = row_metres;
    arguments.header.column_metres = column_metres;
    arguments.finer = NUMKONG_NULL, arguments.finer_rows = 0, arguments.finer_columns = 0;
    arguments.maxima = (nk_f32_t *)nk_advance_bytes_(packed, nk_default_alignment_k);
    // The first launch writes the header, so it runs even for a grid with no levels.
    arguments.block_rows = levels ? nk_terrain_level_blocks_f32_serial_(rows, 1) : 0;
    arguments.block_columns = levels ? nk_terrain_level_blocks_f32_serial_(columns, 1) : 0;
    nk_size_t blocks = nk_size_divide_round_up_(arguments.block_rows * arguments.block_columns,
                                                nk_geospatial_threads_simt_k);
    nk_status_t status = nk_launch_resident_cuda_((void const *)&nk_terrain_pack_heights_f32_cuda_kernel_,
                                                  nk_geospatial_threads_simt_k, 0, blocks ? blocks : 1, &arguments,
                                                  stream);
    for (nk_size_t level = 2; level <= levels && status == nk_success_k; ++level) {
        arguments.finer = arguments.maxima;
        arguments.finer_rows = arguments.block_rows, arguments.finer_columns = arguments.block_columns;
        arguments.maxima += arguments.block_rows * arguments.block_columns;
        arguments.block_rows = nk_terrain_level_blocks_f32_serial_(rows, level);
        arguments.block_columns = nk_terrain_level_blocks_f32_serial_(columns, level);
        blocks = nk_size_divide_round_up_(arguments.block_rows * arguments.block_columns, nk_geospatial_threads_simt_k);
        status = nk_launch_resident_cuda_((void const *)&nk_terrain_pack_maxima_f32_cuda_kernel_,
                                          nk_geospatial_threads_simt_k, 0, blocks, &arguments, stream);
    }
    return status;
}

NUMKONG_API nk_status_t nk_terrain_packed_shape_f32_cuda(void const *packed, nk_size_t *rows, nk_size_t *columns,
                                                         nk_stream_t stream) {
    if ((nk_size_t)packed & 7) return nk_misaligned_k;
    nk_u64_t shape[2];
    nk_status_t const read = nk_read_cuda_(shape, packed, sizeof(shape), stream);
    if (read != nk_success_k) return read;
    *rows = shape[0];
    *columns = shape[1];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_terrain_heights_packed_f32_cuda(nk_f32_t const *heights, void const *packed,
                                                           nk_f32_t const *points, nk_size_t count, nk_f32_t *results,
                                                           nk_stream_t stream) {
    if ((((nk_size_t)heights) | ((nk_size_t)points) | ((nk_size_t)results)) & 3 || (nk_size_t)packed & 7)
        return nk_misaligned_k;
    if (!count) return nk_success_k;
    nk_terrain_heights_arguments_simt_t arguments;
    arguments.heights = heights, arguments.packed = packed, arguments.points = points;
    arguments.count = count, arguments.results = results;
    return nk_launch_resident_cuda_((void const *)&nk_terrain_heights_packed_f32_cuda_kernel_,
                                    nk_geospatial_threads_simt_k, 0,
                                    nk_size_divide_round_up_(count, nk_geospatial_threads_simt_k), &arguments, stream);
}

NUMKONG_API nk_status_t nk_clearances_packed_f32_cuda(nk_f32_t const *heights, void const *packed,
                                                      nk_f32_t const *viewpoints, nk_f32_t const *views, nk_size_t rows,
                                                      nk_f32_t const *targets, nk_size_t columns, nk_f64_t refraction,
                                                      nk_f32_t *results, nk_size_t results_stride, nk_stream_t stream) {
    if ((((nk_size_t)heights) | ((nk_size_t)viewpoints) | ((nk_size_t)views) | ((nk_size_t)targets) |
         ((nk_size_t)results) | results_stride) &
            3 ||
        (nk_size_t)packed & 7)
        return nk_misaligned_k;
    if (!rows || !columns) return nk_success_k;
    nk_clearances_arguments_simt_t arguments;
    arguments.heights = heights, arguments.packed = packed;
    arguments.viewpoints = viewpoints, arguments.views = views, arguments.rows = rows;
    arguments.targets = targets, arguments.columns = columns;
    arguments.drop_scale = (1.0 - refraction) / (2.0 * NUMKONG_EARTH_MEAN_RADIUS);
    arguments.results = results, arguments.results_stride = results_stride;
    // Sight lines differ in cost, so the hardware hands out every block instead of a striding grid
    nk_size_t const team_lanes = nk_geospatial_team_lanes_simt_k;
    nk_size_t const tiles = rows * nk_size_divide_round_up_(columns, team_lanes);
    nk_size_t const blocks = nk_size_divide_round_up_(tiles, nk_geospatial_threads_simt_k / team_lanes);
    void *launch_arguments[1];
    launch_arguments[0] = &arguments;
    return nk_launch_cuda_((void const *)&nk_clearances_packed_f32_cuda_kernel_,
                           blocks < 0x7FFFFFFF ? blocks : 0x7FFFFFFF, nk_geospatial_threads_simt_k, launch_arguments, 0,
                           stream);
}
#endif
#endif // NUMKONG_FAMILY_GEOSPATIAL

#endif // NUMKONG_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_GEOSPATIAL_CUDA_CUH
