/**
 *  @file test/shapes.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief Many-to-many Chamfer, Hausdorff, Wasserstein-Procrustes and Gromov-Wasserstein tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <numeric> // `std::iota`

#include "harness.hpp"        // `error_stats_t`
#include "numkong/shapes.hpp" // `nk::chamfers_packed`, `nk::shapes_pack`
#include "shapes.hpp"         // `shapes_nearest_reference`, `shapes_storage_bound`

namespace ashvardanian::numkong::test {

constexpr nk_kernel_kind_t pack_k = nk_kernel_shapes_pack_k;
constexpr nk_kernel_kind_t pack_normalized_k = nk_kernel_shapes_pack_normalized_k;

/** The interleaved coordinates of every cloud, as the packing verbs and the references take
 *  them. */
template <typename scalar_type_, std::size_t count_>
std::array<std::span<scalar_type_ const>, count_> cloud_spans(nk::vector<scalar_type_> const (&clouds)[count_]) {
    std::array<std::span<scalar_type_ const>, count_> spans;
    for (std::size_t index = 0; index != count_; ++index)
        spans[index] = {clouds[index].values_data(), clouds[index].size_values()};
    return spans;
}

template <typename scalar_type_>
nk::matrix_view<scalar_type_> cloud_xyz(nk::vector<scalar_type_> const &cloud) noexcept {
    return {cloud.data(), cloud.size_values() / 3, 3};
}

/** Packs a fixed set of clouds through @p pack_size and @p pack, for the kernels under test. */
template <typename scalar_type_, std::size_t count_, typename pack_size_type_, typename pack_type_>
tier_clouds<scalar_type_> pack_clouds(nk::vector<scalar_type_> const (&clouds)[count_], pack_size_type_ pack_size,
                                      pack_type_ pack, error_stats_t &stats) {
    std::array<std::span<scalar_type_ const>, count_> const spans = cloud_spans(clouds);
    auto packs = tier_clouds<scalar_type_>::make(spans, {}, pack_size, pack);
    stats.expect_status(packs.status);
    return std::move(packs.value);
}

/** Packs one cloud through @p pack_size and @p pack, for the kernels under test. */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_>
tier_clouds<scalar_type_> pack_cloud(nk::vector<scalar_type_> const &cloud, pack_size_type_ pack_size, pack_type_ pack,
                                     error_stats_t &stats) {
    std::array<std::span<scalar_type_ const>, 1> const spans {{{cloud.values_data(), cloud.size_values()}}};
    auto packs = tier_clouds<scalar_type_>::make(spans, {}, pack_size, pack);
    stats.expect_status(packs.status);
    return std::move(packs.value);
}

/** The pack size query through the public dispatch, shaped like a capability's, for a capability
 *  whose kernels read packs it writes none of. */
template <typename scalar_type_>
inline constexpr auto dispatched_pack_size = [](auto... arguments) noexcept {
    return host_kernel<typename scalar_type_::shapes_pack_size_kernel_t, scalar_type_>(nk_kernel_shapes_pack_size_k)(
        arguments...);
};

/** The plain pack through the public dispatch, shaped like a capability's. */
template <typename scalar_type_>
inline constexpr auto dispatched_pack = [](auto... arguments) noexcept {
    return host_kernel<typename scalar_type_::shapes_pack_kernel_t, scalar_type_>(nk_kernel_shapes_pack_k)(
        arguments...);
};

/** The normalized pack through the public dispatch, shaped like a capability's. */
template <typename scalar_type_>
inline constexpr auto dispatched_pack_normalized = [](auto... arguments) noexcept {
    return host_kernel<typename scalar_type_::shapes_pack_kernel_t, scalar_type_>(nk_kernel_shapes_pack_normalized_k)(
        arguments...);
};

/** A cloud drawn from the distribution @c NUMKONG_RANDOM_DISTRIBUTION names, moved by @p offset
 *  along every axis, and kept within a quarter of the type's range so its centered and rotated
 *  points still fit the pack. */
template <typename scalar_type_>
void random_cloud(split_mix_generator_t &generator, std::size_t points, nk_f64_t offset,
                  nk::vector<scalar_type_> &cloud) {
    resize_vector(cloud, points * 3);
    fill_random(generator, cloud);
    nk_f64_t const limit = to_double(scalar_type_::finite_max()) / 4;
    for (std::size_t i = 0; i != cloud.size_values(); ++i)
        cloud[i] = narrow<scalar_type_>(std::clamp(to_double(cloud[i]), -limit, limit) + offset);
}

/** A cloud on the 2⁻⁶ grid, stretched 3 : 2 : 1 so its principal axes stand apart, which signed
 *  axis permutations and integer translations map exactly in @c f16 and @c f32 alike. */
template <typename scalar_type_>
void stretched_cloud(split_mix_generator_t &generator, std::size_t points, nk::vector<scalar_type_> &cloud) {
    resize_vector(cloud, points * 3);
    nk::matrix_span<scalar_type_> xyz {cloud.values_data(), points, 3};
    int const extents[3] = {192, 128, 64};
    for (std::size_t i = 0; i != points; ++i)
        for (std::size_t axis = 0; axis != 3; ++axis) {
            std::uniform_int_distribution<int> steps(-extents[axis], extents[axis]);
            xyz[i, axis] = narrow<scalar_type_>(steps(generator) / 64.0);
        }
}

/** A copy of @p cloud with point i at `map(x, y, z)` of point `order[i]`. */
template <typename scalar_type_, typename map_type_>
void mapped_cloud(nk::vector<scalar_type_> const &cloud, std::vector<std::size_t> const &order, map_type_ map,
                  nk::vector<scalar_type_> &mapped) {
    resize_vector(mapped, cloud.size_values());
    auto const source = cloud_xyz(cloud);
    nk::matrix_span<scalar_type_> target {mapped.values_data(), mapped.size_values() / 3, 3};
    for (std::size_t i = 0; i != order.size(); ++i) {
        auto const point = source.row(order[i]);
        std::array<nk_f64_t, 3> const image = map(to_double(point[0]), to_double(point[1]), to_double(point[2]));
        for (std::size_t axis = 0; axis != 3; ++axis) target[i, axis] = narrow<scalar_type_>(image[axis]);
    }
}

/** @p cloud turned by a uniformly random rotation, grown by @p growth, shifted by up to @p shift
 *  along each axis and moved by up to @p noise per coordinate, into @p moved. */
template <typename scalar_type_, typename generator_type_>
void moved_cloud(generator_type_ &generator, nk::vector<scalar_type_> const &cloud, nk_f64_t growth, nk_f64_t shift,
                 nk_f64_t noise, nk::vector<scalar_type_> &moved) {
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::uniform_real_distribution<nk_f64_t> unit(-1, 1);
    nk::f64_t quaternion[4], turn[9], length = 0;
    for (nk::f64_t &value : quaternion) value = normal(generator), length = length + value * value;
    for (nk::f64_t &value : quaternion) value = value / square_root_reference(length);
    quaternion_to_mat3x3_(quaternion, turn);
    nk::matrix_view<nk::f64_t> const rotation {turn, 3, 3};
    nk_f64_t const translation[3] = {shift * unit(generator), shift * unit(generator), shift * unit(generator)};
    std::vector<std::size_t> order(cloud.size_values() / 3);
    std::iota(order.begin(), order.end(), 0);
    mapped_cloud(
        cloud, order,
        [&](nk_f64_t x, nk_f64_t y, nk_f64_t z) {
            std::array<nk_f64_t, 3> image;
            for (std::size_t axis = 0; axis != 3; ++axis)
                image[axis] = growth * (to_double(rotation[axis, 0]) * x + to_double(rotation[axis, 1]) * y +
                                        to_double(rotation[axis, 2]) * z) +
                              translation[axis] + noise * unit(generator);
            return image;
        },
        moved);
}

/** The points of each cloud of special-values case @p sweep: 22, or up to 32 in a tail. */
inline std::size_t special_cloud_points(special_case_t const &sweep) noexcept {
    return nk::divide_round_up(special_width(sweep), 3);
}

/** Fills @p buffers with two random clouds for special-values case @p sweep, each followed by
 *  one point of padding and a row past it that no call reads, and places the case in the row
 *  cloud on even cases and the column cloud on odd ones. Returns whether the type holds it. */
template <typename scalar_type_>
bool fill_special_clouds(split_mix_generator_t &generator, special_case_t const &sweep,
                         nk::vector<scalar_type_> (&buffers)[2]) {
    std::size_t const width = special_cloud_points(sweep) * 3, stride = width + 3;
    for (nk::vector<scalar_type_> &buffer : buffers) random_cloud<scalar_type_>(generator, 2 * stride / 3, 0, buffer);
    return place_special(sweep, buffers[sweep.index % 2], 1, width, stride);
}

/** Copies the clouds a special-values case reads, @p read, into @p clouds for the references, and
 *  returns the factor they were divided by: 2⁸⁰⁰ for @c f64 past 2⁵⁰⁰, where products of four
 *  coordinates overflow, otherwise 1, or NaN when a coordinate is NaN or infinite. */
template <typename scalar_type_>
nk_f64_t special_reference_clouds(std::span<scalar_type_ const> const (&read)[2],
                                  nk::vector<scalar_type_> (&clouds)[2]) {
    nk_f64_t largest = 0;
    for (std::span<scalar_type_ const> cloud : read)
        for (scalar_type_ value : cloud) {
            // `max_of` keeps its first argument past a NaN, so a NaN coordinate must return here
            nk_f64_t const magnitude = std::fabs(to_double(value));
            if (!std::isfinite(magnitude)) return std::numeric_limits<nk_f64_t>::quiet_NaN();
            largest = nk::max_of(largest, magnitude);
        }
    nk_f64_t const factor = largest > 0x1p500 ? 0x1p800 : 1;
    for (std::size_t side = 0; side != 2; ++side) {
        resize_vector(clouds[side], read[side].size());
        for (std::size_t i = 0; i != read[side].size(); ++i)
            clouds[side][i] = narrow<scalar_type_>(to_double(read[side][i]) / factor);
    }
    return factor;
}

/** Runs @p kind_ on the reference packs that also determine the storage error bounds. */
template <typename scalar_type_, nk_kernel_kind_t kind_>
nk::status_t shapes_kind_reference(std::span<shapes_reference_cloud_<reference_for<scalar_type_>> const> a_packs,
                                   std::span<shapes_reference_cloud_<reference_for<scalar_type_>> const> b_packs,
                                   nk::matrix_span<reference_for<scalar_type_>> results,
                                   nk::tensor_span<reference_for<scalar_type_>, 4> rotations = {}) {
    if constexpr (kind_ == chamfers_k || kind_ == hausdorffs_k) {
        shapes_nearest_reference<scalar_type_, kind_>(a_packs, b_packs, results, rotations);
        return nk::status_t::success_k;
    }
    else return shapes_transport_reference<scalar_type_, kind_>(a_packs, b_packs, results, rotations);
}

/** Where the random clouds of a case sit. */
enum class shapes_place_t {

    /** Moved 64 along every axis, an offset packing must center away. */
    far_k,

    /** Around the origin. */
    origin_k,
};

/** How far the random clouds of a many-to-many case reach. */
enum class shapes_reach_t {

    /** Within a quarter of the type's range. */
    in_range_k,

    /** The first row and the first two columns moved near the type's range by @ref range_power . */
    near_range_k,
};

inline std::string_view format_as(shapes_place_t place) noexcept {
    return place == shapes_place_t::far_k ? "far" : "origin";
}

inline std::string_view format_as(shapes_reach_t reach) noexcept {
    return reach == shapes_reach_t::in_range_k ? "in range" : "near range";
}

/** One @c test_shapes_pack case: a random cloud of the configured size. */
struct shapes_pack_case_t {

    /** Where the cloud sits. */
    shapes_place_t place;
};

/** The row a failed pack case prints, like "far". */
inline std::string format_as(shapes_pack_case_t const &test_case) { return fmt::format("{}", test_case.place); }

/** A cloud moved far from the origin, then one around it. */
inline std::vector<shapes_pack_case_t> shapes_pack_cases() {
    return {{shapes_place_t::far_k}, {shapes_place_t::origin_k}};
}

/** One many-to-many case: a grid of random clouds, or one pair holding a special-values sweep
 *  case. */
struct shapes_packed_case_t {

    /** Where the random clouds sit. */
    shapes_place_t place;

    /** How far the random clouds reach. */
    shapes_reach_t reach;

    /** The special-values sweep case one pair of clouds holds, if any. */
    std::optional<special_case_t> special {};
};

/** The row a failed many-to-many case prints, like "far, near range". */
inline std::string format_as(shapes_packed_case_t const &test_case) {
    std::string row = fmt::format("{}, {}", test_case.place, test_case.reach);
    if (test_case.special) fmt::format_to(std::back_inserter(row), ", {}", *test_case.special);
    return row;
}

/** Grids far from and around the origin, in range and near it, then the special-values sweep. */
inline std::vector<shapes_packed_case_t> shapes_packed_cases() {
    std::vector<shapes_packed_case_t> cases;
    for (shapes_reach_t const reach : {shapes_reach_t::in_range_k, shapes_reach_t::near_range_k})
        for (shapes_place_t const place : {shapes_place_t::far_k, shapes_place_t::origin_k})
            cases.push_back({place, reach});
    for (special_case_t const &sweep : special_cases())
        cases.push_back({shapes_place_t::origin_k, shapes_reach_t::in_range_k, sweep});
    return cases;
}

/** Sides of the tied cube @c expect_shape_pack_extremes packs from F32 and from F64 points, both
 *  past 2^(1024 / 18), where the 18th powers settling ties reaches overflow F64 unprescaled. */
inline constexpr nk_f64_t shapes_tied_cube_side_f32_k = 0x1p66, shapes_tied_cube_side_f64_k = 0x1p121;

template <typename scalar_type_, nk_kernel_kind_t kind_>
void expect_shape_pack_extremes(typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                                typename scalar_type_::shapes_pack_kernel_t pack, split_mix_generator_t &generator,
                                error_stats_t &stats) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using constant_t = typename scalar_t::shapes_distance_t;
    std::size_t const n = test_run.settings.shape_points;
    nk_f64_t const roundoff = half_ulp<constant_t>(1.0);

    // A cube's tied spreads settle through powers up to the 18th, which stay finite past 2⁶⁵ in f32
    // and 2¹²⁰ in f64, where they would overflow unprescaled
    nk_f64_t const side = scalar_t::max_exponent() < f64_t::max_exponent() ? shapes_tied_cube_side_f32_k
                                                                           : shapes_tied_cube_side_f64_k;
    if (kind_ == pack_k && side < to_double(scalar_t::finite_max())) {
        nk::vector<scalar_t> cube[1] = {make_vector<scalar_t>(24)};
        for (std::size_t i = 0; i != 24; ++i) cube[0][i] = narrow<scalar_t>(((i / 3) >> (i % 3) & 1) ? side : -side);
        tier_clouds<scalar_t> const packed = pack_clouds(cube, pack_size, pack, stats);
        if (!packed.size()) return;
        constant_t frame[4] {}, max_radius {};
        if (!stats.expect_status(
                shapes_packed_poses<scalar_t>(packed[0], nullptr, nullptr, frame, nullptr, nullptr, &max_radius)))
            return;
        bool finite = std::isfinite(to_double(max_radius));
        for (std::size_t component = 0; component != 4; ++component)
            finite &= std::isfinite(to_double(frame[component]));
        stats.expect_true(finite && std::fabs(to_double(max_radius) - std::sqrt(3.0) * side) <= 0x1p-20 * side,
                          "a tied cube near the range packed a non-finite frame or radius");
    }

    // A NaN coordinate poisons the pack, whose scale an unpack may read as infinite and restore in
    // clamped quarters, and every restored coordinate of its point stays NaN
    {
        nk::vector<scalar_t> cloud[1], restored = make_vector<scalar_t>(n * 3);
        random_cloud<scalar_t>(generator, n, 0, cloud[0]);
        nk::matrix_span<scalar_t> xyz {cloud[0].values_data(), n, 3};
        nk::matrix_view<scalar_t> const restored_points {restored.values_data(), n, 3};
        xyz[n / 2, 1] = narrow<scalar_t>(std::numeric_limits<nk_f64_t>::quiet_NaN());
        tier_clouds<scalar_t> const packed = pack_clouds(cloud, pack_size, pack, stats);
        if (!packed.size()) return;
        stats.expect_status(shapes_unpack_cloud(
            host_kernel<typename scalar_t::shapes_unpack_kernel_t, scalar_t>(nk_kernel_shapes_unpack_k), packed[0],
            restored.raw_values_data()));
        bool poisoned = true;
        for (std::size_t axis = 0; axis != 3; ++axis) poisoned &= std::isnan(to_double(restored_points[n / 2, axis]));
        stats.expect_true(poisoned, "a NaN coordinate's point unpacked to a number");
    }

    // Opposite corners at 0.7 times the largest f64, whose RMS radius √3 × side overflows, so
    // the pack keeps an infinite scale: their equal norms normalize to 1 only through a
    // compensated sum, which a plain one misses by a thousand roundings, and unpacking restores
    // them through a quarter of that radius
    if constexpr (kind_ == pack_normalized_k && scalar_t::max_exponent() >= f64_t::max_exponent()) {
        std::size_t const points = 4096;
        nk_f64_t const side = 0x1.fffffffffffffp1023 * 0.7;
        nk::vector<scalar_t> corners[1] = {make_vector<scalar_t>(points * 3)};
        for (std::size_t i = 0; i != points * 3; ++i) corners[0][i] = narrow<scalar_t>(i / 3 % 2 ? -side : side);
        tier_clouds<scalar_t> const packed = pack_clouds(corners, pack_size, pack, stats);
        if (!packed.size()) return;
        constant_t scale {}, max_radius {};
        if (!stats.expect_status(
                shapes_packed_poses<scalar_t>(packed[0], nullptr, nullptr, nullptr, &scale, nullptr, &max_radius)))
            return;
        stats.expect_true(std::isinf(to_double(scale)) && std::fabs(to_double(max_radius) - 1) <= 16 * roundoff,
                          "a cloud whose RMS radius overflows normalized off a unit radius");
        auto restored = make_vector<scalar_t>(points * 3);
        stats.expect_status(shapes_unpack_cloud(
            host_kernel<typename scalar_t::shapes_unpack_kernel_t, scalar_t>(nk_kernel_shapes_unpack_k), packed[0],
            restored.raw_values_data()));
        bool restored_close = true;
        for (std::size_t i = 0; i != points * 3; ++i)
            restored_close &= std::fabs(to_double(restored[i]) - to_double(corners[0][i])) <= 16 * roundoff * side;
        stats.expect_true(restored_close, "a cloud whose RMS radius overflows unpacked off");
    }

    // A cloud near f64's top whose frame turns off every axis by 2⁻³⁰ restores each coordinate to
    // within roundings of itself or of that share of the side, as packing divides the centered
    // points by the scale, where dividing the frame would sink its small entries into subnormals
    if constexpr (scalar_t::max_exponent() >= f64_t::max_exponent()) {
        nk_f64_t const side = 0x1.8p1022, tilt = 0x1p-30;
        nk_f64_t const corners[12] = {
            side,        side * tilt, side * tilt / 2, -side,        -side * tilt, -side * tilt / 2,
            side * tilt, side / 2,    side * tilt / 4, -side * tilt, -side / 2,    -side * tilt / 4};
        nk::vector<scalar_t> tetrahedron[1] = {make_vector<scalar_t>(12)};
        nk::vector<scalar_t> restored = make_vector<scalar_t>(12);
        for (std::size_t i = 0; i != 12; ++i) tetrahedron[0][i] = narrow<scalar_t>(corners[i]);
        tier_clouds<scalar_t> const packed = pack_clouds(tetrahedron, pack_size, pack, stats);
        if (!packed.size()) return;
        stats.expect_status(shapes_unpack_cloud(
            host_kernel<typename scalar_t::shapes_unpack_kernel_t, scalar_t>(nk_kernel_shapes_unpack_k), packed[0],
            restored.raw_values_data()));
        bool restored_close = true;
        for (std::size_t i = 0; i != 12; ++i)
            restored_close &= std::fabs(to_double(restored[i]) - corners[i]) <=
                              64 * roundoff * nk::max_of(std::fabs(corners[i]), side * tilt);
        stats.expect_true(restored_close, "a tilted cloud near f64's top lands off its input");
    }

    // Off-centre clouds near f64's top, whose farthest point lies past the range from their
    // centroid, unpack every point finite and within roundings of the side
    if constexpr (scalar_t::max_exponent() >= f64_t::max_exponent()) {
        nk_f64_t const side = 0x1.8p1023, edge = 0x1.fffffffffffffp1023 * 0.9;
        nk_f64_t const clouds[2][12] = {{side, 0, 0, side, 0, 0, side, 0, 0, -side, 0, 0},
                                        {edge, 0, 0, edge, 0, 0, -edge, 0, 0}};
        std::size_t const counts[2] = {4, 3};
        for (std::size_t shape = 0; shape != 2; ++shape) {
            std::size_t const points = counts[shape];
            nk_f64_t const reach = std::fabs(clouds[shape][0]);
            nk::vector<scalar_t> skewed[1] = {make_vector<scalar_t>(points * 3)};
            nk::vector<scalar_t> restored = make_vector<scalar_t>(points * 3);
            for (std::size_t i = 0; i != points * 3; ++i) skewed[0][i] = narrow<scalar_t>(clouds[shape][i]);
            tier_clouds<scalar_t> const packed = pack_clouds(skewed, pack_size, pack, stats);
            if (!packed.size()) return;
            stats.expect_status(shapes_unpack_cloud(
                host_kernel<typename scalar_t::shapes_unpack_kernel_t, scalar_t>(nk_kernel_shapes_unpack_k), packed[0],
                restored.raw_values_data()));
            bool restored_close = true;
            for (std::size_t i = 0; i != points * 3; ++i)
                restored_close &= std::fabs(to_double(restored[i]) - clouds[shape][i]) <= 16 * roundoff * reach;
            stats.expect_true(restored_close, "an off-centre cloud near f64's top unpacked non-finite or off");
        }
    }

    // Corners at the top of f16 restore past 65504 through their rounded packed points, where the
    // f16 unpack may overflow while the f32 one stays finite, one rounding off it where it doesn't
    if constexpr (kind_ == pack_k && scalar_t::mantissa_bits() < f32_t::mantissa_bits()) {
        nk_f64_t const corners[8 * 3] = {65504,  65504,  65504, -65504, -65504, -65504, 65504,  -65504,
                                         65504,  -65504, 65504, -65504, 65504,  65504,  -60000, -65504,
                                         -65504, 60000,  61000, -65504, 65504,  -61000, 65504,  -65504};
        nk::vector<scalar_t> cloud[1] = {make_vector<scalar_t>(8 * 3)};
        nk::vector<scalar_t> restored = make_vector<scalar_t>(8 * 3);
        for (std::size_t i = 0; i != 8 * 3; ++i) cloud[0][i] = narrow<scalar_t>(corners[i]);
        tier_clouds<scalar_t> const packed = pack_clouds(cloud, pack_size, pack, stats);
        if (!packed.size()) return;
        nk_f32_t widened[8 * 3];
        stats.expect_status(nk_shapes_unpack_f16_to_f32_best(packed[0].host, packed[0].device, packed[0].index, widened,
                                                             nk::default_capabilities(), nullptr));
        stats.expect_status(shapes_unpack_cloud(
            host_kernel<typename scalar_t::shapes_unpack_kernel_t, scalar_t>(nk_kernel_shapes_unpack_k), packed[0],
            restored.raw_values_data()));
        bool widened_close = true;
        for (std::size_t i = 0; i != 8 * 3; ++i) {
            nk_f64_t const narrowed = to_double(restored[i]);
            widened_close &= std::isfinite(widened[i]) &&
                             (!std::isfinite(narrowed) ||
                              std::fabs(narrowed - widened[i]) <= half_ulp<scalar_t>(widened[i]));
        }
        stats.expect_true(widened_close, "an f16 pack past 65504 unpacked to f32 off its f16 path or non-finite");
    }
}

/** One @c test_shapes_pack case: a random cloud packed through @p pack against the reference
 *  packing, its size against the serial kernel's, its constants within their roundings, an
 *  orthonormal proper frame, descending spreads, and the serial unpack restoring the input at its
 *  original scale within one rounding into the storage type. */
template <typename scalar_type_, nk_kernel_kind_t kind_>
void check_shapes_pack_case(error_stats_t &stats, typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                            typename scalar_type_::shapes_pack_kernel_t pack, split_mix_generator_t &generator,
                            shapes_pack_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using constant_t = typename scalar_t::shapes_distance_t; // packs keep constants in the distance type
    using raw_constant_t = typename constant_t::raw_t;
    using reference_t = reference_for<scalar_t>;
    std::size_t const n = test_run.settings.shape_points;
    nk_f64_t const roundoff = half_ulp<constant_t>(1.0);
    nk_f64_t const terms = shapes_sum_terms<scalar_t>(n);

    nk::vector<scalar_t> cloud;
    random_cloud<scalar_t>(generator, n, test_case.place == shapes_place_t::far_k ? 64 : 0, cloud);
    std::uint32_t const offsets[2] = {0, static_cast<std::uint32_t>(n)};
    nk_workspace_t pack_workspace {}, best_workspace {};
    if (!stats.expect_status(pack_size(offsets, 1, &pack_workspace))) return;
    if (!stats.expect_status(host_kernel<typename scalar_t::shapes_pack_size_kernel_t, scalar_t>(
            nk_kernel_shapes_pack_size_k)(offsets, 1, &best_workspace)))
        return;
    stats.expect_true(std::memcmp(&pack_workspace, &best_workspace, sizeof(nk_workspace_t)) == 0,
                      "the pack size differs from the dispatched kernel's");
    nk_size_t const host_bytes = pack_workspace.host.fastest_bytes, bytes = pack_workspace.device.fastest_bytes;
    stats.expect_true(pack_workspace.host.smallest_bytes == host_bytes &&
                          pack_workspace.device.smallest_bytes == bytes && !pack_workspace.host.bytes_per_slot &&
                          !pack_workspace.device.bytes_per_slot,
                      "a pack size reported a range of block sizes");
    auto host = make_vector<nk::byte_t>(host_bytes);
    auto packed = make_vector<nk::byte_t>(bytes);
    std::memset(packed.raw_values_data(), 0xFF, bytes);
    if (!stats.expect_status(
            pack(cloud.raw_values_data(), offsets, 1, host.raw_values_data(), packed.raw_values_data(), 0, 1, nullptr)))
        return;
    shapes_reference_cloud_<reference_t> const oracle = shapes_pack_reference<scalar_t, kind_>({cloud.data(), n, 3});
    nk_size_t count = 0;
    raw_constant_t centroid[3], frame[4], scale, spreads[3], max_radius;
    shapes_cloud_t const packed_cloud {host.raw_values_data(), packed.raw_values_data(), 0};
    stats.expect_status(
        host_kernel<typename scalar_t::shapes_packed_poses_kernel_t, scalar_t>(nk_kernel_shapes_packed_poses_k)(
            host.raw_values_data(), &count, centroid, frame, &scale, spreads, &max_radius, 0, 1));
    stats.expect_true(count == n, "the pack counts other points");

    nk_f64_t largest_input = 0, largest_centroid = 0;
    for (std::size_t i = 0; i != cloud.size_values(); ++i)
        largest_input = nk::max_of(largest_input, std::fabs(to_double(cloud[i])));
    for (std::size_t axis = 0; axis != 3; ++axis)
        largest_centroid = nk::max_of<nk_f64_t>(largest_centroid, std::fabs(centroid[axis]));
    nk_f64_t const radius = to_double(oracle.max_radius);
    nk_f64_t const storage = half_ulp<scalar_t>(radius);

    // The centroid sums n inputs; packed points may round a step apart from the oracle's,
    // moving the second moments by twice that times the radius per entry and the largest norm
    // by its length, which the centroid's own error also shifts
    nk_f64_t const centroid_bound = (terms + 2) * roundoff * largest_input;
    for (std::size_t axis = 0; axis != 3; ++axis) {
        stats.accumulate_bounded(constant_t(centroid[axis]), to_double(oracle.centroid[axis]), centroid_bound);
        stats.accumulate_bounded(constant_t(spreads[axis]), to_double(oracle.spreads[axis]),
                                 12 * radius * storage + (terms + 16) * roundoff * radius * radius);
    }
    stats.accumulate_bounded(constant_t(max_radius), to_double(oracle.max_radius),
                             2 * std::sqrt(3.0) * (storage + centroid_bound) + 4 * roundoff * radius);

    // The RMS radius sums n squared deviations; a centroid error moves it by at most that error
    if constexpr (kind_ == pack_k) stats.expect_true(scale == 1, "a plain pack's scale is not 1");
    else
        stats.accumulate_bounded(constant_t(scale), to_double(oracle.scale),
                                 (terms + 8) * roundoff * scale + 2 * (terms + 2) * roundoff * largest_input);
    stats.expect_true(spreads[0] >= spreads[1] && spreads[1] >= spreads[2] &&
                          spreads[2] >= -(terms + 16) * roundoff * radius * radius,
                      "the spreads are not descending");

    reference_t quaternion[4], rotation[9];
    nk_f64_t orthogonality = 0, norm = 0;
    for (std::size_t i = 0; i != 4; ++i)
        quaternion[i] = reference_t(to_double(frame[i])), norm += to_double(frame[i]) * frame[i];
    quaternion_to_mat3x3_(quaternion, rotation);
    nk::matrix_view<reference_t> const axes {rotation, 3, 3};
    for (std::size_t i = 0; i != 3; ++i)
        for (std::size_t j = 0; j != 3; ++j) {
            reference_t dot = axes[0, i] * axes[0, j] + axes[1, i] * axes[1, j] + axes[2, i] * axes[2, j];
            orthogonality = nk::max_of(orthogonality, std::fabs(to_double(dot) - (i == j)));
        }
    // Normalizing and storing round each component a few times, leaving |q|² within 8 roundings
    // of 1, and the Gram matrix and determinant of its matrix within four times that
    stats.expect_true(std::fabs(norm - 1) <= 8 * roundoff && orthogonality <= 32 * roundoff &&
                          std::fabs(to_double(det3x3_(rotation)) - 1) <= 32 * roundoff,
                      "the frame is not a unit quaternion of a proper rotation");

    // x = scale × 𝑄ᵀ × x′ + centroid lands within the rounding of x′ into the storage type, and
    // rounding it back moves it at most that far again, since the input is a candidate
    nk_f64_t const trip_bound = 2 * (std::sqrt(3.0) * scale * storage +
                                     32 * roundoff * (largest_centroid + scale * radius) +
                                     half_ulp<constant_t>(largest_centroid));
    auto restored = make_vector<scalar_t>(n * 3);
    stats.expect_status(
        shapes_unpack_cloud(host_kernel<typename scalar_t::shapes_unpack_kernel_t, scalar_t>(nk_kernel_shapes_unpack_k),
                            packed_cloud, restored.raw_values_data()));
    nk_f64_t trip_error = 0;
    for (std::size_t i = 0; i != cloud.size_values(); ++i)
        trip_error = nk::max_of(trip_error, std::fabs(to_double(restored[i]) - to_double(cloud[i])));
    stats.expect_true(trip_error <= trip_bound, "an unpacked point lands off its input");
}

/** Packs of @p kind_: an empty cloud, the owner's table against the kernel's packs, the extremes
 *  of @c expect_shape_pack_extremes , then @c shapes_pack_cases through
 *  @c check_shapes_pack_case . */
template <typename scalar_type_, nk_kernel_kind_t kind_>
error_stats_t test_shapes_pack(typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                               typename scalar_type_::shapes_pack_kernel_t pack) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using constant_t = typename scalar_t::shapes_distance_t;
    using raw_constant_t = typename constant_t::raw_t;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const n = test_run.settings.shape_points;

    {
        std::uint32_t const offsets[2] = {0, 0};
        nk_workspace_t workspace {};
        if (!stats.expect_status(pack_size(offsets, 1, &workspace))) return stats;
        nk_size_t const host_bytes = workspace.host.fastest_bytes, bytes = workspace.device.fastest_bytes;
        auto host = make_vector<nk::byte_t>(host_bytes);
        auto packed = make_vector<nk::byte_t>(bytes);
        std::memset(packed.raw_values_data(), 0xFF, bytes);
        stats.expect_status(pack(nullptr, offsets, 1, host.raw_values_data(), packed.raw_values_data(), 0, 1, nullptr));
        nk_size_t count = 0;
        raw_constant_t centroid[3], frame[4], scale, spreads[3], max_radius;
        stats.expect_status(
            host_kernel<typename scalar_t::shapes_packed_poses_kernel_t, scalar_t>(nk_kernel_shapes_packed_poses_k)(
                host.raw_values_data(), &count, centroid, frame, &scale, spreads, &max_radius, 0, 1));
        stats.expect_true(count == 0, "an empty cloud packs a point");
        stats.accumulate_bounded(constant_t::from_raw(max_radius), 0.0, 0.0);
        stats.accumulate_bounded(constant_t::from_raw(frame[3]), 1.0, 0.0);
        stats.accumulate_bounded(constant_t::from_raw(scale), 1.0, 0.0);
        for (std::size_t axis = 0; axis != 3; ++axis) {
            stats.accumulate_bounded(constant_t::from_raw(centroid[axis]), 0.0, 0.0);
            stats.accumulate_bounded(constant_t::from_raw(spreads[axis]), 0.0, 0.0);
            stats.accumulate_bounded(constant_t::from_raw(frame[axis]), 0.0, 0.0);
        }
    }

    // The owner packs every cloud as the kernel does, behind one table of pointers
    {
        nk::vector<scalar_t> coordinates;
        random_cloud<scalar_t>(generator, n + n / 2 + 1, 0, coordinates);
        nk::matrix_view<scalar_t> const clouds(coordinates.values_data(), n + n / 2 + 1, 3);
        std::uint32_t const offsets[] = {0, static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(n + n / 2 + 1)};
        nk::shapes_packed_matrix<scalar_t> owned;
        auto const packed_status = kind_ == pack_k ? nk::shapes_pack(clouds, {offsets, 3u}, owned)
                                                   : nk::shapes_pack_normalized(clouds, {offsets, 3u}, owned);
        if (!stats.expect_status(packed_status)) return stats;
        auto const [second_shape, shape_status] = nk::shapes_packed_poses(owned, 1);
        std::size_t const largest = nk::shapes_packed_shape(owned).largest_points;
        stats.expect_status(shape_status);
        if (!stats.expect_true(owned.size() == 2, "wrong pack count")) return stats;
        stats.expect_true(nk::shapes_packed_poses(owned, 2).status == nk::status_t::unexpected_dimensions_k,
                          "a cloud past the pack was read");
        stats.expect_true(largest == n, "wrong maximum point count");
        stats.expect_true(second_shape.points == n / 2 + 1, "wrong second cloud size");
        {
            nk_workspace_t workspace {};
            if (!stats.expect_status(host_kernel<typename scalar_t::shapes_pack_size_kernel_t, scalar_t>(
                    nk_kernel_shapes_pack_size_k)(offsets, 2, &workspace)))
                return stats;
            nk_size_t const host_bytes = workspace.host.fastest_bytes;
            nk_size_t const device_bytes = workspace.device.fastest_bytes;
            auto host = make_vector<nk::byte_t>(host_bytes);
            auto device = make_vector<nk::byte_t>(device_bytes);
            std::memset(host.raw_values_data(), 0xA5, host_bytes);
            std::memset(device.raw_values_data(), 0xA5, device_bytes);
            using pack_t = typename scalar_t::shapes_pack_kernel_t;
            pack_t const dispatched = host_kernel<pack_t, scalar_t>(kind_);
            for (nk_size_t end = owned.size(); end; --end)
                if (!stats.expect_status(dispatched(clouds.raw_values_data(), offsets, 2, host.raw_values_data(),
                                                    device.raw_values_data(), end - 1, end, nullptr)))
                    return stats;
            stats.expect_true(std::memcmp(owned.host(), host.raw_values_data(), host_bytes) == 0 &&
                                  std::memcmp(owned.device(), device.raw_values_data(), device_bytes) == 0,
                              "the owner's blocks differ from the kernel's");
            stats.expect_true(reinterpret_cast<std::uintptr_t>(owned.host()) % nk_default_alignment_k == 0 &&
                                  reinterpret_cast<std::uintptr_t>(owned.device()) % nk_default_alignment_k == 0,
                              "the owner's blocks miss the default alignment");
        }
        auto restored = make_vector<scalar_t>(n * 3);
        stats.expect_status(nk::shapes_unpack(owned, 0, {restored.data(), n, 3}));
        stats.expect_true(nk::shapes_unpack(owned, 0, {restored.data(), n, 2}) == nk::status_t::unexpected_dimensions_k,
                          "unpacking accepted a short row");
        // A matrix that never packed holds no blocks, so every verb scores nothing against it
        {
            nk::shapes_packed_matrix<scalar_t> const none;
            constant_t const unlimited = constant_t::positive_infinity();
            constant_t scores[2];
            nk::matrix_span<constant_t> const no_rows {scores, 0, 2}, no_columns {scores, 2, 0};
            bool const scored = nk::succeeded(nk::rmsds_packed(none, owned, no_rows)) &&
                                nk::succeeded(nk::hausdorffs_packed(owned, none, no_columns, {}, unlimited)) &&
                                nk::succeeded(nk::chamfers_packed(none, owned, no_rows, {}, unlimited, {})) &&
                                nk::succeeded(nk::wassersteinprocrustes_packed(owned, none, no_columns, {}, {})) &&
                                nk::succeeded(nk::gromovwassersteins_packed(none, owned, no_rows, {}, {})) &&
                                nk::succeeded(nk::warpingprocrustes_packed(owned, none, no_columns, {}, {}));
            stats.expect_true(scored, "a verb failed on a batch that never packed");
        }
        std::uint32_t const no_clouds[] = {0};
        stats.expect_status(
            nk::shapes_pack(nk::matrix_view<scalar_t>(coordinates.values_data(), 0, 3), {no_clouds, 1u}, owned));
        stats.expect_true(owned.size() == 0, "packing an empty batch kept a cloud");
        std::uint32_t const descending[] = {0, offsets[2], offsets[1], offsets[2]};
        stats.expect_true(nk::shapes_pack(clouds, {descending, 4u}, owned) == nk::status_t::unexpected_dimensions_k,
                          "a descending offsets table was accepted");
        std::uint32_t const spread[] = {0, 0, offsets[1], 0, offsets[2]};
        nk::vector_view<std::uint32_t> const strided(reinterpret_cast<nk::byte_t const *>(spread), 3u,
                                                     2 * sizeof(std::uint32_t));
        stats.expect_true(nk::shapes_pack(clouds, strided, owned) == nk::status_t::unexpected_dimensions_k,
                          "a strided offsets view was read as one run");
    }

    expect_shape_pack_extremes<scalar_t, kind_>(pack_size, pack, generator, stats);

    deadline_t const deadline = test_run.settings.deadline();
    std::vector<shapes_pack_case_t> const cases = shapes_pack_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        shapes_pack_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_shapes_pack_case<scalar_t, kind_>(stats, pack_size, pack, generator, test_case);
    }
    return stats;
}

/** A distance in the reference type with the bound a kernel's result must stay within. */
template <typename reference_type_>
struct distance_reference_ {
    reference_type_ distance;
    nk_f64_t bound;
};

/** Calls a many-to-many kernel through @p call over @p rows by @p columns into @p results and
 *  @p rotations, first filled with values no kernel writes, and records its status. */
template <typename scalar_type_, typename call_type_>
bool run_shapes_packed(error_stats_t &stats, call_type_ const &call, tier_clouds<scalar_type_> const &rows,
                       tier_clouds<scalar_type_> const &columns,
                       nk::vector<typename scalar_type_::shapes_distance_t::raw_t> &results,
                       nk::vector<nk_f32_t> &rotations) {
    using raw_distance_t = typename scalar_type_::shapes_distance_t::raw_t;
    resize_vector(results, rows.size() * columns.size());
    resize_vector(rotations, rows.size() * columns.size() * 9);
    std::fill_n(results.values_data(), results.size(), raw_distance_t(-1));
    std::fill_n(rotations.values_data(), rotations.size(), nk_f32_t(-2));
    return stats.expect_status(call(rows, columns, results.data(), rotations.data()));
}

/** The largest entry of |Rᵀ × R − 𝐼| for the row-major 3 × 3 rotation R at @p entries. */
inline nk_f64_t rotation_orthogonality(nk_f32_t const *entries) noexcept {
    nk::matrix_view<nk_f32_t> const rotation {entries, 3, 3};
    nk_f64_t worst = 0;
    for (std::size_t i = 0; i != 3; ++i)
        for (std::size_t j = 0; j != 3; ++j) {
            nk_f64_t dot = 0;
            for (std::size_t k = 0; k != 3; ++k) dot += to_double(rotation[k, i]) * rotation[k, j];
            worst = nk::max_of(worst, std::fabs(dot - (i == j)));
        }
    return worst;
}

/** The distance a kernel of @p kind_ must report between the reference packs of @p row_count and
 *  @p column_count points, within its bound and both packs' displacement: the @p oracle 's, or for
 *  Wasserstein-Procrustes, which may settle in another optimum, the @p fit its own rotation leaves,
 *  within three entry bounds more of the column's radius. */
template <typename scalar_type_, nk_kernel_kind_t kind_>
distance_reference_<reference_for<scalar_type_>> judged_distance(
    shapes_reference_cloud_<reference_for<scalar_type_>> const &row_reference,
    shapes_reference_cloud_<reference_for<scalar_type_>> const &column_reference, std::size_t row_count,
    std::size_t column_count, nk_f64_t fit, reference_for<scalar_type_> oracle) noexcept {
    using reference_t = reference_for<scalar_type_>;
    nk_f64_t const column_radius = to_double(column_reference.max_radius);
    nk_f64_t const displacement = shapes_storage_bound<scalar_type_, kind_>(row_reference) +
                                  shapes_storage_bound<scalar_type_, kind_>(column_reference);
    if constexpr (kind_ != wassersteinprocrustes_k)
        return {oracle,
                shapes_distance_bound<scalar_type_, kind_>(row_count, column_count, to_double(row_reference.max_radius),
                                                           column_radius, to_double(oracle), displacement)};
    else
        return {reference_t(fit),
                shapes_distance_bound<scalar_type_, kind_>(row_count, column_count, to_double(row_reference.max_radius),
                                                           column_radius, fit, displacement) +
                    3 * shapes_rotation_bound<scalar_type_, kind_>(0) * column_radius};
}

/**
 *  @brief One @c shapes_packed_cases row of @c test_shapes_kind, called through @p call over packs
 *      that @p pack_size and @p pack make.
 *
 *  A grid of random clouds of mixed sizes matches the oracle, with its sides swapped too, every
 *  rotation is orthogonal and fits the clouds about as well as the oracle's, and each cloud scores
 *  zero against itself within its bound. A sweep case places its special value in the row or the
 *  column cloud, read up to its count: a NaN or an infinite coordinate read scores NaN with a NaN
 *  rotation, and finite extremes score finite within the bound.
 */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_type_, typename pack_type_,
          typename call_type_>
void check_shapes_kind_case(error_stats_t &stats, pack_size_type_ pack_size, pack_type_ pack, call_type_ const &call,
                            split_mix_generator_t &generator, shapes_packed_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_t>;
    using reference_cloud_t = shapes_reference_cloud_<reference_t>;
    constexpr nk_kernel_kind_t fit_kind_k = kind_ == gromovwassersteins_k ? wassersteinprocrustes_k : kind_;
    std::size_t const n = test_run.settings.shape_points;
    nk_f64_t const entry_bound = shapes_rotation_bound<scalar_t, kind_>(0);
    nk::vector<raw_distance_t> results, transposed_results;
    nk::vector<nk_f32_t> rotations, transposed_rotations;

    if (test_case.special) {
        special_case_t const &sweep = *test_case.special;
        nk::vector<scalar_t> buffers[2], clouds[2];
        if (!fill_special_clouds(generator, sweep, buffers)) return;
        std::size_t const points = special_cloud_points(sweep);
        std::span<scalar_t const> const read[2] = {std::span<scalar_t const>(buffers[0]).first(points * 3),
                                                   std::span<scalar_t const>(buffers[1]).first(points * 3)};
        auto const rows = tier_clouds<scalar_t>::make(std::span(read, 1), {}, pack_size, pack);
        auto const columns = tier_clouds<scalar_t>::make(std::span(read + 1, 1), {}, pack_size, pack);
        if (!stats.expect_status(rows.status) || !stats.expect_status(columns.status) ||
            !run_shapes_packed(stats, call, rows.value, columns.value, results, rotations))
            return;
        nk_f64_t const reference_scale = special_reference_clouds(read, clouds);
        nk_f64_t expected = std::numeric_limits<nk_f64_t>::quiet_NaN(), bound = 0, unit = 1;
        if (!std::isnan(reference_scale)) {
            std::array<std::span<scalar_t const>, 2> const spans = cloud_spans(clouds);
            std::vector<reference_cloud_t> const pair = shapes_pack_references_<scalar_t>(spans);
            reference_t oracle[1], oracle_rotation[9];
            stats.expect_status(shapes_kind_reference<scalar_t, kind_>(
                {pair.data(), 1}, {pair.data() + 1, 1}, {oracle, 1, 1}, {oracle_rotation, {1, 1, 3, 3}}));
            nk_f64_t const fit = rotation_fit<kind_>(pair[0], pair[1], &rotations[0], scalar_t::dtype());
            distance_reference_<reference_t> const judgement = judged_distance<scalar_t, kind_>(
                pair[0], pair[1], points, points, fit, oracle[0]);
            expected = to_double(judgement.distance), bound = judgement.bound, unit = reference_scale;
            // Judged in the clouds' units, where the bound stays finite unless the distance does
            if (std::isinf(expected * unit)) expected *= unit, bound *= unit, unit = 1;
        }
        nk_f64_t const observed = to_double(distance_t::from_raw(results[0]));
        if (!special_value_holds(distance_t(observed / unit), expected, bound))
            report_special_failure("shapes", sweep, 0, observed, expected * unit);
        bool rotation_follows = true;
        for (std::size_t entry = 0; entry != 9; ++entry)
            rotation_follows &= std::isnan(reference_scale) == std::isnan(rotations[entry]);
        stats.expect_true(rotation_follows, "a rotation is NaN past finite clouds or a number past non-finite ones");
        return;
    }

    std::size_t const row_points[] = {n, n / 2 + 2, 1};
    std::size_t const column_points[] = {n, 2 * n / 3 + 1, n / 4 + 3};
    nk::vector<scalar_t> row_clouds[std::size(row_points)], column_clouds[std::size(column_points)];
    nk::vector<scalar_t> reference_row_clouds[std::size(row_points)];
    nk::vector<scalar_t> reference_column_clouds[std::size(column_points)];
    nk_f64_t const offset = test_case.place == shapes_place_t::far_k ? 64 : 0;
    for (std::size_t index = 0; index != std::size(row_points); ++index)
        random_cloud<scalar_t>(generator, row_points[index], offset, row_clouds[index]);
    for (std::size_t index = 0; index != std::size(column_points); ++index)
        random_cloud<scalar_t>(generator, column_points[index], offset, column_clouds[index]);
    // Near the range, the first row and the first two columns move near the type's range. Where
    // that overflows the reference, the rest move up by the scale that keeps it finite, and the
    // reference reads every cloud back by that
    nk_f64_t reference_scale = 1;
    if (test_case.reach == shapes_reach_t::near_range_k) {
        nk_f64_t const power = range_power<scalar_t>({&row_clouds[0], &column_clouds[0], &column_clouds[1]});
        for (nk::vector<scalar_t> *cloud : {&row_clouds[0], &column_clouds[0], &column_clouds[1]})
            scaled_cloud(*cloud, power, *cloud);
        constexpr int kind_degree = kind_ == chamfers_k || kind_ == hausdorffs_k ? shapes_nearest_reference_degree_k
                                                                                 : shapes_transport_reference_degree_k;
        reference_scale = shapes_reference_scale<scalar_t>(nk::max_of(shapes_pack_reference_degree_k, kind_degree), n,
                                                           {row_clouds[0], column_clouds[0], column_clouds[1]});
        for (nk::vector<scalar_t> *cloud : {&row_clouds[1], &row_clouds[2], &column_clouds[2]})
            scaled_cloud(*cloud, reference_scale, *cloud);
    }
    for (std::size_t index = 0; index != std::size(row_points); ++index)
        scaled_cloud(row_clouds[index], 1 / reference_scale, reference_row_clouds[index]);
    for (std::size_t index = 0; index != std::size(column_points); ++index)
        scaled_cloud(column_clouds[index], 1 / reference_scale, reference_column_clouds[index]);
    auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
    auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
    if (!run_shapes_packed(stats, call, rows, columns, results, rotations) ||
        !run_shapes_packed(stats, call, columns, rows, transposed_results, transposed_rotations))
        return;

    std::array<std::span<scalar_t const>, std::size(row_points)> const row_spans = cloud_spans(reference_row_clouds);
    std::array<std::span<scalar_t const>, std::size(column_points)> const column_spans = cloud_spans(
        reference_column_clouds);
    std::vector<reference_cloud_t> const row_references = shapes_pack_references_<scalar_t>(row_spans);
    std::vector<reference_cloud_t> const column_references = shapes_pack_references_<scalar_t>(column_spans);
    std::vector<reference_t> references(rows.size() * columns.size(), reference_t(0.0));
    std::vector<reference_t> reference_rotations(rows.size() * columns.size() * 9, reference_t(0.0));
    nk::matrix_span<reference_t> const oracle {references.data(), rows.size(), columns.size()};
    nk::tensor_span<reference_t, 4> const oracle_turns {reference_rotations.data(),
                                                        {rows.size(), columns.size(), 3, 3}};
    if (!stats.expect_status(
            shapes_kind_reference<scalar_t, kind_>(row_references, column_references, oracle, oracle_turns)))
        return;
    nk::matrix_view<raw_distance_t> const scores {results.data(), rows.size(), columns.size()};
    nk::matrix_view<raw_distance_t> const swapped_scores {transposed_results.data(), columns.size(), rows.size()};
    nk::tensor_view<nk_f32_t, 4> const turns {rotations.data(), {rows.size(), columns.size(), 3, 3}};
    nk::tensor_view<nk_f32_t, 4> const swapped_turns {transposed_rotations.data(), {columns.size(), rows.size(), 3, 3}};
    for (std::size_t row = 0; row != rows.size(); ++row)
        for (std::size_t column = 0; column != columns.size(); ++column) {
            reference_cloud_t const &row_reference = row_references[row], &column_reference = column_references[column];
            nk_f64_t const row_radius = to_double(row_reference.max_radius);
            nk_f64_t const column_radius = to_double(column_reference.max_radius);
            nk_f32_t const *rotation = &turns[row, column, 0, 0];
            nk_f64_t const fit = rotation_fit<kind_>(row_reference, column_reference, rotation, scalar_t::dtype());
            distance_reference_<reference_t> const judgement = judged_distance<scalar_t, kind_>(
                row_reference, column_reference, row_points[row], column_points[column], fit, oracle[row, column]);
            reference_t const expected = judgement.distance * reference_t(reference_scale);
            nk_f64_t const bound = judgement.bound * reference_scale;
            stats.accumulate_bounded(distance_t::from_raw(scores[row, column]), expected, bound);
            // Swapped sides transpose the distance and the rotation, each within its bound
            stats.accumulate_bounded(distance_t::from_raw(swapped_scores[column, row]), expected, bound);
            for (std::size_t i = 0; i != 3; ++i)
                for (std::size_t j = 0; j != 3; ++j)
                    stats.accumulate_bounded(f32_t(swapped_turns[column, row, j, i]), turns[row, column, i, j],
                                             2 * entry_bound);

            // Near-tied flips may pick another rotation than the oracle's, so a rotation counts
            // by its fit, which may trail the oracle's by two distance bounds for the pick and
            // by 3 × bound × r for entries a bound off
            stats.expect_true(rotation_orthogonality(rotation) <= 4 * entry_bound, "a rotation is not orthogonal");
            nk_f64_t const oracle_fit = rotation_fit<kind_>(row_reference, column_reference,
                                                            &oracle_turns[row, column, 0, 0], scalar_t::dtype());
            nk_f64_t const fit_displacement = shapes_storage_bound<scalar_t, fit_kind_k>(row_reference) +
                                              shapes_storage_bound<scalar_t, fit_kind_k>(column_reference);
            nk_f64_t const fit_bound = shapes_distance_bound<scalar_t, fit_kind_k>(
                row_points[row], column_points[column], row_radius, column_radius, oracle_fit, fit_displacement);
            stats.expect_true(fit <= oracle_fit + 2 * fit_bound + 3 * entry_bound * column_radius,
                              "a rotation fits the clouds worse than the oracle's");
        }

    // A cloud scores zero against itself within its kind's distance bound
    if (!run_shapes_packed(stats, call, rows, rows, transposed_results, transposed_rotations)) return;
    nk::matrix_view<raw_distance_t> const self {transposed_results.data(), rows.size(), rows.size()};
    for (std::size_t row = 0; row != rows.size(); ++row) {
        nk_f64_t const own_radius = shapes_packed_radius<scalar_t>(rows[row]);
        stats.accumulate_bounded(
            distance_t::from_raw(self[row, row]), 0.0,
            shapes_distance_bound<scalar_t, kind_>(row_points[row], row_points[row], own_radius, own_radius, 0, 0));
    }
}

/**
 *  @brief Checks one many-to-many kernel, called through @p call over row and column packs.
 *
 *  Checks the empty-cloud conventions, invariance to rotation, reflection, translation and point
 *  order, normalized packs, the rescale and transport extremes, then @c shapes_packed_cases through
 *  @c check_shapes_kind_case. It packs through @p pack_size, @p pack and @p pack_normalized, and
 *  checks those packs as @ref test_shapes_pack does.
 */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_type_, typename pack_type_,
          typename pack_normalized_type_, typename call_type_>
error_stats_t test_shapes_kind(pack_size_type_ pack_size, pack_type_ pack, pack_normalized_type_ pack_normalized,
                               call_type_ const &call) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_t>;
    using reference_cloud_t = shapes_reference_cloud_<reference_t>;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const n = test_run.settings.shape_points;
    nk_f64_t const roundoff = half_ulp<distance_t>(1.0);
    nk::vector<raw_distance_t> results;
    nk::vector<nk_f32_t> rotations;
    auto const expect_identity = [&](nk_f32_t const *rotation) {
        for (std::size_t i = 0; i != 9; ++i) stats.accumulate_bounded(f32_t(rotation[i]), i % 4 == 0 ? 1.0 : 0.0, 0.0);
    };
    nk_f64_t const entry_bound = shapes_rotation_bound<scalar_t, kind_>(0);

    // Empty clouds: zero against each other, infinite against anything else, with identity
    // rotations; an empty grid succeeds without reading a pack or writing a result
    {
        nk::vector<scalar_t> row_clouds[2], column_clouds[2];
        random_cloud<scalar_t>(generator, n, 0, row_clouds[1]);
        random_cloud<scalar_t>(generator, n, 0, column_clouds[1]);
        auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
        auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
        if (run_shapes_packed(stats, call, rows, columns, results, rotations)) {
            nk_f64_t const row_only = results[2], column_only = results[1];
            stats.accumulate_bounded(distance_t::from_raw(results[0]), 0.0, 0.0);
            stats.expect_true(std::isinf(row_only) && row_only > 0 && std::isinf(column_only) && column_only > 0 &&
                                  std::isfinite(to_double(results[3])),
                              "empty clouds broke the infinity conventions");
            nk::matrix_view<nk_f32_t> const turns {rotations.data(), 4, 9};
            for (std::size_t cell : {0, 1, 2}) expect_identity(turns.row(cell).data());
        }
        auto const [none, none_status] = tier_clouds<scalar_t>::make({}, {}, pack_size, pack);
        stats.expect_status(none_status);
        stats.expect_true(
            call(none, columns, nullptr, nullptr) == nk_success_k && call(rows, none, nullptr, nullptr) == nk_success_k,
            "an empty grid failed");
    }

    // Exact rigid motions and a shuffle of one cloud keep its distance to another
    {
        nk::vector<scalar_t> base;
        stretched_cloud<scalar_t>(generator, n, base);
        std::vector<std::size_t> order(n), shuffled(n);
        std::iota(order.begin(), order.end(), 0), std::iota(shuffled.begin(), shuffled.end(), 0);
        std::shuffle(shuffled.begin(), shuffled.end(), generator);
        nk::vector<scalar_t> row_clouds[4], column_clouds[1];
        mapped_cloud(
            base, order, [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {x, y, z}; },
            row_clouds[0]);
        mapped_cloud(
            base, order,
            [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {-y + 5, -z - 7, x + 3}; },
            row_clouds[1]);
        mapped_cloud(
            base, order,
            [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {y - 6, x + 2, z + 4}; },
            row_clouds[2]);
        mapped_cloud(
            base, shuffled, [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {x, y, z}; },
            row_clouds[3]);
        stretched_cloud<scalar_t>(generator, 2 * n / 3 + 1, column_clouds[0]);
        auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
        auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
        if (run_shapes_packed(stats, call, rows, columns, results, rotations)) {
            nk_f64_t const a_radius = shapes_packed_radius<scalar_t>(rows[0]),
                           b_radius = shapes_packed_radius<scalar_t>(columns[0]);
            // Each packed coordinate may round one step apart between the poses
            nk_f64_t const displacement = 2 * std::sqrt(3.0) * half_ulp<scalar_t>(a_radius) +
                                          64 * roundoff * (a_radius + 10);
            nk_f64_t const bound = (kind_ == gromovwassersteins_k ? 2 : 1) * displacement +
                                   2 * shapes_distance_bound<scalar_t, kind_>(n, columns.largest_cloud_points(),
                                                                              a_radius, b_radius, results[0], 0);
            for (std::size_t pose = 1; pose != 4; ++pose)
                stats.expect_true(
                    std::fabs(to_double(results[pose]) - results[0]) <= bound,
                    pose == 3 ? "shuffling the points changed the distance" : "a rigid motion changed the distance");
        }
    }

    // Between normalized packs, a cloud scores about zero against its turned, moved and grown copy,
    // though the copy's rounded inputs turn the principal axes by up to twice their displacement
    // over the smallest gap between the spreads
    {
        nk::vector<scalar_t> base;
        stretched_cloud<scalar_t>(generator, n, base);
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        nk::vector<scalar_t> row_clouds[1], column_clouds[1];
        mapped_cloud(
            base, order, [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {x, y, z}; },
            row_clouds[0]);
        moved_cloud(generator, base, 3.7, 4, 0, column_clouds[0]);
        nk_f64_t largest_input = 0;
        for (std::size_t i = 0; i != column_clouds[0].size_values(); ++i)
            largest_input = nk::max_of(largest_input, std::fabs(to_double(column_clouds[0][i])));
        auto const rows = pack_clouds(row_clouds, pack_size, pack_normalized, stats);
        auto const columns = pack_clouds(column_clouds, pack_size, pack_normalized, stats);
        if (run_shapes_packed(stats, call, rows, columns, results, rotations)) {
            reference_cloud_t const a = shapes_pack_reference<scalar_t, pack_normalized_k>(
                {row_clouds[0].data(), n, 3});
            reference_cloud_t const b = shapes_pack_reference<scalar_t, pack_normalized_k>(
                {column_clouds[0].data(), n, 3});
            nk_f64_t const a_radius = to_double(a.max_radius), b_radius = to_double(b.max_radius);
            nk_f64_t const b_scale = to_double(b.scale);
            nk_f64_t const spreads[3] = {to_double(a.spreads[0]), to_double(a.spreads[1]), to_double(a.spreads[2])};
            // The copy's input rounding in normalized units, then each side's packing
            nk_f64_t const displacement = std::sqrt(3.0) * half_ulp<scalar_t>(largest_input) / b_scale +
                                          2 * std::sqrt(3.0) * half_ulp<scalar_t>(a_radius) +
                                          64 * roundoff * (a_radius + 10);
            nk_f64_t const gap = nk::min_of(spreads[0] - spreads[1], spreads[1] - spreads[2]);
            nk_f64_t const turned = kind_ == chamfers_k || kind_ == hausdorffs_k ? 2 * a_radius * displacement / gap
                                                                                 : 0;
            nk_f64_t const rounding = (kind_ == gromovwassersteins_k ? 2 : 1) * displacement +
                                      2 * shapes_distance_bound<scalar_t, kind_>(n, n, a_radius, b_radius, results[0],
                                                                                 0);
            stats.expect_true(std::fabs(to_double(results[0])) <= rounding + turned,
                              "a grown copy scores above zero between normalized packs");
            auto const plain_rows = pack_clouds(row_clouds, pack_size, pack, stats);
            auto const plain_columns = pack_clouds(column_clouds, pack_size, pack, stats);
            if (run_shapes_packed(stats, call, plain_rows, plain_columns, results, rotations))
                stats.expect_true(to_double(results[0]) > rounding * b_scale,
                                  "a grown copy scores within rounding of zero between plain packs");
        }
    }

    // Lines whose RMS is a power of two past 1 keep a normalized scale off it, which the kinds
    // would read as a plain pack's unit, and it moves their distance to a line of another length
    // by at most the roundings of a self-distance
    {
        nk::vector<scalar_t> lines[2];
        for (std::size_t index = 0; index != 2; ++index) {
            lines[index] = make_vector<scalar_t>(6);
            for (std::size_t i = 0; i != 6; ++i)
                lines[index][i] = narrow<scalar_t>(i % 3 ? 0 : (i ? 2.0 : -2.0) + index * (i ? 1.0 : -1.0));
        }
        auto const packs = pack_clouds(lines, pack_size, pack_normalized, stats);
        distance_t scale {};
        stats.expect_status(
            shapes_packed_poses<scalar_t>(packs[0], nullptr, nullptr, nullptr, &scale, nullptr, nullptr));
        int exponent = 0;
        bool const power_of_two = std::frexp(to_double(scale), &exponent) == 0.5;
        stats.expect_true(!power_of_two && std::fabs(to_double(scale) - 2) <= 4 * roundoff,
                          "a normalized RMS of 2 kept a power of two or a scale beyond its roundings");
        if (run_shapes_packed(stats, call, packs, packs, results, rotations))
            stats.expect_true(std::fabs(to_double(results[1])) <=
                                  4 * roundoff + shapes_distance_bound<scalar_t, kind_>(2, 2, 1, 1, 0, 0),
                              "a normalized line of RMS 2 scores apart from one of RMS 3");
    }

    // The public lower bounds hold across f64's rescale at 2¹⁰⁰: lines of radii 2¹⁰⁰ and 2¹⁰⁰ + 2⁸⁰
    // pack at scales 1 and 2, and lie 2⁸⁰ apart
    if constexpr (scalar_t::mantissa_bits() >= f64_t::mantissa_bits() &&
                  (kind_ == hausdorffs_k || kind_ == wassersteinprocrustes_k)) {
        nk::vector<scalar_t> row_lines[1], column_lines[1];
        for (nk::vector<scalar_t> *line : {&row_lines[0], &column_lines[0]}) {
            nk_f64_t const radius = line == &row_lines[0] ? 0x1p100 : 0x1p100 + 0x1p80;
            *line = make_vector<scalar_t>(6);
            for (std::size_t i = 0; i != 6; ++i) (*line)[i] = narrow<scalar_t>(i == 0 ? -radius : i == 3 ? radius : 0);
        }
        auto const rows = pack_clouds(row_lines, pack_size, pack, stats);
        auto const columns = pack_clouds(column_lines, pack_size, pack, stats);
        distance_t scales[2] {}, radii[2] {}, spreads[2][3] {};
        for (std::size_t side = 0; side != 2; ++side)
            stats.expect_status(shapes_packed_poses<scalar_t>(side ? columns[0] : rows[0], nullptr, nullptr, nullptr,
                                                              &scales[side], spreads[side], &radii[side]));
        stats.expect_true(to_double(scales[0]) == 1 && to_double(scales[1]) == 2,
                          "lines around 2¹⁰⁰ packed on the same side of the rescale");
        nk_f64_t bound = std::fabs(to_double(radii[0]) - to_double(radii[1]));
        if constexpr (kind_ == wassersteinprocrustes_k) {
            bound = 0;
            for (std::size_t axis = 0; axis != 3; ++axis) {
                nk_f64_t const gap = std::sqrt(to_double(spreads[0][axis])) - std::sqrt(to_double(spreads[1][axis]));
                bound += gap * gap;
            }
            bound = std::sqrt(bound);
        }
        if (run_shapes_packed(stats, call, rows, columns, results, rotations))
            stats.expect_true(std::isfinite(to_double(results[0])) && to_double(results[0]) >= bound * (1 - 0x1p-40) &&
                                  bound >= 0x1p80 * (1 - 0x1p-40),
                              "a public lower bound passes the distance across the rescale");
    }

    // Two far points beside small tied ones leave reduced costs below the potentials' ulp, so the
    // certifying sweep refreshes compensated potentials after every pivot, for points or a gradient
    if constexpr (scalar_t::mantissa_bits() >= f64_t::mantissa_bits() &&
                  (kind_ == wassersteinprocrustes_k || kind_ == gromovwassersteins_k)) {
        static constexpr nk_f64_t points[34][3] = {{0x1.d78p+21, 0x1.a7p+21, 0x1.6cp+21},
                                                   {-0x1.08p+18, -0x1.b687p+18, 0x1.5d55p+21},
                                                   {-0x1.1ep-2, 0x1.4p-3, -0x1.6p-4},
                                                   {0x1.b8p-4, -0x1.e7p-2, 0x1.a7p-8},
                                                   {-0x1.8p-3, 0x1.cp-4, -0x1p-4},
                                                   {0x1p-3, 0x1.4p-2, -0x1.6p-4},
                                                   {0x1.e8p-2, -0x1p-3, 0x1.cp-8},
                                                   {-0x1p-2, 0x1.6p-2, 0x1.cp-4},
                                                   {0x1.afp-2, -0x1.91p-2, -0x1.86p-2},
                                                   {0x1p-1, -0x1p-1, -0x1.ep-4},
                                                   {0x1.e1p-2, 0x1.28p-4, -0x1.04cp-2},
                                                   {0x1.9p-2, -0x1p-1, -0x1.8p-4},
                                                   {0x1.3e4p+20, 0x1p+13, -0x1.34p+19},
                                                   {-0x1.00ep+20, -0x1.53p+19, 0x1.6cp+17},
                                                   {-0x1.74p-3, -0x1.51p-2, -0x1.56p-4},
                                                   {0x1.6p-2, -0x1.9p-4, 0x1.94p-3},
                                                   {0x1.4p-2, 0x1.5bp-2, -0x1.aep-3},
                                                   {0x1.ap-2, -0x1.8p-4, -0x1.4p-4},
                                                   {-0x1.b8p-6, -0x1.50cp-2, 0x1.3p-2},
                                                   {-0x1.74ee6fb8p-3, -0x1.36791cp-2, 0x1.93a63p-3},
                                                   {0x1.6d9d2p-2, 0x1.900f922p-2, 0x1.65396fcp-2},
                                                   {0x1.6d9d27ep-2, -0x1.cebb614p-2, -0x1.563488p-4},
                                                   {-0x1.36b87ap-4, -0x1.6p-2, 0x1.70db438p-2},
                                                   {-0x1.785043p-6, -0x1.c23ab2p-4, -0x1.99ffdap-4},
                                                   {-0x1.74p-3, -0x1.8p-4, 0x1.ap-3},
                                                   {0x1.8p-2, 0x1p-2, -0x1p-4},
                                                   {0x1.4p-2, -0x1p-10, -0x1p-3},
                                                   {-0x1.3p-3, 0x1.34p-4, 0x1.f8p-3},
                                                   {0x1.cp-2, -0x1p-5, 0x1.52p-2},
                                                   {0x1.7p-2, -0x1.8p-4, -0x1.5p-4},
                                                   {-0x1.ap-3, 0x1.dp-2, -0x1p-4},
                                                   {-0x1.74p-3, -0x1p-3, 0x1.cp-3},
                                                   {0x1.6ep-2, 0x1.4p-2, 0x1.94p-3},
                                                   {-0x1.28p-2, -0x1.6p-2, -0x1.1p-2}};
        nk::vector<scalar_t> row_cloud[1] = {make_vector<scalar_t>(12 * 3)};
        nk::vector<scalar_t> column_cloud[1] = {make_vector<scalar_t>(22 * 3)};
        for (std::size_t i = 0; i != 12 * 3; ++i) row_cloud[0][i] = narrow<scalar_t>(points[i / 3][i % 3]);
        for (std::size_t i = 0; i != 22 * 3; ++i) column_cloud[0][i] = narrow<scalar_t>(points[12 + i / 3][i % 3]);
        auto const rows = pack_clouds(row_cloud, pack_size, pack, stats);
        auto const columns = pack_clouds(column_cloud, pack_size, pack, stats);
        if (run_shapes_packed(stats, call, rows, columns, results, rotations)) {
            reference_cloud_t const row = shapes_pack_reference<scalar_t>({row_cloud[0].data(), 12, 3});
            reference_cloud_t const column = shapes_pack_reference<scalar_t>({column_cloud[0].data(), 22, 3});
            bool finite = std::isfinite(to_double(results[0]));
            for (std::size_t entry = 0; entry != 9; ++entry) finite &= std::isfinite(rotations[entry]);
            stats.expect_true(finite && rotation_orthogonality(&rotations[0]) <= 4 * entry_bound,
                              "finite clouds gave a non-finite distance or a non-orthogonal rotation");
            reference_t oracle[1];
            stats.expect_status(shapes_kind_reference<scalar_t, kind_>({&row, 1}, {&column, 1}, {oracle, 1, 1}));
            nk_f64_t const fit = rotation_fit<kind_>(row, column, &rotations[0], scalar_t::dtype());
            distance_reference_<reference_t> const expected = judged_distance<scalar_t, kind_>(row, column, 12, 22, fit,
                                                                                               oracle[0]);
            stats.accumulate_bounded(distance_t::from_raw(results[0]), expected.distance, expected.bound);
        }
    }

    deadline_t const deadline = test_run.settings.deadline();
    std::vector<shapes_packed_case_t> const cases = shapes_packed_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        shapes_packed_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_shapes_kind_case<scalar_t, kind_>(stats, pack_size, pack, call, generator, test_case);
    }
    stats.merge(test_shapes_pack<scalar_t, pack_k>(pack_size, pack));
    stats.merge(test_shapes_pack<scalar_t, pack_normalized_k>(pack_size, pack_normalized));
    return stats;
}

/** Checks a Chamfer or Hausdorff kernel through @p score, then its limit: at or above the unlimited
 *  distance it reports that distance within its bound, below it reports something past the limit,
 *  on sizes around the edge of every tile. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_type_, typename pack_type_,
          typename pack_normalized_type_, typename score_type_>
error_stats_t test_shapes_packed(pack_size_type_ pack_size, pack_type_ pack, pack_normalized_type_ pack_normalized,
                                 score_type_ const &score) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    raw_distance_t const infinity = distance_t::positive_infinity().raw_;
    auto const call = [&](tier_clouds<scalar_type_> const &rows, tier_clouds<scalar_type_> const &columns,
                          raw_distance_t *results,
                          nk_f32_t *rotations) { return score(rows, columns, results, rotations, infinity); };
    error_stats_t stats = test_shapes_kind<scalar_type_, kind_>(pack_size, pack, pack_normalized, call);

    // A stream apart from the one the extended test draws
    split_mix_generator_t generator(case_stream_key(1));
    nk::vector<scalar_type_> clouds[2];
    for (std::size_t points : {std::size_t(1), std::size_t(3), std::size_t(4), std::size_t(7), std::size_t(8),
                               std::size_t(9), std::size_t(31), std::size_t(33), std::size_t(64)}) {
        random_cloud<scalar_type_>(generator, points, 0, clouds[0]);
        random_cloud<scalar_type_>(generator, points + 1, 0, clouds[1]);
        auto const first = pack_cloud(clouds[0], pack_size, pack, stats);
        auto const second = pack_cloud(clouds[1], pack_size, pack, stats);
        raw_distance_t exact = 0, swapped = 0, bounded = 0;
        stats.expect_true(score(first, second, &exact, nullptr, infinity) == nk_success_k, "an unbounded pair failed");
        stats.expect_true(score(second, first, &swapped, nullptr, infinity) == nk_success_k, "a swapped pair failed");
        nk_f64_t const rerun_bound = shapes_distance_bound<scalar_type_, kind_>(
            points, points + 1, shapes_packed_radius<scalar_type_>(first[0]),
            shapes_packed_radius<scalar_type_>(second[0]), exact, 0);
        stats.accumulate_bounded(distance_t::from_raw(swapped), exact, rerun_bound);
        for (raw_distance_t limit : {raw_distance_t(0), exact / 4, exact / 2, exact, exact * 2}) {
            stats.expect_true(score(first, second, &bounded, nullptr, limit) == nk_success_k, "a bounded pair failed");
            if (exact <= limit) stats.accumulate_bounded(distance_t::from_raw(bounded), exact, rerun_bound);
            else stats.expect_true(bounded > limit, "a limit admitted a distance past it");
        }
    }
    // A scaled copy puts the Hausdorff distance on the gap between radii, the header bound's edge
    if constexpr (kind_ == hausdorffs_k)
        for (std::size_t draw = 0, draws = scaled_iterations(256); draw != draws; ++draw) {
            std::size_t const points = 1 + draw % 33;
            random_cloud<scalar_type_>(generator, points, 0, clouds[0]);
            resize_vector(clouds[1], points * 3);
            for (std::size_t i = 0; i != clouds[0].size_values(); ++i)
                clouds[1][i] = narrow<scalar_type_>(to_double(clouds[0][i]) * 1.25);
            auto const first = pack_cloud(clouds[0], pack_size, pack, stats);
            auto const second = pack_cloud(clouds[1], pack_size, pack, stats);
            raw_distance_t exact = 0, bounded = 0;
            stats.expect_true(score(first, second, &exact, nullptr, infinity) == nk_success_k,
                              "an unbounded pair failed");
            stats.expect_true(score(first, second, &bounded, nullptr, exact) == nk_success_k, "a bounded pair failed");
            stats.accumulate_bounded(
                distance_t::from_raw(bounded), exact,
                shapes_distance_bound<scalar_type_, kind_>(points, points, shapes_packed_radius<scalar_type_>(first[0]),
                                                           shapes_packed_radius<scalar_type_>(second[0]), exact, 0));
        }
    return stats;
}

/** Checks a Hausdorff kernel through @ref test_shapes_packed. */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename pack_normalized_type_,
          typename kernel_type_>
error_stats_t test_hausdorffs_packed(pack_size_type_ pack_size, pack_type_ pack, pack_normalized_type_ pack_normalized,
                                     kernel_type_ kernel) {
    using raw_distance_t = typename scalar_type_::shapes_distance_t::raw_t;
    auto const score = [&](tier_clouds<scalar_type_> const &rows, tier_clouds<scalar_type_> const &columns,
                           raw_distance_t *results, nk_f32_t *rotations, raw_distance_t limit) {
        return shapes_verb(kernel, rows, columns, results, columns.size() * sizeof(raw_distance_t), rotations, &limit,
                           nullptr);
    };
    return test_shapes_packed<scalar_type_, hausdorffs_k>(pack_size, pack, pack_normalized, score);
}

/** Checks a Chamfer kernel through @ref test_shapes_packed, on the fastest workspace that
 *  @p workspace_query reports, then at the bounds of that record and off its boundary. */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename pack_normalized_type_,
          typename workspace_query_type_, typename kernel_type_>
error_stats_t test_chamfers_packed(pack_size_type_ pack_size, pack_type_ pack, pack_normalized_type_ pack_normalized,
                                   workspace_query_type_ workspace_query, kernel_type_ kernel) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    auto const score = [&](tier_clouds<scalar_type_> const &rows, tier_clouds<scalar_type_> const &columns,
                           raw_distance_t *results, nk_f32_t *rotations, raw_distance_t limit) {
        nk_workspace_t workspace;
        if (nk_status_t const status = workspace_query(rows.largest_cloud_points(), columns.largest_cloud_points(),
                                                       &workspace, nullptr);
            status != nk_success_k)
            return status;
        auto scratch = make_vector<nk::byte_t>(nk::max_of<nk_size_t>(workspace.device.fastest_bytes, 1));
        return shapes_verb(kernel, rows, columns, results, columns.size() * sizeof(raw_distance_t), rotations, &limit,
                           scratch.data(), workspace.device.fastest_bytes, nullptr);
    };
    error_stats_t stats = test_shapes_packed<scalar_type_, chamfers_k>(pack_size, pack, pack_normalized, score);

    // A stream apart from the one the extended test draws
    split_mix_generator_t generator(case_stream_key(2));
    nk::vector<scalar_type_> row_clouds[1], column_clouds[1];
    random_cloud<scalar_type_>(generator, test_run.settings.shape_points, 0, row_clouds[0]);
    random_cloud<scalar_type_>(generator, test_run.settings.shape_points / 2 + 2, 0, column_clouds[0]);
    auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
    auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
    nk_workspace_t workspace;
    if (!stats.expect_status(
            workspace_query(rows.largest_cloud_points(), columns.largest_cloud_points(), &workspace, nullptr)))
        return stats;
    auto storage = make_vector<nk::byte_t>(workspace.device.fastest_bytes + nk_default_alignment_k);
    std::span<nk::byte_t> const scratch = storage;
    auto const fastest_memory = scratch.first(workspace.device.fastest_bytes);
    raw_distance_t const limit = distance_t::positive_infinity().raw_;
    raw_distance_t result, fastest;
    nk_f32_t rotation[9];
    auto const launch = [&](std::span<nk::byte_t> memory) {
        return shapes_verb(kernel, rows, columns, &result, sizeof(result), rotation, &limit, memory.data(),
                           memory.size(), nullptr);
    };
    if (!stats.expect_status(launch(fastest_memory))) return stats;
    fastest = result;
    nk_f64_t const rerun_bound = shapes_distance_bound<scalar_type_, chamfers_k>(
        rows.largest_cloud_points(), columns.largest_cloud_points(), shapes_packed_radius<scalar_type_>(rows[0]),
        shapes_packed_radius<scalar_type_>(columns[0]), fastest, 0);
    expect_workspace_sizes(stats, workspace, scratch, launch,
                           [&] { stats.accumulate_bounded(distance_t::from_raw(result), fastest, rerun_bound); });
    stats.expect_true(launch(scratch.subspan(8, workspace.device.fastest_bytes)) == nk_misaligned_k,
                      "a misaligned workspace was not refused");
    // An empty row slice scores nothing, so it takes no workspace and writes no result
    result = limit;
    stats.expect_true(kernel(rows.host(), rows.device(), columns.host(), columns.device(), &result, sizeof(result), 0,
                             0, rotation, &limit, nullptr, 0, nullptr) == nk_success_k &&
                          result == limit,
                      "an empty row slice took a workspace");
    return stats;
}

/** Checks a transport kernel on the fastest workspace that @p workspace_query reports, then at the
 *  bounds of that record and off its boundary. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_type_, typename pack_type_,
          typename pack_normalized_type_, typename workspace_query_type_, typename kernel_type_>
error_stats_t test_shapes_packed_workspace(pack_size_type_ pack_size, pack_type_ pack,
                                           pack_normalized_type_ pack_normalized, workspace_query_type_ workspace_query,
                                           kernel_type_ kernel) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    auto const call_with = [&](tier_clouds<scalar_type_> const &rows, tier_clouds<scalar_type_> const &columns,
                               raw_distance_t *results, nk_f32_t *rotations, std::span<nk::byte_t> workspace) {
        return shapes_verb(kernel, rows, columns, results, columns.size() * sizeof(raw_distance_t), rotations,
                           workspace.data(), workspace.size(), nullptr);
    };
    auto const call = [&](tier_clouds<scalar_type_> const &rows, tier_clouds<scalar_type_> const &columns,
                          raw_distance_t *results, nk_f32_t *rotations) {
        nk_workspace_t workspace;
        if (nk_status_t const status = workspace_query(rows.largest_cloud_points(), columns.largest_cloud_points(),
                                                       &workspace, nullptr);
            status != nk_success_k)
            return status;
        auto scratch = make_vector<nk::byte_t>(nk::max_of<nk_size_t>(workspace.device.fastest_bytes, 1));
        return call_with(rows, columns, results, rotations, {scratch.data(), workspace.device.fastest_bytes});
    };
    error_stats_t stats = test_shapes_kind<scalar_t, kind_>(pack_size, pack, pack_normalized, call);

    // A stream apart from the one the extended test draws
    split_mix_generator_t generator(case_stream_key(1));
    nk::vector<scalar_t> row_clouds[1], column_clouds[1];
    random_cloud<scalar_t>(generator, test_run.settings.shape_points, 0, row_clouds[0]);
    random_cloud<scalar_t>(generator, test_run.settings.shape_points / 2 + 2, 0, column_clouds[0]);
    auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
    auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
    nk_workspace_t workspace;
    if (!stats.expect_status(
            workspace_query(rows.largest_cloud_points(), columns.largest_cloud_points(), &workspace, nullptr)))
        return stats;
    auto storage = make_vector<nk::byte_t>(workspace.device.fastest_bytes + nk_default_alignment_k);
    std::span<nk::byte_t> const scratch = storage;
    auto const fastest_memory = scratch.first(workspace.device.fastest_bytes);
    raw_distance_t result, fastest;
    nk_f32_t rotation[9];
    auto const launch = [&](std::span<nk::byte_t> memory) {
        return call_with(rows, columns, &result, rotation, memory);
    };
    if (!stats.expect_status(launch(fastest_memory))) return stats;
    fastest = result;
    nk_f64_t const rerun_bound = shapes_distance_bound<scalar_type_, kind_>(
        rows.largest_cloud_points(), columns.largest_cloud_points(), shapes_packed_radius<scalar_type_>(rows[0]),
        shapes_packed_radius<scalar_type_>(columns[0]), fastest, 0);
    expect_workspace_sizes(stats, workspace, scratch, launch,
                           [&] { stats.accumulate_bounded(distance_t::from_raw(result), fastest, rerun_bound); });
    stats.expect_true(launch(scratch.subspan(8, workspace.device.fastest_bytes)) == nk_misaligned_k,
                      "a misaligned workspace was not refused");
    // A grid of empty clouds scores zero on the workspace sized for them
    nk::vector<scalar_t> empty_clouds[2];
    auto const empties = pack_clouds(empty_clouds, pack_size, pack, stats);
    nk_workspace_t empty_workspace;
    if (!stats.expect_status(workspace_query(0, 0, &empty_workspace, nullptr))) return stats;
    raw_distance_t empty_results[4] = {-1, -1, -1, -1};
    nk_f32_t empty_rotations[36];
    if (stats.expect_status(call_with(empties, empties, empty_results, empty_rotations,
                                      scratch.first(empty_workspace.device.fastest_bytes))))
        for (raw_distance_t const empty : empty_results)
            stats.accumulate_bounded(distance_t::from_raw(empty), 0.0, 0.0);
    return stats;
}

/** Kabsch's RMSD of @p b_points onto @p a_points, matched by index:
 *  √(Σ‖(aᵢ − ā) − R × (bᵢ − b̄)‖² / n), where @p rotation receives R = V × Uᵀ from the SVD of
 *  H = Σ (bᵢ − b̄) × (aᵢ − ā)ᵀ, flipping its least significant axis on a reflection. */
template <typename scalar_type_>
reference_for<scalar_type_> kabsch_reference(nk::matrix_view<scalar_type_> a_points,
                                             nk::matrix_view<scalar_type_> b_points,
                                             nk::matrix_span<reference_for<scalar_type_>> rotation) {
    using reference_t = reference_for<scalar_type_>;
    std::size_t const n = a_points.extent(0);
    reference_t const count(to_double(n));
    reference_t a_centroid[3] {}, b_centroid[3] {}, cross[9] {};
    nk::matrix_span<reference_t> covariance {cross, 3, 3};
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t axis = 0; axis != 3; ++axis)
            a_centroid[axis] = a_centroid[axis] + widen<reference_t>(a_points[i, axis]),
            b_centroid[axis] = b_centroid[axis] + widen<reference_t>(b_points[i, axis]);
    for (std::size_t axis = 0; axis != 3; ++axis)
        a_centroid[axis] = a_centroid[axis] / count, b_centroid[axis] = b_centroid[axis] / count;
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t b_axis = 0; b_axis != 3; ++b_axis)
            for (std::size_t a_axis = 0; a_axis != 3; ++a_axis)
                covariance[b_axis, a_axis] = covariance[b_axis, a_axis] +
                                             (widen<reference_t>(b_points[i, b_axis]) - b_centroid[b_axis]) *
                                                 (widen<reference_t>(a_points[i, a_axis]) - a_centroid[a_axis]);
    reference_t svd_u[9], svd_v[9], turn[9];
    svd3x3_(cross, svd_u, svd_v);
    rotation_from_svd_(svd_u, svd_v, turn);
    if (det3x3_(turn) < reference_t(0.0)) {
        nk::matrix_span<reference_t> right {svd_v, 3, 3};
        for (std::size_t row = 0; row != 3; ++row) right[row, 2] = reference_t(0.0) - right[row, 2];
        rotation_from_svd_(svd_u, svd_v, turn);
    }
    nk::matrix_view<reference_t> const proper {turn, 3, 3};
    for (std::size_t row = 0; row != 3; ++row)
        for (std::size_t column = 0; column != 3; ++column) rotation[row, column] = proper[row, column];
    reference_t sum {};
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t row = 0; row != 3; ++row) {
            reference_t residual = widen<reference_t>(a_points[i, row]) - a_centroid[row];
            for (std::size_t column = 0; column != 3; ++column)
                residual = residual -
                           rotation[row, column] * (widen<reference_t>(b_points[i, column]) - b_centroid[column]);
            sum = sum + residual * residual;
        }
    return square_root_reference(sum / count);
}

/** Kabsch survives as the special case of Wasserstein-Procrustes: between a cloud and its rigid
 *  motion, with noise far below its closest pair distance, the identity plan is optimal, so the
 *  result is the Kabsch RMSD and rotation. */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename workspace_query_type_,
          typename kernel_type_>
error_stats_t test_shapes_kabsch(pack_size_type_ pack_size, pack_type_ pack, workspace_query_type_ workspace_query,
                                 kernel_type_ kernel) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using reference_t = reference_for<scalar_t>;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const n = test_run.settings.shape_points;
    // Lattice points may coincide or sit close, where noise lets a swapped plan beat the identity
    auto const closest_pair_distance = [n](nk::matrix_view<scalar_t> xyz) {
        nk_f64_t closest = std::numeric_limits<nk_f64_t>::infinity();
        for (std::size_t i = 0; i != n; ++i)
            for (std::size_t k = i + 1; k != n; ++k) {
                nk_f64_t squared = 0;
                for (std::size_t axis = 0; axis != 3; ++axis) {
                    nk_f64_t const difference = to_double(xyz[i, axis]) - to_double(xyz[k, axis]);
                    squared += difference * difference;
                }
                closest = nk::min_of(closest, squared);
            }
        return std::sqrt(closest);
    };
    nk::vector<scalar_t> clouds[2];
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        stretched_cloud<scalar_t>(generator, n, clouds[0]);
        auto const first = cloud_xyz(clouds[0]);
        nk_f64_t const noise = nk::min_of(std::ldexp(1.0, -7), closest_pair_distance(first) / 32);
        moved_cloud(generator, clouds[0], 1, 4, noise, clouds[1]);
        auto const rows = pack_cloud(clouds[0], pack_size, pack, stats);
        auto const columns = pack_cloud(clouds[1], pack_size, pack, stats);
        nk_workspace_t workspace;
        if (!stats.expect_status(workspace_query(n, n, &workspace, nullptr))) return stats;
        auto scratch = make_vector<nk::byte_t>(workspace.device.fastest_bytes);
        typename distance_t::raw_t result;
        nk_f32_t rotation[9];
        if (!stats.expect_status(shapes_verb(kernel, rows, columns, &result, sizeof(result), rotation, scratch.data(),
                                             scratch.size_bytes(), nullptr)))
            continue;

        reference_t reference_rotation[9];
        auto const second = cloud_xyz(clouds[1]);
        reference_t const reference = kabsch_reference(first, second, {reference_rotation, 3, 3});
        auto const a = shapes_pack_reference(first);
        auto const b = shapes_pack_reference(second);
        nk_f64_t const a_radius = to_double(a.max_radius), b_radius = to_double(b.max_radius);
        // Packing moves each point, and the RMSD by as much
        nk_f64_t const displacement = shapes_storage_bound<scalar_t, wassersteinprocrustes_k>(a) +
                                      shapes_storage_bound<scalar_t, wassersteinprocrustes_k>(b);
        stats.accumulate_bounded(distance_t::from_raw(result), reference,
                                 shapes_distance_bound<scalar_t, wassersteinprocrustes_k>(
                                     n, n, a_radius, b_radius, to_double(reference), displacement));

        // The rotation turns by about the cross-covariance error over its smaller singular values
        nk_f64_t const spreads[3] = {to_double(a.spreads[0]), to_double(a.spreads[1]), to_double(a.spreads[2])};
        nk_f64_t const rotation_bound = shapes_rotation_bound<scalar_t, wassersteinprocrustes_k>(
            4 * std::sqrt(spreads[0] + spreads[1] + spreads[2]) * displacement / (spreads[1] + spreads[2]));
        nk_f64_t rotation_error = 0;
        for (std::size_t i = 0; i != 9; ++i)
            rotation_error = nk::max_of(rotation_error, std::fabs(rotation[i] - to_double(reference_rotation[i])));
        stats.expect_true(rotation_error <= rotation_bound, "the rotation differs from Kabsch's");
    }
    return stats;
}

/** RMS distance of a frame's points from its centroid, the spread its centered moments see. */
template <typename scalar_type_>
nk_f64_t centroid_spread(nk::matrix_view<scalar_type_> frame) noexcept {
    std::size_t const n = frame.extent(0);
    if (!n) return 0;
    nk_f64_t centroid[3] = {0, 0, 0}, sum = 0;
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t axis = 0; axis != 3; ++axis) centroid[axis] += to_double(frame[i, axis]) / n;
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t axis = 0; axis != 3; ++axis) {
            nk_f64_t const delta = to_double(frame[i, axis]) - centroid[axis];
            sum += delta * delta;
        }
    return std::sqrt(sum / n);
}

/** The largest magnitude of a frame's coordinates. */
template <typename scalar_type_>
nk_f64_t largest_coordinate(nk::matrix_view<scalar_type_> frame) noexcept {
    nk_f64_t largest = 0;
    for (auto const &coordinate : frame.dims()) largest = nk::max_of(largest, std::fabs(to_double(coordinate)));
    return largest;
}

/**
 *  @brief Bounds the error of an RMSD kernel by the arithmetic it performs.
 *
 *  Packing rounds each centered and rotated coordinate once into the input type, moving every point
 *  by at most the unit roundoff of its norm, and so the RMSD by that share of @p spread, the sum of
 *  both frames' RMS distances from their centroids. The @c f16 fold sums the moments in f32, adding
 *  n roundings of their total, n × @p spread², which the square root turns into its own root or its
 *  ratio to the RMSD, as the one-to-one tests bounded it. The @c f32 residual pass runs in f64,
 *  where a centroid n roundings off shifts each frame by up to that share of @p largest, and the
 *  sums add n roundings of the spread.
 */
template <typename scalar_type_>
nk_f64_t rmsd_error_bound(std::size_t n, nk_f64_t rmsd, nk_f64_t spread, nk_f64_t largest) noexcept {
    nk_f64_t const input_roundoff = half_ulp<scalar_type_>(1.0);
    if constexpr (scalar_type_::mantissa_bits() < f32_t::mantissa_bits()) {
        nk_f64_t const ssd_error = nk_rmsds_error_bound(scalar_type_::dtype(), n).magnitude * spread * spread;
        nk_f64_t const root_error = rmsd > 0 ? nk::min_of(std::sqrt(ssd_error), ssd_error / rmsd)
                                             : std::sqrt(ssd_error);
        return input_roundoff * spread + root_error;
    }
    else {
        nk_f64_t const wide_roundoff = half_ulp<f64_t>(1.0);
        return input_roundoff * spread + (n + 2) * wide_roundoff * largest +
               2 * nk_rmsds_error_bound(scalar_type_::dtype(), n).magnitude * spread;
    }
}

/** Kabsch's RMSD of two frames in the reference type, with its @ref rmsd_error_bound. */
template <typename scalar_type_>
distance_reference_<reference_for<scalar_type_>> rmsd_reference(nk::matrix_view<scalar_type_> row_frame,
                                                                nk::matrix_view<scalar_type_> column_frame) {
    reference_for<scalar_type_> rotation[9];
    auto const distance = kabsch_reference(row_frame, column_frame, {rotation, 3, 3});
    nk_f64_t const spread = centroid_spread(row_frame) + centroid_spread(column_frame);
    nk_f64_t const largest = largest_coordinate(row_frame) + largest_coordinate(column_frame);
    return {distance, rmsd_error_bound<scalar_type_>(row_frame.extent(0), to_double(distance), spread, largest)};
}

/** Calls an RMSD @p kernel over @p rows by @p columns into @p results, first filled with values no
 *  kernel writes. */
template <typename scalar_type_, typename kernel_type_>
nk_status_t run_rmsds_packed(kernel_type_ kernel, tier_clouds<scalar_type_> const &rows,
                             tier_clouds<scalar_type_> const &columns,
                             std::vector<typename scalar_type_::shapes_distance_t::raw_t> &results) {
    using raw_distance_t = typename scalar_type_::shapes_distance_t::raw_t;
    results.assign(rows.size() * columns.size(), raw_distance_t(-1));
    return shapes_verb(kernel, rows, columns, results.data(), columns.size() * sizeof(raw_distance_t), nullptr);
}

/** Holds @p result , an RMSD kernel's between two frames, to @ref rmsd_reference , which reads the
 *  frames @p reference_scale times smaller where they would overflow it near the range. */
template <typename scalar_type_>
void expect_rmsd_pair(error_stats_t &stats, nk::vector<scalar_type_> const &row_frame,
                      nk::vector<scalar_type_> const &column_frame,
                      typename scalar_type_::shapes_distance_t::raw_t result, nk_f64_t reference_scale = 1) {
    using reference_t = reference_for<scalar_type_>;
    distance_reference_<reference_t> const expected = rmsd_reference(cloud_xyz(row_frame), cloud_xyz(column_frame));
    stats.accumulate_bounded(scalar_type_::shapes_distance_t::from_raw(result),
                             expected.distance * reference_t(reference_scale), reference_scale * expected.bound);
}

/** One @c shapes_packed_cases row of @c test_rmsds_packed. Unrelated frames and a rigid motion of
 *  one frame with noise compare within @ref rmsd_error_bound . A sweep case places its special
 *  value in the row or the column frame, read up to its count: a NaN or an infinite coordinate
 *  read scores NaN, and finite extremes score finite within the bound. */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename kernel_type_>
void check_rmsds_packed_case(error_stats_t &stats, pack_size_type_ pack_size, pack_type_ pack, kernel_type_ kernel,
                             split_mix_generator_t &generator, shapes_packed_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_t>;
    std::size_t const n = test_run.settings.shape_points;
    std::vector<raw_distance_t> results;

    if (test_case.special) {
        special_case_t const &sweep = *test_case.special;
        nk::vector<scalar_t> buffers[2], frames[2];
        if (!fill_special_clouds(generator, sweep, buffers)) return;
        std::size_t const points = special_cloud_points(sweep);
        std::span<scalar_t const> const read[2] = {std::span<scalar_t const>(buffers[0]).first(points * 3),
                                                   std::span<scalar_t const>(buffers[1]).first(points * 3)};
        auto const rows = tier_clouds<scalar_t>::make(std::span(read, 1), {}, pack_size, pack);
        auto const columns = tier_clouds<scalar_t>::make(std::span(read + 1, 1), {}, pack_size, pack);
        if (!stats.expect_status(rows.status) || !stats.expect_status(columns.status) ||
            !stats.expect_status(run_rmsds_packed(kernel, rows.value, columns.value, results)))
            return;
        nk_f64_t const reference_scale = special_reference_clouds(read, frames);
        nk_f64_t expected = std::numeric_limits<nk_f64_t>::quiet_NaN(), bound = 0;
        if (!std::isnan(reference_scale)) {
            distance_reference_<reference_t> const reference = rmsd_reference(cloud_xyz(frames[0]),
                                                                              cloud_xyz(frames[1]));
            expected = to_double(reference.distance) * reference_scale, bound = reference.bound * reference_scale;
        }
        if (!special_value_holds(distance_t::from_raw(results[0]), expected, bound))
            report_special_failure("rmsds", sweep, 0, to_double(distance_t::from_raw(results[0])), expected);
        return;
    }

    nk::vector<scalar_t> row_frames[2], column_frames[3], reference_row_frames[2], reference_column_frames[3];
    nk_f64_t const offset = test_case.place == shapes_place_t::far_k ? 64 : 0;
    for (nk::vector<scalar_t> &frame : row_frames) random_cloud<scalar_t>(generator, n, offset, frame);
    for (nk::vector<scalar_t> &frame : column_frames) random_cloud<scalar_t>(generator, n, offset, frame);
    // Near the range, the first row and two columns move near the type's range, and the rest move
    // up by the scale that keeps Kabsch's powers finite in the reference, which reads them all back
    nk_f64_t reference_scale = 1;
    if (test_case.reach == shapes_reach_t::near_range_k) {
        nk_f64_t const power = range_power<scalar_t>({&row_frames[0], &column_frames[0], &column_frames[1]});
        for (nk::vector<scalar_t> *frame : {&row_frames[0], &column_frames[0], &column_frames[1]})
            scaled_cloud(*frame, power, *frame);
        reference_scale = shapes_reference_scale<scalar_t>(shapes_rmsds_reference_degree_k, n,
                                                           {row_frames[0], column_frames[0], column_frames[1]});
        for (nk::vector<scalar_t> *frame : {&row_frames[1], &column_frames[2]})
            scaled_cloud(*frame, reference_scale, *frame);
    }
    for (std::size_t index = 0; index != std::size(row_frames); ++index)
        scaled_cloud(row_frames[index], 1 / reference_scale, reference_row_frames[index]);
    for (std::size_t index = 0; index != std::size(column_frames); ++index)
        scaled_cloud(column_frames[index], 1 / reference_scale, reference_column_frames[index]);
    auto const rows = pack_clouds(row_frames, pack_size, pack, stats);
    auto const columns = pack_clouds(column_frames, pack_size, pack, stats);
    if (!stats.expect_status(run_rmsds_packed(kernel, rows, columns, results))) return;
    nk::matrix_view<raw_distance_t> const scores {results.data(), rows.size(), columns.size()};
    for (std::size_t row = 0; row != rows.size(); ++row)
        for (std::size_t column = 0; column != columns.size(); ++column)
            expect_rmsd_pair(stats, reference_row_frames[row], reference_column_frames[column], scores[row, column],
                             reference_scale);

    // Rigid motions of one frame, with noise well below its spread, align to nearly zero
    nk::vector<scalar_t> bases[1], moved[1];
    random_cloud<scalar_t>(generator, n, offset, bases[0]);
    moved_cloud(generator, bases[0], 1, 4, std::ldexp(centroid_spread(cloud_xyz(bases[0])), -10), moved[0]);
    auto const base_packs = pack_clouds(bases, pack_size, pack, stats);
    auto const moved_packs = pack_clouds(moved, pack_size, pack, stats);
    if (stats.expect_status(run_rmsds_packed(kernel, base_packs, moved_packs, results)))
        expect_rmsd_pair(stats, bases[0], moved[0], results[0]);
}

/**
 *  @brief Checks a superposed RMSD kernel over shape packs against Kabsch in the reference type.
 *
 *  Empty frames score zero, the kernel refuses frames of other sizes, two-point and collinear
 *  frames and lines in f64's top binade compare within @ref rmsd_error_bound , then
 *  @c shapes_packed_cases run through @c check_rmsds_packed_case.
 */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename kernel_type_>
error_stats_t test_rmsds_packed(pack_size_type_ pack_size, pack_type_ pack, kernel_type_ kernel) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const n = test_run.settings.shape_points;
    std::vector<raw_distance_t> results;

    stats.expect_true(kernel(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
                             reinterpret_cast<nk_stream_t>(&stats)) == nk_device_memory_mismatch_k,
                      "a CPU RMSD call took a stream");

    // Empty frames score zero, an empty grid succeeds, and frames of other sizes are refused
    {
        nk::vector<scalar_t> empty[2], mixed[2];
        random_cloud<scalar_t>(generator, n, 0, mixed[0]);
        random_cloud<scalar_t>(generator, n + 1, 0, mixed[1]);
        auto const empty_packs = pack_clouds(empty, pack_size, pack, stats);
        auto const mixed_packs = pack_clouds(mixed, pack_size, pack, stats);
        if (stats.expect_status(run_rmsds_packed(kernel, empty_packs, empty_packs, results)))
            stats.expect_true(std::all_of(results.begin(), results.end(), [](raw_distance_t r) { return r == 0; }),
                              "empty frames score above zero");
        auto const [none, none_status] = tier_clouds<scalar_t>::make({}, {}, pack_size, pack);
        stats.expect_status(none_status);
        stats.expect_true(run_rmsds_packed(kernel, none, mixed_packs, results) == nk_success_k, "an empty grid failed");
        stats.expect_true(run_rmsds_packed(kernel, mixed_packs, mixed_packs, results) == nk_unexpected_dimensions_k,
                          "frames of other sizes were not refused");
    }

    // Two-point and collinear frames repeat the largest root of the quaternion polynomial exactly:
    // a line against the same steps along another line, and against fresh steps
    for (std::size_t points : {std::size_t(2), n}) {
        std::uniform_real_distribution<nk_f64_t> along(-8, 8);
        nk::vector<nk_f64_t> steps = make_vector<nk_f64_t>(points), fresh_steps = make_vector<nk_f64_t>(points);
        for (nk_f64_t &step : steps) step = along(generator);
        for (nk_f64_t &step : fresh_steps) step = along(generator);
        auto const line = [&](nk_f64_t const *direction, nk_f64_t offset, nk::vector<nk_f64_t> const &line_steps) {
            auto frame = make_vector<scalar_t>(points * 3);
            nk::matrix_span<scalar_t> xyz {frame.values_data(), points, 3};
            for (std::size_t i = 0; i != points; ++i)
                for (std::size_t axis = 0; axis != 3; ++axis)
                    xyz[i, axis] = narrow<scalar_t>(offset + line_steps[i] * direction[axis]);
            return frame;
        };
        nk_f64_t const first[3] = {0.48, 0.6, 0.64}, second[3] = {0, 0.6, 0.8};
        nk::vector<scalar_t> row_lines[1], column_lines[2];
        row_lines[0] = line(first, 0, steps);
        column_lines[0] = line(second, 64, steps), column_lines[1] = line(second, 3, fresh_steps);
        auto const rows = pack_clouds(row_lines, pack_size, pack, stats);
        auto const columns = pack_clouds(column_lines, pack_size, pack, stats);
        if (stats.expect_status(run_rmsds_packed(kernel, rows, columns, results)))
            for (std::size_t column = 0; column != columns.size(); ++column)
                expect_rmsd_pair(stats, row_lines[0], column_lines[column], results[column]);
    }

    // Lines in f64's top binade, symmetric and lopsided, score zero against themselves, with the
    // largest coordinate standing in for the spread their squares overflow
    if constexpr (scalar_t::max_exponent() >= f64_t::max_exponent()) {
        nk_f64_t const lines[2][3] = {{-0x1p1023, 0x1p1023, 0}, {-0x1.cp1023, 0x1.cp1023, 0x1.cp1023}};
        for (std::size_t index = 0; index != 2; ++index) {
            std::size_t const points = index ? 3 : 2;
            nk::vector<scalar_t> frames[1] = {make_vector<scalar_t>(points * 3)};
            for (std::size_t i = 0; i != points * 3; ++i)
                frames[0][i] = narrow<scalar_t>(i % 3 ? 0 : lines[index][i / 3]);
            auto const packs = pack_clouds(frames, pack_size, pack, stats);
            nk_f64_t const largest = std::fabs(lines[index][1]);
            if (stats.expect_status(run_rmsds_packed(kernel, packs, packs, results)))
                stats.accumulate_bounded(distance_t::from_raw(results[0]), 0,
                                         rmsd_error_bound<scalar_t>(points, 0, largest, largest));
        }
    }

    deadline_t const deadline = test_run.settings.deadline();
    std::vector<shapes_packed_case_t> const cases = shapes_packed_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        shapes_packed_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_rmsds_packed_case<scalar_t>(stats, pack_size, pack, kernel, generator, test_case);
    }
    return stats;
}

/** A cloud whose spreads tie, which @c test_shapes_ties copies. */
enum class shapes_tie_t {

    /** A regular tetrahedron, tying all three spreads. */
    tetrahedron_k,

    /** Methane, a carbon amid the tetrahedron of its hydrogens 1.09 away. */
    methane_k,

    /** The corners of a cube, tying all three spreads. */
    cube_k,

    /** Benzene's carbons and hydrogens, tying the plane of the ring. */
    benzene_k,

    /** Random points whitened to a tied sphere. */
    sphere_k,

    /** Random points whitened to a tied plane over a third axis half as long. */
    plane_k,
};

inline std::string_view format_as(shapes_tie_t cloud) noexcept {
    constexpr std::string_view names[] = {"tetrahedron", "methane", "cube", "benzene", "sphere", "plane"};
    return names[static_cast<std::size_t>(cloud)];
}

/** One @c test_shapes_ties case: a turned, moved and noisy copy of a tied cloud. */
struct shapes_ties_case_t {

    /** The tied cloud the case copies. */
    shapes_tie_t cloud;
};

/** The row a failed ties case prints, like "benzene". */
inline std::string format_as(shapes_ties_case_t const &test_case) { return fmt::format("{}", test_case.cloud); }

/** The tied molecules and the cube, then whitened clouds but for types whose rounding leaves their
 *  weakest harmonics within reach of the tolerance. */
template <typename scalar_type_>
std::vector<shapes_ties_case_t> shapes_ties_cases() {
    std::vector<shapes_ties_case_t> cases {{shapes_tie_t::tetrahedron_k},
                                           {shapes_tie_t::methane_k},
                                           {shapes_tie_t::cube_k},
                                           {shapes_tie_t::benzene_k}};
    if constexpr (scalar_type_::mantissa_bits() >= f32_t::mantissa_bits())
        cases.push_back({shapes_tie_t::sphere_k}), cases.push_back({shapes_tie_t::plane_k});
    return cases;
}

/** One @c test_shapes_ties case: the copy scores within its displacement of the cloud under the
 *  best flip, which a frame turned within a tied plane misses by a share of the radius, and its
 *  RMSD stays within @ref rmsd_error_bound . */
template <typename scalar_type_>
void check_shapes_ties_case(error_stats_t &stats, typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                            typename scalar_type_::shapes_pack_kernel_t pack,
                            typename scalar_type_::rmsds_packed_kernel_t rmsds, split_mix_generator_t &generator,
                            shapes_ties_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_t>;
    nk_f64_t const roundoff = half_ulp<distance_t>(1.0);

    std::vector<nk_f64_t> coordinates;
    nk_f64_t const methane = 1.09 / std::sqrt(3.0);
    switch (test_case.cloud) {
    case shapes_tie_t::tetrahedron_k: coordinates = {1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1}; break;
    case shapes_tie_t::methane_k:
        coordinates = {0,        0,        0,       methane,  methane,  methane,  methane, -methane,
                       -methane, -methane, methane, -methane, -methane, -methane, methane};
        break;
    case shapes_tie_t::cube_k:
        coordinates = {-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1};
        break;
    case shapes_tie_t::benzene_k:
        for (std::size_t atom = 0; atom != 6; ++atom)
            for (nk_f64_t radius : {1.39, 2.48}) {
                nk_f64_t const angle = atom * std::acos(-1.0) / 3;
                coordinates.insert(coordinates.end(), {radius * std::cos(angle), radius * std::sin(angle), 0});
            }
        break;
    case shapes_tie_t::sphere_k:
    case shapes_tie_t::plane_k: {
        // Centered columns orthonormalized and scaled back to unit spread make the covariance 𝐼 / 3
        std::size_t const points = test_run.settings.shape_points;
        std::normal_distribution<nk_f64_t> normal(0, 1);
        auto values = make_vector<nk_f64_t>(points * 3);
        for (nk_f64_t &value : values) value = normal(generator);
        nk::matrix_span<nk_f64_t> columns {values.values_data(), 3, points};
        for (std::size_t axis = 0; axis != 3; ++axis) {
            nk_f64_t *column = columns.row(axis).data();
            nk_f64_t mean = std::accumulate(column, column + points, 0.0) / points;
            for (std::size_t i = 0; i != points; ++i) column[i] -= mean;
            for (std::size_t previous = 0; previous != axis; ++previous) {
                nk_f64_t const *other = columns.row(previous).data();
                nk_f64_t const overlap = std::inner_product(column, column + points, other, 0.0);
                for (std::size_t i = 0; i != points; ++i) column[i] -= overlap * other[i];
            }
            nk_f64_t const length = std::sqrt(std::inner_product(column, column + points, column, 0.0));
            for (std::size_t i = 0; i != points; ++i) column[i] *= std::sqrt(points / 3.0) / length;
        }
        nk_f64_t const last_axis_stretch = test_case.cloud == shapes_tie_t::plane_k ? 0.5 : 1.0;
        coordinates.resize(points * 3);
        nk::matrix_span<nk_f64_t> xyz {coordinates.data(), points, 3};
        for (std::size_t i = 0; i != points; ++i)
            for (std::size_t axis = 0; axis != 3; ++axis)
                xyz[i, axis] = columns[axis, i] * (axis == 2 ? last_axis_stretch : 1.0);
        break;
    }
    }
    std::size_t const points = coordinates.size() / 3;
    auto cloud = make_vector<scalar_t>(coordinates.size());
    for (std::size_t i = 0; i != coordinates.size(); ++i) cloud[i] = narrow<scalar_t>(coordinates[i]);

    // A pack's points, as its public centroid, frame 𝑄 and scale place the raw cloud
    auto const packed_points = [](shapes_cloud_t packed, nk::vector<scalar_t> const &raw) {
        distance_t centroid[3], frame[4], scale;
        std::vector<nk_f64_t> placed(raw.size_values(), std::numeric_limits<nk_f64_t>::quiet_NaN());
        if (nk::failed(shapes_packed_poses<scalar_t>(packed, nullptr, centroid, frame, &scale, nullptr, nullptr)))
            return placed;
        nk::f64_t quaternion[4], rotation[9];
        for (std::size_t i = 0; i != 4; ++i) quaternion[i] = nk::f64_t(to_double(frame[i]));
        quaternion_to_mat3x3_(quaternion, rotation);
        nk::matrix_view<scalar_t> const input {raw.values_data(), placed.size() / 3, 3};
        nk::matrix_view<nk::f64_t> const transform {rotation, 3, 3};
        nk::matrix_span<nk_f64_t> output {placed.data(), placed.size() / 3, 3};
        for (std::size_t i = 0; i != placed.size() / 3; ++i)
            for (std::size_t row = 0; row != 3; ++row) {
                nk_f64_t sum = 0;
                for (std::size_t axis = 0; axis != 3; ++axis)
                    sum += to_double(transform[row, axis]) * (to_double(input[i, axis]) - to_double(centroid[axis]));
                output[i, row] = sum / to_double(scale);
            }
        return placed;
    };
    // The larger of the Chamfer and Hausdorff distances between two packs, least over the 8 flips
    auto const flip_distance = [&](shapes_cloud_t a_packed, nk::vector<scalar_t> const &a_cloud,
                                   shapes_cloud_t b_packed, nk::vector<scalar_t> const &b_cloud) {
        std::vector<nk_f64_t> const a_points = packed_points(a_packed, a_cloud);
        std::vector<nk_f64_t> const b_points = packed_points(b_packed, b_cloud);
        nk_f64_t least = std::numeric_limits<nk_f64_t>::infinity();
        for (unsigned flip = 0; flip != 8; ++flip) {
            std::vector<nk_f64_t> flipped = b_points;
            for (std::size_t i = 0; i != flipped.size(); ++i) flipped[i] *= (flip >> (i % 3)) & 1 ? -1 : 1;
            nk_f64_t sum = 0, maximum = 0;
            for (std::vector<nk_f64_t> const *outer : {&a_points, &std::as_const(flipped)}) {
                std::vector<nk_f64_t> const &inner = outer == &a_points ? flipped : a_points;
                nk::matrix_view<nk_f64_t> const from {outer->data(), points, 3}, to {inner.data(), points, 3};
                for (std::size_t i = 0; i != points; ++i) {
                    nk_f64_t nearest = std::numeric_limits<nk_f64_t>::infinity();
                    for (std::size_t j = 0; j != points; ++j) {
                        nk_f64_t squared = 0;
                        for (std::size_t axis = 0; axis != 3; ++axis) {
                            nk_f64_t const difference = from[i, axis] - to[j, axis];
                            squared += difference * difference;
                        }
                        nearest = nk::min_of(nearest, squared);
                    }
                    sum += std::sqrt(nearest), maximum = nk::max_of(maximum, std::sqrt(nearest));
                }
            }
            least = nk::min_of(least, nk::max_of(sum / (2 * points), maximum));
        }
        return least;
    };

    nk::vector<scalar_t> originals[1], copies[1];
    std::vector<std::size_t> order(points);
    std::iota(order.begin(), order.end(), 0);
    mapped_cloud(
        cloud, order, [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {x, y, z}; },
        originals[0]);
    moved_cloud(generator, cloud, 1, 3, 1e-8, copies[0]);
    auto const original_packs = pack_clouds(originals, pack_size, pack, stats);
    auto const copy_packs = pack_clouds(copies, pack_size, pack, stats);
    if (!original_packs.size() || !copy_packs.size()) return;
    nk_f64_t const radius = largest_coordinate(cloud_xyz(cloud)) * std::sqrt(3.0);
    nk_f64_t const largest_input = largest_coordinate(cloud_xyz(copies[0]));
    // The copy's noise and input rounding, then each side's packing, a few times over for the
    // harmonics that turn the tied plane
    nk_f64_t const displacement = std::sqrt(3.0) *
                                      (1e-8 + half_ulp<scalar_t>(largest_input) + 2 * half_ulp<scalar_t>(radius)) +
                                  64 * roundoff * (radius + largest_input);
    stats.expect_true(flip_distance(original_packs[0], originals[0], copy_packs[0], copies[0]) <= 64 * displacement,
                      "a copy of a tied cloud packs into another frame");
    raw_distance_t result;
    if (!stats.expect_status(shapes_verb(rmsds, original_packs, copy_packs, &result, sizeof(result), nullptr))) return;
    distance_reference_<reference_t> const expected = rmsd_reference(cloud_xyz(originals[0]), cloud_xyz(copies[0]));
    stats.accumulate_bounded(distance_t::from_raw(result), expected.distance, expected.bound);
}

/**
 *  @brief Checks that a copy of a cloud with tied eigenvalues packs into its frame up to 8 flips.
 *
 *  A tetrahedron, methane and a cube tie all three eigenvalues and benzene ties a plane. Random
 *  clouds whitened to a tied sphere or plane join them but for @c f16, whose rounding leaves their
 *  weakest harmonics within reach of the tolerance. Each of @c shapes_ties_cases runs through
 *  @c check_shapes_ties_case.
 */
template <typename scalar_type_>
error_stats_t test_shapes_ties(typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                               typename scalar_type_::shapes_pack_kernel_t pack,
                               typename scalar_type_::rmsds_packed_kernel_t rmsds) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<shapes_ties_case_t> const cases = shapes_ties_cases<scalar_type_>();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        shapes_ties_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_shapes_ties_case<scalar_type_>(stats, pack_size, pack, rmsds, generator, test_case);
    }
    return stats;
}

void run_shapes_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("nk_hausdorffs_packed_f64_serial", test_hausdorffs_packed<f64_t>, serial,
                    nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial, nk_shapes_pack_normalized_f64_serial,
                    nk_hausdorffs_packed_f64_serial);
    run_kernel_case("nk_hausdorffs_packed_f32_serial", test_hausdorffs_packed<f32_t>, serial,
                    nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial, nk_shapes_pack_normalized_f32_serial,
                    nk_hausdorffs_packed_f32_serial);
    run_kernel_case("nk_hausdorffs_packed_f16_serial", test_hausdorffs_packed<f16_t>, serial,
                    nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial, nk_shapes_pack_normalized_f16_serial,
                    nk_hausdorffs_packed_f16_serial);
    run_kernel_case("nk_chamfers_packed_f64_serial", test_chamfers_packed<f64_t>, serial,
                    nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial, nk_shapes_pack_normalized_f64_serial,
                    nk_chamfers_packed_workspace_f64_serial, nk_chamfers_packed_f64_serial);
    run_kernel_case("nk_chamfers_packed_f32_serial", test_chamfers_packed<f32_t>, serial,
                    nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial, nk_shapes_pack_normalized_f32_serial,
                    nk_chamfers_packed_workspace_f32_serial, nk_chamfers_packed_f32_serial);
    run_kernel_case("nk_chamfers_packed_f16_serial", test_chamfers_packed<f16_t>, serial,
                    nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial, nk_shapes_pack_normalized_f16_serial,
                    nk_chamfers_packed_workspace_f16_serial, nk_chamfers_packed_f16_serial);
    run_kernel_case("nk_wassersteinprocrustes_packed_f64_serial",
                    test_shapes_packed_workspace<f64_t, wassersteinprocrustes_k>, serial,
                    nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial, nk_shapes_pack_normalized_f64_serial,
                    nk_wassersteinprocrustes_packed_workspace_f64_serial, nk_wassersteinprocrustes_packed_f64_serial);
    run_kernel_case("nk_wassersteinprocrustes_packed_f32_serial",
                    test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, serial,
                    nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial, nk_shapes_pack_normalized_f32_serial,
                    nk_wassersteinprocrustes_packed_workspace_f32_serial, nk_wassersteinprocrustes_packed_f32_serial);
    run_kernel_case("nk_wassersteinprocrustes_packed_f16_serial",
                    test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, serial,
                    nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial, nk_shapes_pack_normalized_f16_serial,
                    nk_wassersteinprocrustes_packed_workspace_f16_serial, nk_wassersteinprocrustes_packed_f16_serial);
    run_kernel_case("test_shapes_kabsch<f64_t>(nk_wassersteinprocrustes_packed_f64_serial)", test_shapes_kabsch<f64_t>,
                    serial, nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial,
                    nk_wassersteinprocrustes_packed_workspace_f64_serial, nk_wassersteinprocrustes_packed_f64_serial);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_serial)", test_shapes_kabsch<f32_t>,
                    serial, nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial,
                    nk_wassersteinprocrustes_packed_workspace_f32_serial, nk_wassersteinprocrustes_packed_f32_serial);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_serial)", test_shapes_kabsch<f16_t>,
                    serial, nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial,
                    nk_wassersteinprocrustes_packed_workspace_f16_serial, nk_wassersteinprocrustes_packed_f16_serial);
    run_kernel_case("nk_gromovwassersteins_packed_f64_serial",
                    test_shapes_packed_workspace<f64_t, gromovwassersteins_k>, serial, nk_shapes_pack_size_f64_serial,
                    nk_shapes_pack_f64_serial, nk_shapes_pack_normalized_f64_serial,
                    nk_gromovwassersteins_packed_workspace_f64_serial, nk_gromovwassersteins_packed_f64_serial);
    run_kernel_case("nk_gromovwassersteins_packed_f32_serial",
                    test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, serial, nk_shapes_pack_size_f32_serial,
                    nk_shapes_pack_f32_serial, nk_shapes_pack_normalized_f32_serial,
                    nk_gromovwassersteins_packed_workspace_f32_serial, nk_gromovwassersteins_packed_f32_serial);
    run_kernel_case("nk_gromovwassersteins_packed_f16_serial",
                    test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, serial, nk_shapes_pack_size_f16_serial,
                    nk_shapes_pack_f16_serial, nk_shapes_pack_normalized_f16_serial,
                    nk_gromovwassersteins_packed_workspace_f16_serial, nk_gromovwassersteins_packed_f16_serial);
    run_kernel_case("test_shapes_ties<f64_t>(nk_shapes_pack_f64_serial)", test_shapes_ties<f64_t>, serial,
                    nk_shapes_pack_size_f64_serial, nk_shapes_pack_f64_serial, nk_rmsds_packed_f64_serial);
    run_kernel_case("test_shapes_ties<f32_t>(nk_shapes_pack_f32_serial)", test_shapes_ties<f32_t>, serial,
                    nk_shapes_pack_size_f32_serial, nk_shapes_pack_f32_serial, nk_rmsds_packed_f32_serial);
    run_kernel_case("test_shapes_ties<f16_t>(nk_shapes_pack_f16_serial)", test_shapes_ties<f16_t>, serial,
                    nk_shapes_pack_size_f16_serial, nk_shapes_pack_f16_serial, nk_rmsds_packed_f16_serial);
    run_kernel_case("nk_rmsds_packed_f64_serial", test_rmsds_packed<f64_t>, serial, nk_shapes_pack_size_f64_serial,
                    nk_shapes_pack_f64_serial, nk_rmsds_packed_f64_serial);
    run_kernel_case("nk_rmsds_packed_f32_serial", test_rmsds_packed<f32_t>, serial, nk_shapes_pack_size_f32_serial,
                    nk_shapes_pack_f32_serial, nk_rmsds_packed_f32_serial);
    run_kernel_case("nk_rmsds_packed_f16_serial", test_rmsds_packed<f16_t>, serial, nk_shapes_pack_size_f16_serial,
                    nk_shapes_pack_f16_serial, nk_rmsds_packed_f16_serial);

    run_kernel_case("nk_rmsds_packed_f64_best", test_rmsds_packed<f64_t>, serial,
                    cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_rmsds_packed_f64_best>);
    run_kernel_case("nk_rmsds_packed_f32_best", test_rmsds_packed<f32_t>, serial,
                    cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_rmsds_packed_f32_best>);
    run_kernel_case("nk_rmsds_packed_f16_best", test_rmsds_packed<f16_t>, serial,
                    cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_rmsds_packed_f16_best>);
    run_kernel_case("nk_hausdorffs_packed_f64_best", test_hausdorffs_packed<f64_t>, serial,
                    cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_shapes_pack_normalized_f64_best>, cpu_best<nk_hausdorffs_packed_f64_best>);
    run_kernel_case("nk_hausdorffs_packed_f32_best", test_hausdorffs_packed<f32_t>, serial,
                    cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_shapes_pack_normalized_f32_best>, cpu_best<nk_hausdorffs_packed_f32_best>);
    run_kernel_case("nk_hausdorffs_packed_f16_best", test_hausdorffs_packed<f16_t>, serial,
                    cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_shapes_pack_normalized_f16_best>, cpu_best<nk_hausdorffs_packed_f16_best>);
    run_kernel_case("nk_chamfers_packed_f64_best", test_chamfers_packed<f64_t>, serial,
                    cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_shapes_pack_normalized_f64_best>, cpu_best<nk_chamfers_packed_workspace_f64_best>,
                    cpu_best<nk_chamfers_packed_f64_best>);
    run_kernel_case("nk_chamfers_packed_f32_best", test_chamfers_packed<f32_t>, serial,
                    cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_shapes_pack_normalized_f32_best>, cpu_best<nk_chamfers_packed_workspace_f32_best>,
                    cpu_best<nk_chamfers_packed_f32_best>);
    run_kernel_case("nk_chamfers_packed_f16_best", test_chamfers_packed<f16_t>, serial,
                    cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_shapes_pack_normalized_f16_best>, cpu_best<nk_chamfers_packed_workspace_f16_best>,
                    cpu_best<nk_chamfers_packed_f16_best>);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f64_best", test_shapes_packed_workspace<f64_t, wassersteinprocrustes_k>,
        serial, cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
        cpu_best<nk_shapes_pack_normalized_f64_best>, cpu_best<nk_wassersteinprocrustes_packed_workspace_f64_best>,
        cpu_best<nk_wassersteinprocrustes_packed_f64_best>);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f32_best", test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>,
        serial, cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
        cpu_best<nk_shapes_pack_normalized_f32_best>, cpu_best<nk_wassersteinprocrustes_packed_workspace_f32_best>,
        cpu_best<nk_wassersteinprocrustes_packed_f32_best>);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f16_best", test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>,
        serial, cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
        cpu_best<nk_shapes_pack_normalized_f16_best>, cpu_best<nk_wassersteinprocrustes_packed_workspace_f16_best>,
        cpu_best<nk_wassersteinprocrustes_packed_f16_best>);
    run_kernel_case("test_shapes_kabsch<f64_t>(cpu_best<nk_wassersteinprocrustes_packed_f64_best>)",
                    test_shapes_kabsch<f64_t>, serial, cpu_best<nk_shapes_pack_size_f64_best>,
                    cpu_best<nk_shapes_pack_f64_best>, cpu_best<nk_wassersteinprocrustes_packed_workspace_f64_best>,
                    cpu_best<nk_wassersteinprocrustes_packed_f64_best>);
    run_kernel_case("test_shapes_kabsch<f32_t>(cpu_best<nk_wassersteinprocrustes_packed_f32_best>)",
                    test_shapes_kabsch<f32_t>, serial, cpu_best<nk_shapes_pack_size_f32_best>,
                    cpu_best<nk_shapes_pack_f32_best>, cpu_best<nk_wassersteinprocrustes_packed_workspace_f32_best>,
                    cpu_best<nk_wassersteinprocrustes_packed_f32_best>);
    run_kernel_case("test_shapes_kabsch<f16_t>(cpu_best<nk_wassersteinprocrustes_packed_f16_best>)",
                    test_shapes_kabsch<f16_t>, serial, cpu_best<nk_shapes_pack_size_f16_best>,
                    cpu_best<nk_shapes_pack_f16_best>, cpu_best<nk_wassersteinprocrustes_packed_workspace_f16_best>,
                    cpu_best<nk_wassersteinprocrustes_packed_f16_best>);
    run_kernel_case("nk_gromovwassersteins_packed_f64_best", test_shapes_packed_workspace<f64_t, gromovwassersteins_k>,
                    serial, cpu_best<nk_shapes_pack_size_f64_best>, cpu_best<nk_shapes_pack_f64_best>,
                    cpu_best<nk_shapes_pack_normalized_f64_best>,
                    cpu_best<nk_gromovwassersteins_packed_workspace_f64_best>,
                    cpu_best<nk_gromovwassersteins_packed_f64_best>);
    run_kernel_case("nk_gromovwassersteins_packed_f32_best", test_shapes_packed_workspace<f32_t, gromovwassersteins_k>,
                    serial, cpu_best<nk_shapes_pack_size_f32_best>, cpu_best<nk_shapes_pack_f32_best>,
                    cpu_best<nk_shapes_pack_normalized_f32_best>,
                    cpu_best<nk_gromovwassersteins_packed_workspace_f32_best>,
                    cpu_best<nk_gromovwassersteins_packed_f32_best>);
    run_kernel_case("nk_gromovwassersteins_packed_f16_best", test_shapes_packed_workspace<f16_t, gromovwassersteins_k>,
                    serial, cpu_best<nk_shapes_pack_size_f16_best>, cpu_best<nk_shapes_pack_f16_best>,
                    cpu_best<nk_shapes_pack_normalized_f16_best>,
                    cpu_best<nk_gromovwassersteins_packed_workspace_f16_best>,
                    cpu_best<nk_gromovwassersteins_packed_f16_best>);

#if NUMKONG_TARGET_NEON
    auto const neon = nk_cap_neon_k;
    run_kernel_case("nk_rmsds_packed_f64_neon", test_rmsds_packed<f64_t>, neon, nk_shapes_pack_size_f64_neon,
                    nk_shapes_pack_f64_neon, nk_rmsds_packed_f64_neon);
    run_kernel_case("nk_rmsds_packed_f32_neon", test_rmsds_packed<f32_t>, neon, nk_shapes_pack_size_f32_neon,
                    nk_shapes_pack_f32_neon, nk_rmsds_packed_f32_neon);
    run_kernel_case("nk_rmsds_packed_f16_neon", test_rmsds_packed<f16_t>, neon, nk_shapes_pack_size_f16_neon,
                    nk_shapes_pack_f16_neon, nk_rmsds_packed_f16_neon);
    run_kernel_case("nk_hausdorffs_packed_f32_neon", test_hausdorffs_packed<f32_t>, neon, nk_shapes_pack_size_f32_neon,
                    nk_shapes_pack_f32_neon, nk_shapes_pack_normalized_f32_neon, nk_hausdorffs_packed_f32_neon);
    run_kernel_case("nk_hausdorffs_packed_f16_neon", test_hausdorffs_packed<f16_t>, neon, nk_shapes_pack_size_f16_neon,
                    nk_shapes_pack_f16_neon, nk_shapes_pack_normalized_f16_neon, nk_hausdorffs_packed_f16_neon);
    run_kernel_case("nk_chamfers_packed_f32_neon", test_chamfers_packed<f32_t>, neon, nk_shapes_pack_size_f32_neon,
                    nk_shapes_pack_f32_neon, nk_shapes_pack_normalized_f32_neon, nk_chamfers_packed_workspace_f32_neon,
                    nk_chamfers_packed_f32_neon);
    run_kernel_case("nk_chamfers_packed_f16_neon", test_chamfers_packed<f16_t>, neon, nk_shapes_pack_size_f16_neon,
                    nk_shapes_pack_f16_neon, nk_shapes_pack_normalized_f16_neon, nk_chamfers_packed_workspace_f16_neon,
                    nk_chamfers_packed_f16_neon);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f32_neon)",
        test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, neon, nk_shapes_pack_size_f32_neon,
        nk_shapes_pack_f32_neon, nk_shapes_pack_normalized_f32_neon, nk_wassersteinprocrustes_packed_workspace_f32_neon,
        nk_wassersteinprocrustes_packed_f32_neon);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f16_neon)",
        test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, neon, nk_shapes_pack_size_f16_neon,
        nk_shapes_pack_f16_neon, nk_shapes_pack_normalized_f16_neon, nk_wassersteinprocrustes_packed_workspace_f16_neon,
        nk_wassersteinprocrustes_packed_f16_neon);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_neon)", test_shapes_kabsch<f32_t>,
                    neon, nk_shapes_pack_size_f32_neon, nk_shapes_pack_f32_neon,
                    nk_wassersteinprocrustes_packed_workspace_f32_neon, nk_wassersteinprocrustes_packed_f32_neon);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_neon)", test_shapes_kabsch<f16_t>,
                    neon, nk_shapes_pack_size_f16_neon, nk_shapes_pack_f16_neon,
                    nk_wassersteinprocrustes_packed_workspace_f16_neon, nk_wassersteinprocrustes_packed_f16_neon);
    run_kernel_case("test_shapes_packed_workspace<f32_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f32_neon)",
                    test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, neon, nk_shapes_pack_size_f32_neon,
                    nk_shapes_pack_f32_neon, nk_shapes_pack_normalized_f32_neon,
                    nk_gromovwassersteins_packed_workspace_f32_neon, nk_gromovwassersteins_packed_f32_neon);
    run_kernel_case("test_shapes_packed_workspace<f16_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f16_neon)",
                    test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, neon, nk_shapes_pack_size_f16_neon,
                    nk_shapes_pack_f16_neon, nk_shapes_pack_normalized_f16_neon,
                    nk_gromovwassersteins_packed_workspace_f16_neon, nk_gromovwassersteins_packed_f16_neon);
#endif

#if NUMKONG_TARGET_NEONFHM
    auto const neonfhm = nk_cap_neonfhm_k;
    run_kernel_case("nk_rmsds_packed_f16_neonfhm", test_rmsds_packed<f16_t>, neonfhm, dispatched_pack_size<f16_t>,
                    dispatched_pack<f16_t>, nk_rmsds_packed_f16_neonfhm);
    run_kernel_case("nk_hausdorffs_packed_f16_neonfhm", test_hausdorffs_packed<f16_t>, neonfhm,
                    dispatched_pack_size<f16_t>, dispatched_pack<f16_t>, dispatched_pack_normalized<f16_t>,
                    nk_hausdorffs_packed_f16_neonfhm);
    run_kernel_case("nk_chamfers_packed_f16_neonfhm", test_chamfers_packed<f16_t>, neonfhm, dispatched_pack_size<f16_t>,
                    dispatched_pack<f16_t>, dispatched_pack_normalized<f16_t>, nk_chamfers_packed_workspace_f16_neonfhm,
                    nk_chamfers_packed_f16_neonfhm);
#endif

#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("nk_rmsds_packed_f64_haswell", test_rmsds_packed<f64_t>, haswell, nk_shapes_pack_size_f64_haswell,
                    nk_shapes_pack_f64_haswell, nk_rmsds_packed_f64_haswell);
    run_kernel_case("nk_rmsds_packed_f32_haswell", test_rmsds_packed<f32_t>, haswell, nk_shapes_pack_size_f32_haswell,
                    nk_shapes_pack_f32_haswell, nk_rmsds_packed_f32_haswell);
    run_kernel_case("nk_rmsds_packed_f16_haswell", test_rmsds_packed<f16_t>, haswell, nk_shapes_pack_size_f16_haswell,
                    nk_shapes_pack_f16_haswell, nk_rmsds_packed_f16_haswell);
    run_kernel_case("nk_hausdorffs_packed_f32_haswell", test_hausdorffs_packed<f32_t>, haswell,
                    nk_shapes_pack_size_f32_haswell, nk_shapes_pack_f32_haswell, nk_shapes_pack_normalized_f32_haswell,
                    nk_hausdorffs_packed_f32_haswell);
    run_kernel_case("nk_hausdorffs_packed_f16_haswell", test_hausdorffs_packed<f16_t>, haswell,
                    nk_shapes_pack_size_f16_haswell, nk_shapes_pack_f16_haswell, nk_shapes_pack_normalized_f16_haswell,
                    nk_hausdorffs_packed_f16_haswell);
    run_kernel_case("nk_chamfers_packed_f32_haswell", test_chamfers_packed<f32_t>, haswell,
                    nk_shapes_pack_size_f32_haswell, nk_shapes_pack_f32_haswell, nk_shapes_pack_normalized_f32_haswell,
                    nk_chamfers_packed_workspace_f32_haswell, nk_chamfers_packed_f32_haswell);
    run_kernel_case("nk_chamfers_packed_f16_haswell", test_chamfers_packed<f16_t>, haswell,
                    nk_shapes_pack_size_f16_haswell, nk_shapes_pack_f16_haswell, nk_shapes_pack_normalized_f16_haswell,
                    nk_chamfers_packed_workspace_f16_haswell, nk_chamfers_packed_f16_haswell);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f32_haswell)",
        test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, haswell, nk_shapes_pack_size_f32_haswell,
        nk_shapes_pack_f32_haswell, nk_shapes_pack_normalized_f32_haswell,
        nk_wassersteinprocrustes_packed_workspace_f32_haswell, nk_wassersteinprocrustes_packed_f32_haswell);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f16_haswell)",
        test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, haswell, nk_shapes_pack_size_f16_haswell,
        nk_shapes_pack_f16_haswell, nk_shapes_pack_normalized_f16_haswell,
        nk_wassersteinprocrustes_packed_workspace_f16_haswell, nk_wassersteinprocrustes_packed_f16_haswell);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_haswell)", test_shapes_kabsch<f32_t>,
                    haswell, nk_shapes_pack_size_f32_haswell, nk_shapes_pack_f32_haswell,
                    nk_wassersteinprocrustes_packed_workspace_f32_haswell, nk_wassersteinprocrustes_packed_f32_haswell);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_haswell)", test_shapes_kabsch<f16_t>,
                    haswell, nk_shapes_pack_size_f16_haswell, nk_shapes_pack_f16_haswell,
                    nk_wassersteinprocrustes_packed_workspace_f16_haswell, nk_wassersteinprocrustes_packed_f16_haswell);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f32_haswell)",
        test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, haswell, nk_shapes_pack_size_f32_haswell,
        nk_shapes_pack_f32_haswell, nk_shapes_pack_normalized_f32_haswell,
        nk_gromovwassersteins_packed_workspace_f32_haswell, nk_gromovwassersteins_packed_f32_haswell);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f16_haswell)",
        test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, haswell, nk_shapes_pack_size_f16_haswell,
        nk_shapes_pack_f16_haswell, nk_shapes_pack_normalized_f16_haswell,
        nk_gromovwassersteins_packed_workspace_f16_haswell, nk_gromovwassersteins_packed_f16_haswell);
#endif

#if NUMKONG_TARGET_SKYLAKE
    auto const skylake = nk_cap_skylake_k;
    run_kernel_case("nk_rmsds_packed_f64_skylake", test_rmsds_packed<f64_t>, skylake, nk_shapes_pack_size_f64_skylake,
                    nk_shapes_pack_f64_skylake, nk_rmsds_packed_f64_skylake);
    run_kernel_case("nk_rmsds_packed_f32_skylake", test_rmsds_packed<f32_t>, skylake, nk_shapes_pack_size_f32_skylake,
                    nk_shapes_pack_f32_skylake, nk_rmsds_packed_f32_skylake);
    run_kernel_case("nk_rmsds_packed_f16_skylake", test_rmsds_packed<f16_t>, skylake, nk_shapes_pack_size_f16_skylake,
                    nk_shapes_pack_f16_skylake, nk_rmsds_packed_f16_skylake);
    run_kernel_case("nk_hausdorffs_packed_f64_skylake", test_hausdorffs_packed<f64_t>, skylake,
                    nk_shapes_pack_size_f64_skylake, nk_shapes_pack_f64_skylake, nk_shapes_pack_normalized_f64_skylake,
                    nk_hausdorffs_packed_f64_skylake);
    run_kernel_case("nk_hausdorffs_packed_f32_skylake", test_hausdorffs_packed<f32_t>, skylake,
                    nk_shapes_pack_size_f32_skylake, nk_shapes_pack_f32_skylake, nk_shapes_pack_normalized_f32_skylake,
                    nk_hausdorffs_packed_f32_skylake);
    run_kernel_case("nk_hausdorffs_packed_f16_skylake", test_hausdorffs_packed<f16_t>, skylake,
                    nk_shapes_pack_size_f16_skylake, nk_shapes_pack_f16_skylake, nk_shapes_pack_normalized_f16_skylake,
                    nk_hausdorffs_packed_f16_skylake);
    run_kernel_case("nk_chamfers_packed_f64_skylake", test_chamfers_packed<f64_t>, skylake,
                    nk_shapes_pack_size_f64_skylake, nk_shapes_pack_f64_skylake, nk_shapes_pack_normalized_f64_skylake,
                    nk_chamfers_packed_workspace_f64_skylake, nk_chamfers_packed_f64_skylake);
    run_kernel_case("nk_chamfers_packed_f32_skylake", test_chamfers_packed<f32_t>, skylake,
                    nk_shapes_pack_size_f32_skylake, nk_shapes_pack_f32_skylake, nk_shapes_pack_normalized_f32_skylake,
                    nk_chamfers_packed_workspace_f32_skylake, nk_chamfers_packed_f32_skylake);
    run_kernel_case("nk_chamfers_packed_f16_skylake", test_chamfers_packed<f16_t>, skylake,
                    nk_shapes_pack_size_f16_skylake, nk_shapes_pack_f16_skylake, nk_shapes_pack_normalized_f16_skylake,
                    nk_chamfers_packed_workspace_f16_skylake, nk_chamfers_packed_f16_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f64_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f64_skylake)",
        test_shapes_packed_workspace<f64_t, wassersteinprocrustes_k>, skylake, nk_shapes_pack_size_f64_skylake,
        nk_shapes_pack_f64_skylake, nk_shapes_pack_normalized_f64_skylake,
        nk_wassersteinprocrustes_packed_workspace_f64_skylake, nk_wassersteinprocrustes_packed_f64_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f32_skylake)",
        test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, skylake, nk_shapes_pack_size_f32_skylake,
        nk_shapes_pack_f32_skylake, nk_shapes_pack_normalized_f32_skylake,
        nk_wassersteinprocrustes_packed_workspace_f32_skylake, nk_wassersteinprocrustes_packed_f32_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f16_skylake)",
        test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, skylake, nk_shapes_pack_size_f16_skylake,
        nk_shapes_pack_f16_skylake, nk_shapes_pack_normalized_f16_skylake,
        nk_wassersteinprocrustes_packed_workspace_f16_skylake, nk_wassersteinprocrustes_packed_f16_skylake);
    run_kernel_case("test_shapes_kabsch<f64_t>(nk_wassersteinprocrustes_packed_f64_skylake)", test_shapes_kabsch<f64_t>,
                    skylake, nk_shapes_pack_size_f64_skylake, nk_shapes_pack_f64_skylake,
                    nk_wassersteinprocrustes_packed_workspace_f64_skylake, nk_wassersteinprocrustes_packed_f64_skylake);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_skylake)", test_shapes_kabsch<f32_t>,
                    skylake, nk_shapes_pack_size_f32_skylake, nk_shapes_pack_f32_skylake,
                    nk_wassersteinprocrustes_packed_workspace_f32_skylake, nk_wassersteinprocrustes_packed_f32_skylake);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_skylake)", test_shapes_kabsch<f16_t>,
                    skylake, nk_shapes_pack_size_f16_skylake, nk_shapes_pack_f16_skylake,
                    nk_wassersteinprocrustes_packed_workspace_f16_skylake, nk_wassersteinprocrustes_packed_f16_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f64_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f64_skylake)",
        test_shapes_packed_workspace<f64_t, gromovwassersteins_k>, skylake, nk_shapes_pack_size_f64_skylake,
        nk_shapes_pack_f64_skylake, nk_shapes_pack_normalized_f64_skylake,
        nk_gromovwassersteins_packed_workspace_f64_skylake, nk_gromovwassersteins_packed_f64_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f32_skylake)",
        test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, skylake, nk_shapes_pack_size_f32_skylake,
        nk_shapes_pack_f32_skylake, nk_shapes_pack_normalized_f32_skylake,
        nk_gromovwassersteins_packed_workspace_f32_skylake, nk_gromovwassersteins_packed_f32_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f16_skylake)",
        test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, skylake, nk_shapes_pack_size_f16_skylake,
        nk_shapes_pack_f16_skylake, nk_shapes_pack_normalized_f16_skylake,
        nk_gromovwassersteins_packed_workspace_f16_skylake, nk_gromovwassersteins_packed_f16_skylake);
#endif

#if NUMKONG_TARGET_RVV
    auto const rvv = nk_cap_rvv_k;
    run_kernel_case("nk_rmsds_packed_f64_rvv", test_rmsds_packed<f64_t>, rvv, nk_shapes_pack_size_f64_rvv,
                    nk_shapes_pack_f64_rvv, nk_rmsds_packed_f64_rvv);
    run_kernel_case("nk_rmsds_packed_f32_rvv", test_rmsds_packed<f32_t>, rvv, nk_shapes_pack_size_f32_rvv,
                    nk_shapes_pack_f32_rvv, nk_rmsds_packed_f32_rvv);
    run_kernel_case("nk_rmsds_packed_f16_rvv", test_rmsds_packed<f16_t>, rvv, nk_shapes_pack_size_f16_rvv,
                    nk_shapes_pack_f16_rvv, nk_rmsds_packed_f16_rvv);
    run_kernel_case("nk_hausdorffs_packed_f32_rvv", test_hausdorffs_packed<f32_t>, rvv, nk_shapes_pack_size_f32_rvv,
                    nk_shapes_pack_f32_rvv, nk_shapes_pack_normalized_f32_rvv, nk_hausdorffs_packed_f32_rvv);
    run_kernel_case("nk_hausdorffs_packed_f16_rvv", test_hausdorffs_packed<f16_t>, rvv, nk_shapes_pack_size_f16_rvv,
                    nk_shapes_pack_f16_rvv, nk_shapes_pack_normalized_f16_rvv, nk_hausdorffs_packed_f16_rvv);
    run_kernel_case("nk_chamfers_packed_f32_rvv", test_chamfers_packed<f32_t>, rvv, nk_shapes_pack_size_f32_rvv,
                    nk_shapes_pack_f32_rvv, nk_shapes_pack_normalized_f32_rvv, nk_chamfers_packed_workspace_f32_rvv,
                    nk_chamfers_packed_f32_rvv);
    run_kernel_case("nk_chamfers_packed_f16_rvv", test_chamfers_packed<f16_t>, rvv, nk_shapes_pack_size_f16_rvv,
                    nk_shapes_pack_f16_rvv, nk_shapes_pack_normalized_f16_rvv, nk_chamfers_packed_workspace_f16_rvv,
                    nk_chamfers_packed_f16_rvv);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f32_rvv)",
        test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, rvv, nk_shapes_pack_size_f32_rvv,
        nk_shapes_pack_f32_rvv, nk_shapes_pack_normalized_f32_rvv, nk_wassersteinprocrustes_packed_workspace_f32_rvv,
        nk_wassersteinprocrustes_packed_f32_rvv);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f16_rvv)",
        test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, rvv, nk_shapes_pack_size_f16_rvv,
        nk_shapes_pack_f16_rvv, nk_shapes_pack_normalized_f16_rvv, nk_wassersteinprocrustes_packed_workspace_f16_rvv,
        nk_wassersteinprocrustes_packed_f16_rvv);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_rvv)", test_shapes_kabsch<f32_t>,
                    rvv, nk_shapes_pack_size_f32_rvv, nk_shapes_pack_f32_rvv,
                    nk_wassersteinprocrustes_packed_workspace_f32_rvv, nk_wassersteinprocrustes_packed_f32_rvv);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_rvv)", test_shapes_kabsch<f16_t>,
                    rvv, nk_shapes_pack_size_f16_rvv, nk_shapes_pack_f16_rvv,
                    nk_wassersteinprocrustes_packed_workspace_f16_rvv, nk_wassersteinprocrustes_packed_f16_rvv);
    run_kernel_case("test_shapes_packed_workspace<f32_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f32_rvv)",
                    test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, rvv, nk_shapes_pack_size_f32_rvv,
                    nk_shapes_pack_f32_rvv, nk_shapes_pack_normalized_f32_rvv,
                    nk_gromovwassersteins_packed_workspace_f32_rvv, nk_gromovwassersteins_packed_f32_rvv);
    run_kernel_case("test_shapes_packed_workspace<f16_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f16_rvv)",
                    test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, rvv, nk_shapes_pack_size_f16_rvv,
                    nk_shapes_pack_f16_rvv, nk_shapes_pack_normalized_f16_rvv,
                    nk_gromovwassersteins_packed_workspace_f16_rvv, nk_gromovwassersteins_packed_f16_rvv);
#endif

#if NUMKONG_TARGET_V128RELAXED
    auto const v128relaxed = nk_cap_v128relaxed_k;
    run_kernel_case("nk_rmsds_packed_f64_v128relaxed", test_rmsds_packed<f64_t>, v128relaxed,
                    nk_shapes_pack_size_f64_v128relaxed, nk_shapes_pack_f64_v128relaxed,
                    nk_rmsds_packed_f64_v128relaxed);
    run_kernel_case("nk_rmsds_packed_f32_v128relaxed", test_rmsds_packed<f32_t>, v128relaxed,
                    nk_shapes_pack_size_f32_v128relaxed, nk_shapes_pack_f32_v128relaxed,
                    nk_rmsds_packed_f32_v128relaxed);
    run_kernel_case("nk_rmsds_packed_f16_v128relaxed", test_rmsds_packed<f16_t>, v128relaxed,
                    nk_shapes_pack_size_f16_v128relaxed, nk_shapes_pack_f16_v128relaxed,
                    nk_rmsds_packed_f16_v128relaxed);
    run_kernel_case("nk_hausdorffs_packed_f32_v128relaxed", test_hausdorffs_packed<f32_t>, v128relaxed,
                    nk_shapes_pack_size_f32_v128relaxed, nk_shapes_pack_f32_v128relaxed,
                    nk_shapes_pack_normalized_f32_v128relaxed, nk_hausdorffs_packed_f32_v128relaxed);
    run_kernel_case("nk_hausdorffs_packed_f16_v128relaxed", test_hausdorffs_packed<f16_t>, v128relaxed,
                    nk_shapes_pack_size_f16_v128relaxed, nk_shapes_pack_f16_v128relaxed,
                    nk_shapes_pack_normalized_f16_v128relaxed, nk_hausdorffs_packed_f16_v128relaxed);
    run_kernel_case("nk_chamfers_packed_f32_v128relaxed", test_chamfers_packed<f32_t>, v128relaxed,
                    nk_shapes_pack_size_f32_v128relaxed, nk_shapes_pack_f32_v128relaxed,
                    nk_shapes_pack_normalized_f32_v128relaxed, nk_chamfers_packed_workspace_f32_v128relaxed,
                    nk_chamfers_packed_f32_v128relaxed);
    run_kernel_case("nk_chamfers_packed_f16_v128relaxed", test_chamfers_packed<f16_t>, v128relaxed,
                    nk_shapes_pack_size_f16_v128relaxed, nk_shapes_pack_f16_v128relaxed,
                    nk_shapes_pack_normalized_f16_v128relaxed, nk_chamfers_packed_workspace_f16_v128relaxed,
                    nk_chamfers_packed_f16_v128relaxed);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f32_v128relaxed)",
        test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, v128relaxed, nk_shapes_pack_size_f32_v128relaxed,
        nk_shapes_pack_f32_v128relaxed, nk_shapes_pack_normalized_f32_v128relaxed,
        nk_wassersteinprocrustes_packed_workspace_f32_v128relaxed, nk_wassersteinprocrustes_packed_f32_v128relaxed);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f16_v128relaxed)",
        test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, v128relaxed, nk_shapes_pack_size_f16_v128relaxed,
        nk_shapes_pack_f16_v128relaxed, nk_shapes_pack_normalized_f16_v128relaxed,
        nk_wassersteinprocrustes_packed_workspace_f16_v128relaxed, nk_wassersteinprocrustes_packed_f16_v128relaxed);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_v128relaxed)",
                    test_shapes_kabsch<f32_t>, v128relaxed, nk_shapes_pack_size_f32_v128relaxed,
                    nk_shapes_pack_f32_v128relaxed, nk_wassersteinprocrustes_packed_workspace_f32_v128relaxed,
                    nk_wassersteinprocrustes_packed_f32_v128relaxed);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_v128relaxed)",
                    test_shapes_kabsch<f16_t>, v128relaxed, nk_shapes_pack_size_f16_v128relaxed,
                    nk_shapes_pack_f16_v128relaxed, nk_wassersteinprocrustes_packed_workspace_f16_v128relaxed,
                    nk_wassersteinprocrustes_packed_f16_v128relaxed);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f32_v128relaxed)",
        test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, v128relaxed, nk_shapes_pack_size_f32_v128relaxed,
        nk_shapes_pack_f32_v128relaxed, nk_shapes_pack_normalized_f32_v128relaxed,
        nk_gromovwassersteins_packed_workspace_f32_v128relaxed, nk_gromovwassersteins_packed_f32_v128relaxed);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f16_v128relaxed)",
        test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, v128relaxed, nk_shapes_pack_size_f16_v128relaxed,
        nk_shapes_pack_f16_v128relaxed, nk_shapes_pack_normalized_f16_v128relaxed,
        nk_gromovwassersteins_packed_workspace_f16_v128relaxed, nk_gromovwassersteins_packed_f16_v128relaxed);
#endif

#if NUMKONG_TARGET_POWERVSX
    auto const powervsx = nk_cap_powervsx_k;
    run_kernel_case("nk_rmsds_packed_f64_powervsx", test_rmsds_packed<f64_t>, powervsx,
                    nk_shapes_pack_size_f64_powervsx, nk_shapes_pack_f64_powervsx, nk_rmsds_packed_f64_powervsx);
    run_kernel_case("nk_rmsds_packed_f32_powervsx", test_rmsds_packed<f32_t>, powervsx,
                    nk_shapes_pack_size_f32_powervsx, nk_shapes_pack_f32_powervsx, nk_rmsds_packed_f32_powervsx);
    run_kernel_case("nk_rmsds_packed_f16_powervsx", test_rmsds_packed<f16_t>, powervsx,
                    nk_shapes_pack_size_f16_powervsx, nk_shapes_pack_f16_powervsx, nk_rmsds_packed_f16_powervsx);
    run_kernel_case("nk_hausdorffs_packed_f32_powervsx", test_hausdorffs_packed<f32_t>, powervsx,
                    nk_shapes_pack_size_f32_powervsx, nk_shapes_pack_f32_powervsx,
                    nk_shapes_pack_normalized_f32_powervsx, nk_hausdorffs_packed_f32_powervsx);
    run_kernel_case("nk_hausdorffs_packed_f16_powervsx", test_hausdorffs_packed<f16_t>, powervsx,
                    nk_shapes_pack_size_f16_powervsx, nk_shapes_pack_f16_powervsx,
                    nk_shapes_pack_normalized_f16_powervsx, nk_hausdorffs_packed_f16_powervsx);
    run_kernel_case("nk_chamfers_packed_f32_powervsx", test_chamfers_packed<f32_t>, powervsx,
                    nk_shapes_pack_size_f32_powervsx, nk_shapes_pack_f32_powervsx,
                    nk_shapes_pack_normalized_f32_powervsx, nk_chamfers_packed_workspace_f32_powervsx,
                    nk_chamfers_packed_f32_powervsx);
    run_kernel_case("nk_chamfers_packed_f16_powervsx", test_chamfers_packed<f16_t>, powervsx,
                    nk_shapes_pack_size_f16_powervsx, nk_shapes_pack_f16_powervsx,
                    nk_shapes_pack_normalized_f16_powervsx, nk_chamfers_packed_workspace_f16_powervsx,
                    nk_chamfers_packed_f16_powervsx);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f32_powervsx)",
        test_shapes_packed_workspace<f32_t, wassersteinprocrustes_k>, powervsx, nk_shapes_pack_size_f32_powervsx,
        nk_shapes_pack_f32_powervsx, nk_shapes_pack_normalized_f32_powervsx,
        nk_wassersteinprocrustes_packed_workspace_f32_powervsx, nk_wassersteinprocrustes_packed_f32_powervsx);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f16_powervsx)",
        test_shapes_packed_workspace<f16_t, wassersteinprocrustes_k>, powervsx, nk_shapes_pack_size_f16_powervsx,
        nk_shapes_pack_f16_powervsx, nk_shapes_pack_normalized_f16_powervsx,
        nk_wassersteinprocrustes_packed_workspace_f16_powervsx, nk_wassersteinprocrustes_packed_f16_powervsx);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_powervsx)",
                    test_shapes_kabsch<f32_t>, powervsx, nk_shapes_pack_size_f32_powervsx, nk_shapes_pack_f32_powervsx,
                    nk_wassersteinprocrustes_packed_workspace_f32_powervsx,
                    nk_wassersteinprocrustes_packed_f32_powervsx);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_powervsx)",
                    test_shapes_kabsch<f16_t>, powervsx, nk_shapes_pack_size_f16_powervsx, nk_shapes_pack_f16_powervsx,
                    nk_wassersteinprocrustes_packed_workspace_f16_powervsx,
                    nk_wassersteinprocrustes_packed_f16_powervsx);
    run_kernel_case(
        "test_shapes_packed_workspace<f32_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f32_powervsx)",
        test_shapes_packed_workspace<f32_t, gromovwassersteins_k>, powervsx, nk_shapes_pack_size_f32_powervsx,
        nk_shapes_pack_f32_powervsx, nk_shapes_pack_normalized_f32_powervsx,
        nk_gromovwassersteins_packed_workspace_f32_powervsx, nk_gromovwassersteins_packed_f32_powervsx);
    run_kernel_case(
        "test_shapes_packed_workspace<f16_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f16_powervsx)",
        test_shapes_packed_workspace<f16_t, gromovwassersteins_k>, powervsx, nk_shapes_pack_size_f16_powervsx,
        nk_shapes_pack_f16_powervsx, nk_shapes_pack_normalized_f16_powervsx,
        nk_gromovwassersteins_packed_workspace_f16_powervsx, nk_gromovwassersteins_packed_f16_powervsx);
#endif
}

} // namespace ashvardanian::numkong::test
