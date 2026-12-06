/**
 *  @file test/shapes.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief Many-to-many Chamfer, Hausdorff, Wasserstein-Procrustes and Gromov-Wasserstein tests.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <numeric> // `std::iota`

#include "harness.hpp"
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

/** Packs a fixed set of clouds through @p pack_size and @p pack, for the kernels under test. */
template <typename scalar_type_, std::size_t count_, typename pack_size_type_, typename pack_type_>
nk::shapes_packed<scalar_type_> pack_clouds(nk::vector<scalar_type_> const (&clouds)[count_], pack_size_type_ pack_size,
                                            pack_type_ pack, error_stats_t &stats) {
    std::array<std::span<scalar_type_ const>, count_> const spans = cloud_spans(clouds);
    auto packs = nk::shapes_packed<scalar_type_>::make(spans, {}, pack_size, pack);
    stats.expect_status(packs.status);
    return std::move(packs.value);
}

/** The pack size query through the public dispatch, shaped like a capability's, for a capability
 *  whose kernels read packs it writes none of. */
template <typename scalar_type_>
inline constexpr auto dispatched_pack_size = [](nk_size_t points, nk_size_t *bytes) noexcept {
    auto const [size, status] = nk::shapes_pack_size<scalar_type_>(points);
    *bytes = size;
    return static_cast<nk_status_t>(status);
};

/** The plain pack through the public dispatch, shaped like a capability's. */
template <typename scalar_type_>
inline constexpr auto dispatched_pack =
    [](typename scalar_type_::raw_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
        return static_cast<nk_status_t>(nk::shapes_pack<scalar_type_>(points, count, packed));
    };

/** The normalized pack through the public dispatch, shaped like a capability's. */
template <typename scalar_type_>
inline constexpr auto dispatched_pack_normalized =
    [](typename scalar_type_::raw_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
        return static_cast<nk_status_t>(nk::shapes_pack_normalized<scalar_type_>(points, count, packed));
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
    int const extents[3] = {192, 128, 64};
    for (std::size_t i = 0; i != points; ++i)
        for (std::size_t axis = 0; axis != 3; ++axis) {
            std::uniform_int_distribution<int> steps(-extents[axis], extents[axis]);
            cloud[i * 3 + axis] = narrow<scalar_type_>(steps(generator) / 64.0);
        }
}

/** A copy of @p cloud with point i at `map(x, y, z)` of point `order[i]`. */
template <typename scalar_type_, typename map_type_>
void mapped_cloud(nk::vector<scalar_type_> const &cloud, std::vector<std::size_t> const &order, map_type_ map,
                  nk::vector<scalar_type_> &mapped) {
    resize_vector(mapped, cloud.size_values());
    for (std::size_t i = 0; i != order.size(); ++i) {
        nk::vector_view<scalar_type_> const point = cloud[nk::range(order[i] * 3, order[i] * 3 + 3)];
        std::array<nk_f64_t, 3> const image = map(to_double(point[0]), to_double(point[1]), to_double(point[2]));
        for (std::size_t axis = 0; axis != 3; ++axis) mapped[i * 3 + axis] = narrow<scalar_type_>(image[axis]);
    }
}

/** A copy of @p cloud times @p factor , exact for a power of two that keeps it finite, which may
 *  also scale @p cloud in place. */
template <typename scalar_type_>
void scaled_cloud(nk::vector<scalar_type_> const &cloud, nk_f64_t factor, nk::vector<scalar_type_> &scaled) {
    resize_vector(scaled, cloud.size_values());
    for (std::size_t i = 0; i != cloud.size_values(); ++i)
        scaled[i] = narrow<scalar_type_>(to_double(cloud[i]) * factor);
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
    nk_f64_t const factor = std::is_same_v<scalar_type_, f64_t> && largest > 0x1p500 ? 0x1p800 : 1;
    for (std::size_t side = 0; side != 2; ++side) {
        resize_vector(clouds[side], read[side].size());
        for (std::size_t i = 0; i != read[side].size(); ++i)
            clouds[side][i] = narrow<scalar_type_>(to_double(read[side][i]) / factor);
    }
    return factor;
}

/** The power of two that moves @p clouds near their type's range, @c f64 ones near 10²⁰⁰, where
 *  packed points or their squares overflow unless packing divides them by a power of two. */
template <typename scalar_type_>
nk_f64_t range_power(std::initializer_list<nk::vector<scalar_type_> const *> clouds) noexcept {
    if constexpr (std::is_same_v<scalar_type_, f64_t>) return 0x1p664;
    nk_f64_t largest = 0;
    for (nk::vector<scalar_type_> const *cloud : clouds)
        for (std::size_t i = 0; i != cloud->size_values(); ++i)
            largest = nk::max_of(largest, std::fabs(to_double((*cloud)[i])));
    return std::exp2(std::floor(std::log2(to_double(scalar_type_::finite_max()) / largest)));
}

/** Runs @p kind_ over the reference in @p reference_type_ on the raw clouds: the oracle for every
 *  kernel. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename reference_type_>
nk::status_t shapes_kind_reference(std::span<std::span<scalar_type_ const> const> rows,
                                   std::span<std::span<scalar_type_ const> const> columns, reference_type_ *results,
                                   reference_type_ *rotations) {
    std::size_t const stride = columns.size() * sizeof(reference_type_);
    if constexpr (kind_ == chamfers_k || kind_ == hausdorffs_k) {
        shapes_nearest_reference<scalar_type_, kind_>(rows, columns, results, stride, rotations);
        return nk::status_t::success_k;
    }
    else return shapes_transport_reference<scalar_type_, kind_>(rows, columns, results, stride, rotations);
}

/** Packs of @p kind_ against the reference packing of the raw cloud: the size the serial kernel
 *  reports, the constants the serial reader finds, an orthonormal proper frame, descending
 *  spreads, and the serial unpack restoring the input at its original scale within one rounding
 *  into the storage type. */
template <typename scalar_type_, nk_kernel_kind_t kind_>
error_stats_t test_shapes_pack(typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                               typename scalar_type_::shapes_pack_kernel_t pack) {
    using scalar_t = scalar_type_;
    using raw_t = typename scalar_t::raw_t;
    using constant_t = typename scalar_t::shapes_distance_t; // packs keep constants in the distance type
    using raw_constant_t = typename constant_t::raw_t;
    using reference_t = reference_for<scalar_t>;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::size_t const n = test_run.settings.shape_points;
    nk_f64_t const roundoff = half_ulp<constant_t>(1.0);
    // Compensated f64 sums keep at most 8 roundings of their total, whatever their length
    nk_f64_t const terms = std::is_same_v<scalar_t, f64_t> ? 8 : to_double(n);
    nk_size_t count = 0;
    raw_constant_t centroid[3], frame[4], scale, spreads[3], max_radius;
    auto const read_shape = [&](void const *packed) {
        std::size_t points = 0;
        nk::status_t const status = nk::shapes_packed_shape<scalar_t>(
            packed, &points, reinterpret_cast<constant_t *>(centroid), reinterpret_cast<constant_t *>(frame),
            reinterpret_cast<constant_t *>(&scale), reinterpret_cast<constant_t *>(spreads),
            reinterpret_cast<constant_t *>(&max_radius), nk::default_capabilities());
        count = static_cast<nk_size_t>(points);
        return status;
    };

    {
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(0, &bytes));
        auto packed = make_vector<std::byte>(bytes);
        std::memset(packed.raw_values_data(), 0xFF, bytes);
        stats.expect_status(pack(nullptr, 0, packed.raw_values_data(), nullptr));
        stats.expect_status(read_shape(packed.raw_values_data()));
        bool zeros = count == 0 && max_radius == 0 && frame[3] == 1 && scale == 1;
        for (std::size_t axis = 0; axis != 3; ++axis)
            zeros &= centroid[axis] == 0 && spreads[axis] == 0 && frame[axis] == 0;
        stats.expect_true(zeros, "an empty cloud packs into more than zeros, the identity frame and a unit scale");
    }

    // The owner packs every cloud as the kernel does, behind one table of pointers
    {
        nk::vector<scalar_t> first, second;
        random_cloud<scalar_t>(generator, n, 0, first);
        random_cloud<scalar_t>(generator, n / 2 + 1, 0, second);
        std::span<scalar_t const> const spans[] = {{first.values_data(), first.size_values()},
                                                   {second.values_data(), second.size_values()}};
        auto const owned = nk::shapes_packed<scalar_t>::make(spans, {}, pack_size, pack);
        std::size_t second_points = 0;
        bool same = owned && owned.value.size() == 2 && owned.value.max_points() == n &&
                    nk::succeeded(nk::shapes_packed_shape<scalar_t>(owned.value[1], &second_points, nullptr, nullptr,
                                                                    nullptr, nullptr, nullptr)) &&
                    second_points == n / 2 + 1;
        for (std::size_t index = 0; same && index != 2; ++index) {
            std::size_t const points = spans[index].size() / 3;
            nk_size_t bytes = 0;
            stats.expect_status(pack_size(points, &bytes));
            raw_t const *cloud = reinterpret_cast<raw_t const *>(spans[index].data());
            auto expected = make_vector<std::byte>(bytes);
            stats.expect_status(pack(cloud, points, expected.raw_values_data(), nullptr));
            same = std::memcmp(owned.value[index], expected.raw_values_data(), bytes) == 0 &&
                   reinterpret_cast<std::uintptr_t>(owned.value[index]) % nk_default_alignment_k == 0;
        }
        stats.expect_true(same, "the owner's packs differ from the kernel's or miss the default alignment");
        auto const none = nk::shapes_packed<scalar_t>::make({}, {}, pack_size, pack);
        stats.expect_true(none && none.value.empty() && none.value.size() == 0, "the owner of no clouds failed");
    }

    // A cube's tied spreads settle through powers up to the 18th, which stay finite past 2⁶⁵ in f32
    // and 2¹²⁰ in f64, where they would overflow unprescaled
    if constexpr (kind_ == pack_k && !std::is_same_v<scalar_t, f16_t>) {
        nk_f64_t const side = std::is_same_v<scalar_t, f32_t> ? 0x1p66 : 0x1p121;
        nk::vector<scalar_t> cube = make_vector<scalar_t>(24);
        for (std::size_t i = 0; i != 24; ++i) cube[i] = narrow<scalar_t>(((i / 3) >> (i % 3) & 1) ? side : -side);
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(8, &bytes));
        auto packed = make_vector<std::byte>(bytes);
        stats.expect_status(pack(cube.raw_values_data(), 8, packed.raw_values_data(), nullptr));
        stats.expect_status(read_shape(packed.raw_values_data()));
        bool finite = std::isfinite(max_radius);
        for (std::size_t component = 0; component != 4; ++component) finite &= std::isfinite(frame[component]);
        stats.expect_true(finite && std::fabs(max_radius - std::sqrt(3.0) * side) <= 0x1p-20 * side,
                          "a tied cube near the range packed a non-finite frame or radius");
    }

    // An f16 pack counts its points in 32 bits and sizes its bytes in an nk_size_t, so 2³² points,
    // or as many as an nk_size_t holds, are refused before reading the points or writing the pack
    if constexpr (std::is_same_v<scalar_t, f16_t>) {
        nk_size_t const count = static_cast<nk_size_t>(nk::min_of<nk_u64_t>(nk_u64_t {1} << 32, NUMKONG_SIZE_MAX));
        nk_size_t bytes = 0;
        raw_t const point[3] = {};
        std::byte untouched[64];
        std::memset(untouched, 0xA5, sizeof(untouched));
        stats.expect_true(pack_size(count, &bytes) == nk_unexpected_dimensions_k && bytes == 0,
                          "an oversized f16 pack was sized");
        bool refused = pack(point, count, untouched, nullptr) == nk_unexpected_dimensions_k;
        for (std::byte value : untouched) refused &= value == std::byte {0xA5};
        stats.expect_true(refused, "an oversized f16 pack was written");
    }

    // A NaN coordinate poisons the pack, whose scale an unpack may read as infinite and restore in
    // clamped quarters, and every restored coordinate of its point stays NaN
    {
        nk::vector<scalar_t> cloud, restored = make_vector<scalar_t>(n * 3);
        random_cloud<scalar_t>(generator, n, 0, cloud);
        cloud[n / 2 * 3 + 1] = narrow<scalar_t>(std::numeric_limits<nk_f64_t>::quiet_NaN());
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(n, &bytes));
        auto packed = make_vector<std::byte>(bytes);
        stats.expect_status(pack(cloud.raw_values_data(), n, packed.raw_values_data(), nullptr));
        stats.expect_status(nk::shapes_unpack<scalar_t>(packed.raw_values_data(), restored.raw_values_data(),
                                                        nk::default_capabilities()));
        bool poisoned = true;
        for (std::size_t axis = 0; axis != 3; ++axis) poisoned &= std::isnan(to_double(restored[n / 2 * 3 + axis]));
        stats.expect_true(poisoned, "a NaN coordinate's point unpacked to a number");
    }

    // Opposite corners at 0.7 times the largest f64, whose RMS radius √3 × side overflows, so
    // the pack keeps an infinite scale: their equal norms normalize to 1 only through a
    // compensated sum, which a plain one misses by a thousand roundings, and unpacking restores
    // them through a quarter of that radius
    if constexpr (kind_ == pack_normalized_k && std::is_same_v<scalar_t, f64_t>) {
        std::size_t const points = 4096;
        nk_f64_t const side = 0x1.fffffffffffffp1023 * 0.7;
        nk::vector<scalar_t> corners = make_vector<scalar_t>(points * 3);
        for (std::size_t i = 0; i != points * 3; ++i) corners[i] = narrow<scalar_t>(i / 3 % 2 ? -side : side);
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(points, &bytes));
        auto packed = make_vector<std::byte>(bytes);
        stats.expect_status(pack(corners.raw_values_data(), points, packed.raw_values_data(), nullptr));
        stats.expect_status(read_shape(packed.raw_values_data()));
        stats.expect_true(std::isinf(scale) && std::fabs(max_radius - 1) <= 16 * roundoff,
                          "a cloud whose RMS radius overflows normalized off a unit radius");
        auto restored = make_vector<scalar_t>(points * 3);
        stats.expect_status(nk::shapes_unpack<scalar_t>(packed.raw_values_data(), restored.raw_values_data(),
                                                        nk::default_capabilities()));
        bool restored_close = true;
        for (std::size_t i = 0; i != points * 3; ++i)
            restored_close &= std::fabs(to_double(restored[i]) - to_double(corners[i])) <= 16 * roundoff * side;
        stats.expect_true(restored_close, "a cloud whose RMS radius overflows unpacked off");
    }

    // A cloud near f64's top whose frame turns off every axis by 2⁻³⁰ restores each coordinate to
    // within roundings of itself or of that share of the side, as packing divides the centered
    // points by the scale, where dividing the frame would sink its small entries into subnormals
    if constexpr (std::is_same_v<scalar_t, f64_t>) {
        nk_f64_t const side = 0x1.8p1022, tilt = 0x1p-30;
        nk_f64_t const corners[12] = {
            side,        side * tilt, side * tilt / 2, -side,        -side * tilt, -side * tilt / 2,
            side * tilt, side / 2,    side * tilt / 4, -side * tilt, -side / 2,    -side * tilt / 4};
        nk::vector<scalar_t> tetrahedron = make_vector<scalar_t>(12), restored = make_vector<scalar_t>(12);
        for (std::size_t i = 0; i != 12; ++i) tetrahedron[i] = narrow<scalar_t>(corners[i]);
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(4, &bytes));
        auto packed = make_vector<std::byte>(bytes);
        stats.expect_status(pack(tetrahedron.raw_values_data(), 4, packed.raw_values_data(), nullptr));
        stats.expect_status(nk::shapes_unpack<scalar_t>(packed.raw_values_data(), restored.raw_values_data(),
                                                        nk::default_capabilities()));
        bool restored_close = true;
        for (std::size_t i = 0; i != 12; ++i)
            restored_close &= std::fabs(to_double(restored[i]) - corners[i]) <=
                              64 * roundoff * nk::max_of(std::fabs(corners[i]), side * tilt);
        stats.expect_true(restored_close, "a tilted cloud near f64's top lands off its input");
    }

    // Off-centre clouds near f64's top, whose farthest point lies past the range from their
    // centroid, unpack every point finite and within roundings of the side
    if constexpr (std::is_same_v<scalar_t, f64_t>) {
        nk_f64_t const side = 0x1.8p1023, edge = 0x1.fffffffffffffp1023 * 0.9;
        nk_f64_t const clouds[2][12] = {{side, 0, 0, side, 0, 0, side, 0, 0, -side, 0, 0},
                                        {edge, 0, 0, edge, 0, 0, -edge, 0, 0}};
        std::size_t const counts[2] = {4, 3};
        for (std::size_t shape = 0; shape != 2; ++shape) {
            std::size_t const points = counts[shape];
            nk_f64_t const reach = std::fabs(clouds[shape][0]);
            nk::vector<scalar_t> skewed = make_vector<scalar_t>(points * 3);
            nk::vector<scalar_t> restored = make_vector<scalar_t>(points * 3);
            for (std::size_t i = 0; i != points * 3; ++i) skewed[i] = narrow<scalar_t>(clouds[shape][i]);
            nk_size_t bytes = 0;
            stats.expect_status(pack_size(points, &bytes));
            auto packed = make_vector<std::byte>(bytes);
            stats.expect_status(pack(skewed.raw_values_data(), points, packed.raw_values_data(), nullptr));
            stats.expect_status(nk::shapes_unpack<scalar_t>(packed.raw_values_data(), restored.raw_values_data(),
                                                            nk::default_capabilities()));
            bool restored_close = true;
            for (std::size_t i = 0; i != points * 3; ++i)
                restored_close &= std::fabs(to_double(restored[i]) - clouds[shape][i]) <= 16 * roundoff * reach;
            stats.expect_true(restored_close, "an off-centre cloud near f64's top unpacked non-finite or off");
        }
    }

    // Corners at the top of f16 restore past 65504 through their rounded packed points, where the
    // f16 unpack may overflow while the f32 one stays finite, one rounding off it where it doesn't
    if constexpr (kind_ == pack_k && std::is_same_v<scalar_t, f16_t>) {
        nk_f64_t const corners[8 * 3] = {65504,  65504,  65504, -65504, -65504, -65504, 65504,  -65504,
                                         65504,  -65504, 65504, -65504, 65504,  65504,  -60000, -65504,
                                         -65504, 60000,  61000, -65504, 65504,  -61000, 65504,  -65504};
        nk::vector<scalar_t> cloud = make_vector<scalar_t>(8 * 3), restored = make_vector<scalar_t>(8 * 3);
        for (std::size_t i = 0; i != 8 * 3; ++i) cloud[i] = narrow<scalar_t>(corners[i]);
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(8, &bytes));
        auto packed = make_vector<std::byte>(bytes);
        stats.expect_status(pack(cloud.raw_values_data(), 8, packed.raw_values_data(), nullptr));
        nk_f32_t widened[8 * 3];
        stats.expect_status(
            nk_shapes_unpack_f16_to_f32_best(packed.raw_values_data(), widened, nk::default_capabilities(), nullptr));
        stats.expect_status(nk::shapes_unpack<scalar_t>(packed.raw_values_data(), restored.raw_values_data(),
                                                        nk::default_capabilities()));
        bool widened_close = true;
        for (std::size_t i = 0; i != 8 * 3; ++i) {
            nk_f64_t const narrowed = to_double(restored[i]);
            widened_close &= std::isfinite(widened[i]) &&
                             (!std::isfinite(narrowed) ||
                              std::fabs(narrowed - widened[i]) <= half_ulp<f16_t>(widened[i]));
        }
        stats.expect_true(widened_close, "an f16 pack past 65504 unpacked to f32 off its f16 path or non-finite");
    }

    nk::vector<scalar_t> cloud;
    bool far_from_origin = false;
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        nk_f64_t const offset = (far_from_origin = !far_from_origin) ? 64 : 0;
        random_cloud<scalar_t>(generator, n, offset, cloud);
        nk_size_t bytes = 0;
        stats.expect_status(pack_size(n, &bytes));
        auto const [serial_bytes, size_status] = nk::shapes_pack_size<scalar_t>(n, nk::default_capabilities());
        stats.expect_true(nk::succeeded(size_status) && bytes == serial_bytes,
                          "the pack size differs from the serial kernel's");
        auto packed = make_vector<std::byte>(bytes);
        std::memset(packed.raw_values_data(), 0xFF, bytes);
        if (!stats.expect_status(pack(cloud.raw_values_data(), n, packed.raw_values_data(), nullptr))) continue;
        shapes_reference_cloud_<reference_t> const oracle = shapes_pack_reference<scalar_t, reference_t, kind_>(
            cloud.raw_values_data(), n);
        stats.expect_status(read_shape(packed.raw_values_data()));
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
        for (std::size_t i = 0; i != 3; ++i)
            for (std::size_t j = 0; j != 3; ++j) {
                reference_t dot = rotation[0 * 3 + i] * rotation[0 * 3 + j] +
                                  rotation[1 * 3 + i] * rotation[1 * 3 + j] + rotation[2 * 3 + i] * rotation[2 * 3 + j];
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
        stats.expect_status(nk::shapes_unpack<scalar_t>(packed.raw_values_data(), restored.raw_values_data(),
                                                        nk::default_capabilities()));
        nk_f64_t trip_error = 0;
        for (std::size_t i = 0; i != cloud.size_values(); ++i)
            trip_error = nk::max_of(trip_error, std::fabs(to_double(restored[i]) - to_double(cloud[i])));
        stats.expect_true(trip_error <= trip_bound, "an unpacked point lands off its input");
    }
    return stats;
}

/**
 *  @brief Checks one many-to-many kernel, called through @p call over row and column packs.
 *
 *  Compares an N × M tile of mixed sizes against the oracle, every other trial moved far from the
 *  origin, then checks that swapping the sides transposes the results bit for bit, that a cloud
 *  scores zero against itself, the empty-cloud conventions, and invariance to rotation, reflection,
 *  translation and point order. It packs through @p pack_size, @p pack and @p pack_normalized, and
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
    constexpr bool exact_identity_k = kind_ != gromovwassersteins_k;
    constexpr nk_kernel_kind_t fit_kind_k = kind_ == gromovwassersteins_k ? wassersteinprocrustes_k : kind_;
    nk::vector<raw_distance_t> results, transposed_results;
    nk::vector<nk_f32_t> rotations, transposed_rotations;
    auto const run = [&](nk::shapes_packed<scalar_type_> const &rows, nk::shapes_packed<scalar_type_> const &columns,
                         nk::vector<raw_distance_t> &out, nk::vector<nk_f32_t> &out_rotations) {
        resize_vector(out, rows.size() * columns.size());
        resize_vector(out_rotations, rows.size() * columns.size() * 9);
        std::fill_n(out.values_data(), out.size(), raw_distance_t(-1));
        std::fill_n(out_rotations.values_data(), out_rotations.size(), nk_f32_t(-2));
        return stats.expect_status(call(rows, columns, out.data(), out_rotations.data()));
    };
    // A plain pack's largest radius in input units, past the power of two its scale may hold
    auto const radius = [](void const *packed) {
        distance_t scale {}, max_radius {};
        nk::status_t const status = nk::shapes_packed_shape<scalar_t>(packed, nullptr, nullptr, nullptr, &scale,
                                                                      nullptr, &max_radius, nk::default_capabilities());
        return nk::succeeded(status) ? to_double(scale) * to_double(max_radius)
                                     : std::numeric_limits<nk_f64_t>::quiet_NaN();
    };
    auto const is_identity = [](nk_f32_t const *rotation) {
        bool identity = true;
        for (std::size_t i = 0; i != 9; ++i) identity &= rotation[i] == (i % 4 == 0 ? 1.0f : 0.0f);
        return identity;
    };
    auto const orthogonality = [](nk_f32_t const *rotation) {
        nk_f64_t worst = 0;
        for (std::size_t i = 0; i != 3; ++i)
            for (std::size_t j = 0; j != 3; ++j) {
                nk_f64_t dot = 0;
                for (std::size_t k = 0; k != 3; ++k) dot += to_double(rotation[k * 3 + i]) * rotation[k * 3 + j];
                worst = nk::max_of(worst, std::fabs(dot - (i == j)));
            }
        return worst;
    };
    // Wasserstein-Procrustes may settle in another optimum, so it is judged by its own rotation
    constexpr bool own_rotation_k = kind_ == wassersteinprocrustes_k;
    nk_f64_t const entry_bound = shapes_rotation_bound<scalar_t, kind_>(0);
    auto const judged = [&](reference_cloud_t const &row_reference, reference_cloud_t const &column_reference,
                            std::size_t row_count, std::size_t column_count, nk_f64_t fit, reference_t oracle) {
        nk_f64_t const column_radius = to_double(column_reference.max_radius);
        nk_f64_t const displacement = shapes_storage_bound<scalar_t, kind_>(row_reference) +
                                      shapes_storage_bound<scalar_t, kind_>(column_reference);
        reference_t const expected = own_rotation_k ? reference_t(fit) : oracle;
        nk_f64_t const bound = shapes_distance_bound<scalar_t, kind_>(
                                   row_count, column_count, to_double(row_reference.max_radius), column_radius,
                                   to_double(expected), displacement) +
                               (own_rotation_k ? 3 * entry_bound * column_radius : 0);
        return std::pair {expected, bound};
    };

    // Empty clouds: zero against each other, infinite against anything else, with identity
    // rotations; an empty grid succeeds without reading a pack or writing a result
    {
        nk::vector<scalar_t> row_clouds[2], column_clouds[2];
        random_cloud<scalar_t>(generator, n, 0, row_clouds[1]);
        random_cloud<scalar_t>(generator, n, 0, column_clouds[1]);
        auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
        auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
        if (run(rows, columns, results, rotations)) {
            nk_f64_t const both = results[0], row_only = results[2], column_only = results[1];
            stats.expect_true(both == 0 && std::isinf(row_only) && row_only > 0 && std::isinf(column_only) &&
                                  column_only > 0 && std::isfinite(to_double(results[3])),
                              "empty clouds broke the zero and infinity conventions");
            stats.expect_true(is_identity(&rotations[0]) && is_identity(&rotations[9]) && is_identity(&rotations[18]),
                              "an empty cloud's rotation is not the identity");
        }
        stats.expect_true(call(nk::shapes_packed<scalar_t> {}, columns, nullptr, nullptr) == nk_success_k &&
                              call(rows, nk::shapes_packed<scalar_t> {}, nullptr, nullptr) == nk_success_k,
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
        if (run(rows, columns, results, rotations)) {
            nk_f64_t const a_radius = radius(rows[0]), b_radius = radius(columns[0]);
            // Each packed coordinate may round one step apart between the poses
            nk_f64_t const displacement = 2 * std::sqrt(3.0) * half_ulp<scalar_t>(a_radius) +
                                          64 * roundoff * (a_radius + 10);
            nk_f64_t const bound = (kind_ == gromovwassersteins_k ? 2 : 1) * displacement +
                                   2 * shapes_distance_bound<scalar_t, kind_>(n, columns.max_points(), a_radius,
                                                                              b_radius, results[0], 0);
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
        std::normal_distribution<nk_f64_t> normal(0, 1);
        std::uniform_real_distribution<nk_f64_t> shift(-4, 4);
        nk::f64_t quaternion[4], turn[9], length = 0;
        for (nk::f64_t &value : quaternion) value = normal(generator), length = length + value * value;
        for (nk::f64_t &value : quaternion) value = value / square_root_reference(length);
        quaternion_to_mat3x3_(quaternion, turn);
        nk_f64_t motion[9];
        for (std::size_t i = 0; i != 9; ++i) motion[i] = 3.7 * to_double(turn[i]);
        nk_f64_t const translation[3] = {shift(generator), shift(generator), shift(generator)};
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        nk::vector<scalar_t> row_clouds[1], column_clouds[1];
        mapped_cloud(
            base, order, [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {x, y, z}; },
            row_clouds[0]);
        mapped_cloud(
            base, order,
            [&](nk_f64_t x, nk_f64_t y, nk_f64_t z) {
                std::array<nk_f64_t, 3> image;
                for (std::size_t axis = 0; axis != 3; ++axis)
                    image[axis] = motion[axis * 3 + 0] * x + motion[axis * 3 + 1] * y + motion[axis * 3 + 2] * z +
                                  translation[axis];
                return image;
            },
            column_clouds[0]);
        nk_f64_t largest_input = 0;
        for (std::size_t i = 0; i != column_clouds[0].size_values(); ++i)
            largest_input = nk::max_of(largest_input, std::fabs(to_double(column_clouds[0][i])));
        auto const rows = pack_clouds(row_clouds, pack_size, pack_normalized, stats);
        auto const columns = pack_clouds(column_clouds, pack_size, pack_normalized, stats);
        if (run(rows, columns, results, rotations)) {
            reference_cloud_t const a = shapes_pack_reference<scalar_t, reference_t, pack_normalized_k>(
                row_clouds[0].raw_values_data(), n);
            reference_cloud_t const b = shapes_pack_reference<scalar_t, reference_t, pack_normalized_k>(
                column_clouds[0].raw_values_data(), n);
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
            if (run(plain_rows, plain_columns, results, rotations))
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
        stats.expect_status(nk::shapes_packed_shape<scalar_t>(packs[0], nullptr, nullptr, nullptr, &scale, nullptr,
                                                              nullptr, nk::default_capabilities()));
        int exponent = 0;
        bool const power_of_two = std::frexp(to_double(scale), &exponent) == 0.5;
        stats.expect_true(!power_of_two && std::fabs(to_double(scale) - 2) <= 4 * roundoff,
                          "a normalized RMS of 2 kept a power of two or a scale beyond its roundings");
        if (run(packs, packs, results, rotations))
            stats.expect_true(std::fabs(to_double(results[1])) <=
                                  4 * roundoff + shapes_distance_bound<scalar_t, kind_>(2, 2, 1, 1, 0, 0),
                              "a normalized line of RMS 2 scores apart from one of RMS 3");
    }

    // The public lower bounds hold across f64's rescale at 2¹⁰⁰: lines of radii 2¹⁰⁰ and 2¹⁰⁰ + 2⁸⁰
    // pack at scales 1 and 2, and lie 2⁸⁰ apart
    if constexpr (std::is_same_v<scalar_t, f64_t> && (kind_ == hausdorffs_k || kind_ == wassersteinprocrustes_k)) {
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
            stats.expect_status(nk::shapes_packed_shape<scalar_t>(side ? columns[0] : rows[0], nullptr, nullptr,
                                                                  nullptr, &scales[side], spreads[side], &radii[side],
                                                                  nk::default_capabilities()));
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
        if (run(rows, columns, results, rotations))
            stats.expect_true(std::isfinite(to_double(results[0])) && to_double(results[0]) >= bound * (1 - 0x1p-40) &&
                                  bound >= 0x1p80 * (1 - 0x1p-40),
                              "a public lower bound passes the distance across the rescale");
    }

    // Two far points beside small tied ones leave reduced costs below the potentials' ulp, so the
    // certifying sweep refreshes compensated potentials after every pivot, for points or a gradient
    if constexpr (std::is_same_v<scalar_t, f64_t> &&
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
        if (run(rows, columns, results, rotations)) {
            reference_cloud_t const row = shapes_pack_reference<scalar_t, reference_t, pack_k>(
                row_cloud[0].raw_values_data(), 12);
            reference_cloud_t const column = shapes_pack_reference<scalar_t, reference_t, pack_k>(
                column_cloud[0].raw_values_data(), 22);
            nk_f64_t const entry_bound = shapes_rotation_bound<scalar_t, kind_>(0);
            bool finite = std::isfinite(to_double(results[0]));
            for (std::size_t entry = 0; entry != 9; ++entry) finite &= std::isfinite(rotations[entry]);
            stats.expect_true(finite && orthogonality(&rotations[0]) <= 4 * entry_bound,
                              "finite clouds gave a non-finite distance or a non-orthogonal rotation");
            // Wasserstein-Procrustes may settle in another optimum, so judge it at its rotation
            constexpr bool own_rotation_k = kind_ == wassersteinprocrustes_k;
            reference_t expected {};
            if constexpr (own_rotation_k)
                expected = reference_t(rotation_fit<kind_>(row, column, &rotations[0], scalar_t::dtype()));
            else
                stats.expect_status(shapes_transport_reference<scalar_t, kind_, pack_k, reference_t, reference_t>(
                    cloud_spans(row_cloud), cloud_spans(column_cloud), &expected, sizeof(reference_t), nullptr));
            nk_f64_t const column_radius = to_double(column.max_radius);
            nk_f64_t const displacement = shapes_storage_bound<scalar_t, kind_>(row) +
                                          shapes_storage_bound<scalar_t, kind_>(column);
            nk_f64_t const bound = shapes_distance_bound<scalar_t, kind_>(12, 22, to_double(row.max_radius),
                                                                          column_radius, to_double(expected),
                                                                          displacement) +
                                   (own_rotation_k ? 3 * entry_bound * column_radius : 0);
            stats.accumulate_bounded(distance_t::from_raw(results[0]), expected, bound);
        }
    }

    // Each special value sits in the row or the column cloud, read up to its count: a NaN or an
    // infinite coordinate read scores NaN with a NaN rotation, and finite extremes score finite
    // within the bound, from a stream of their own so the trials below draw the same clouds
    split_mix_generator_t special_generator(case_stream_key(1));
    for (special_case_t const &sweep : special_cases()) {
        nk::vector<scalar_t> buffers[2], clouds[2];
        if (!fill_special_clouds(special_generator, sweep, buffers)) continue;
        std::size_t const points = special_cloud_points(sweep);
        std::span<scalar_t const> const read[2] = {{buffers[0].values_data(), points * 3},
                                                   {buffers[1].values_data(), points * 3}};
        auto const rows = nk::shapes_packed<scalar_t>::make(std::span(read, 1), {}, pack_size, pack);
        auto const columns = nk::shapes_packed<scalar_t>::make(std::span(read + 1, 1), {}, pack_size, pack);
        if (!stats.expect_status(rows.status) || !stats.expect_status(columns.status) ||
            !run(rows.value, columns.value, results, rotations))
            continue;
        nk_f64_t const reference_scale = special_reference_clouds(read, clouds);
        nk_f64_t expected = std::numeric_limits<nk_f64_t>::quiet_NaN(), bound = 0;
        if (!std::isnan(reference_scale)) {
            std::array<std::span<scalar_t const>, 2> const spans = cloud_spans(clouds);
            std::vector<reference_cloud_t> const pair = shapes_pack_references_<scalar_t, reference_t, pack_k>(spans);
            reference_t oracle[1], oracle_rotation[9];
            stats.expect_status(shapes_kind_reference<scalar_t, kind_>(
                std::span(spans.data(), 1), std::span(spans.data() + 1, 1), oracle, oracle_rotation));
            nk_f64_t const fit = rotation_fit<kind_>(pair[0], pair[1], &rotations[0], scalar_t::dtype());
            auto const [judged_expected, judged_bound] = judged(pair[0], pair[1], points, points, fit, oracle[0]);
            expected = to_double(judged_expected) * reference_scale, bound = judged_bound * reference_scale;
        }
        if (!special_value_holds(distance_t::from_raw(results[0]), expected, bound))
            report_special_failure("shapes", sweep, 0, to_double(distance_t::from_raw(results[0])), expected);
        for (std::size_t entry = 0; entry != 9; ++entry)
            stats.expect_true(std::isnan(reference_scale) == std::isnan(rotations[entry]),
                              "a rotation is NaN past finite clouds or a number past non-finite ones");
    }

    std::size_t const row_points[] = {n, n / 2 + 2, 1};
    std::size_t const column_points[] = {n, 2 * n / 3 + 1, n / 4 + 3};
    std::vector<reference_t> references, reference_rotations;
    nk::vector<scalar_t> row_clouds[std::size(row_points)], column_clouds[std::size(column_points)];
    nk::vector<scalar_t> reference_row_clouds[std::size(row_points)];
    nk::vector<scalar_t> reference_column_clouds[std::size(column_points)];
    std::size_t trial = 0;
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead(); ++trial) {
        nk_f64_t const offset = trial % 2 ? 0 : 64;
        for (std::size_t index = 0; index != std::size(row_points); ++index)
            random_cloud<scalar_t>(generator, row_points[index], offset, row_clouds[index]);
        for (std::size_t index = 0; index != std::size(column_points); ++index)
            random_cloud<scalar_t>(generator, column_points[index], offset, column_clouds[index]);
        // Every third trial moves the first row and the first two columns near the type's range. As
        // f64 squares overflow any reference there, f64 moves the rest 2⁴⁴ less, and the reference
        // reads every cloud back by that
        nk_f64_t reference_scale = 1;
        if (trial % 3 == 2) {
            nk_f64_t const power = range_power<scalar_t>({&row_clouds[0], &column_clouds[0], &column_clouds[1]});
            for (nk::vector<scalar_t> *cloud : {&row_clouds[0], &column_clouds[0], &column_clouds[1]})
                scaled_cloud(*cloud, power, *cloud);
            if constexpr (std::is_same_v<scalar_t, f64_t>) {
                reference_scale = power / 0x1p44;
                for (nk::vector<scalar_t> *cloud : {&row_clouds[1], &row_clouds[2], &column_clouds[2]})
                    scaled_cloud(*cloud, reference_scale, *cloud);
            }
        }
        for (std::size_t index = 0; index != std::size(row_points); ++index)
            scaled_cloud(row_clouds[index], 1 / reference_scale, reference_row_clouds[index]);
        for (std::size_t index = 0; index != std::size(column_points); ++index)
            scaled_cloud(column_clouds[index], 1 / reference_scale, reference_column_clouds[index]);
        auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
        auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
        if (!run(rows, columns, results, rotations)) continue;

        std::array<std::span<scalar_t const>, std::size(row_points)> const row_spans = cloud_spans(
            reference_row_clouds);
        std::array<std::span<scalar_t const>, std::size(column_points)> const column_spans = cloud_spans(
            reference_column_clouds);
        std::vector<reference_cloud_t> const row_references = shapes_pack_references_<scalar_t, reference_t, pack_k>(
            row_spans);
        std::vector<reference_cloud_t> const column_references = shapes_pack_references_<scalar_t, reference_t, pack_k>(
            column_spans);
        references.assign(rows.size() * columns.size(), reference_t(0.0));
        reference_rotations.assign(rows.size() * columns.size() * 9, reference_t(0.0));
        stats.expect_status(shapes_kind_reference<scalar_t, kind_>(row_spans, column_spans, references.data(),
                                                                   reference_rotations.data()));
        for (std::size_t row = 0; row != rows.size(); ++row)
            for (std::size_t column = 0; column != columns.size(); ++column) {
                std::size_t const cell = row * columns.size() + column;
                reference_cloud_t const &row_reference = row_references[row],
                                        &column_reference = column_references[column];
                nk_f64_t const row_radius = to_double(row_reference.max_radius);
                nk_f64_t const column_radius = to_double(column_reference.max_radius);
                nk_f32_t const *rotation = &rotations[cell * 9];
                nk_f64_t const fit = rotation_fit<kind_>(row_reference, column_reference, rotation, scalar_t::dtype());
                auto const [expected, bound] = judged(row_reference, column_reference, row_points[row],
                                                      column_points[column], fit, references[cell]);
                stats.accumulate_bounded(distance_t::from_raw(results[cell]), expected * reference_t(reference_scale),
                                         bound * reference_scale);

                // Near-tied flips may pick another rotation than the oracle's, so a rotation counts
                // by its fit, which may trail the oracle's by two distance bounds for the pick and
                // by 3 × bound × r for entries a bound off
                stats.expect_true(orthogonality(rotation) <= 4 * entry_bound, "a rotation is not orthogonal");
                nk_f64_t const oracle_fit = rotation_fit<kind_>(row_reference, column_reference,
                                                                &reference_rotations[cell * 9], scalar_t::dtype());
                nk_f64_t const fit_displacement = shapes_storage_bound<scalar_t, fit_kind_k>(row_reference) +
                                                  shapes_storage_bound<scalar_t, fit_kind_k>(column_reference);
                nk_f64_t const fit_bound = shapes_distance_bound<scalar_t, fit_kind_k>(
                    row_points[row], column_points[column], row_radius, column_radius, oracle_fit, fit_displacement);
                stats.expect_true(fit <= oracle_fit + 2 * fit_bound + 3 * entry_bound * column_radius,
                                  "a rotation fits the clouds worse than the oracle's");
            }

        // Swapping the sides transposes the distances and the rotations bit for bit
        if (run(columns, rows, transposed_results, transposed_rotations)) {
            bool symmetric = true;
            for (std::size_t row = 0; row != rows.size(); ++row)
                for (std::size_t column = 0; column != columns.size(); ++column) {
                    std::size_t const cell = row * columns.size() + column, mirror = column * rows.size() + row;
                    symmetric &= std::memcmp(&results[cell], &transposed_results[mirror], sizeof(raw_distance_t)) == 0;
                    for (std::size_t i = 0; i != 3; ++i)
                        for (std::size_t j = 0; j != 3; ++j)
                            symmetric &= std::memcmp(&rotations[cell * 9 + i * 3 + j],
                                                     &transposed_rotations[mirror * 9 + j * 3 + i],
                                                     sizeof(nk_f32_t)) == 0;
                }
            stats.expect_true(symmetric, "swapping the sides changed a distance or a rotation's transpose");
        }

        // A cloud scores zero against itself, or within the roundings of the GW loss
        if (run(rows, rows, transposed_results, transposed_rotations))
            for (std::size_t row = 0; row != rows.size(); ++row) {
                nk_f64_t const own_radius = radius(rows[row]);
                nk_f64_t const bound = exact_identity_k
                                           ? 0
                                           : shapes_distance_bound<scalar_t, kind_>(row_points[row], row_points[row],
                                                                                    own_radius, own_radius, 0, 0);
                stats.expect_true(std::fabs(to_double(transposed_results[row * rows.size() + row])) <= bound,
                                  "a cloud scores above zero against itself");
            }
    }
    stats.merge(test_shapes_pack<scalar_t, pack_k>(pack_size, pack));
    stats.merge(test_shapes_pack<scalar_t, pack_normalized_k>(pack_size, pack_normalized));
    return stats;
}

/** Checks a Chamfer or Hausdorff kernel through @p score, then its limit: at or above the exact
 *  distance it keeps the bits, below it reports something past the limit, on sizes around the edge
 *  of every tile. */
template <typename scalar_type_, nk_kernel_kind_t kind_, typename pack_size_type_, typename pack_type_,
          typename pack_normalized_type_, typename score_type_>
error_stats_t test_shapes_packed(pack_size_type_ pack_size, pack_type_ pack, pack_normalized_type_ pack_normalized,
                                 score_type_ const &score) {
    using distance_t = typename scalar_type_::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    raw_distance_t const infinity = distance_t::positive_infinity().raw_;
    auto const call = [&](nk::shapes_packed<scalar_type_> const &rows, nk::shapes_packed<scalar_type_> const &columns,
                          raw_distance_t *results, nk_f32_t *rotations) {
        return score(rows.data(), rows.size(), columns.data(), columns.size(), results, rotations, infinity,
                     rows.max_points(), columns.max_points());
    };
    error_stats_t stats = test_shapes_kind<scalar_type_, kind_>(pack_size, pack, pack_normalized, call);

    // A stream apart from the one the extended test draws
    split_mix_generator_t generator(case_stream_key(1));
    nk::vector<scalar_type_> clouds[2];
    for (std::size_t points : {std::size_t(1), std::size_t(3), std::size_t(4), std::size_t(7), std::size_t(8),
                               std::size_t(9), std::size_t(31), std::size_t(33), std::size_t(64)}) {
        random_cloud<scalar_type_>(generator, points, 0, clouds[0]);
        random_cloud<scalar_type_>(generator, points + 1, 0, clouds[1]);
        auto const packs = pack_clouds(clouds, pack_size, pack, stats);
        void const *const first = packs[0], *const second = packs[1];
        raw_distance_t exact = 0, swapped = 0, bounded = 0;
        stats.expect_true(score(&first, 1, &second, 1, &exact, nullptr, infinity, points, points + 1) == nk_success_k,
                          "an unbounded pair failed");
        stats.expect_true(score(&second, 1, &first, 1, &swapped, nullptr, infinity, points + 1, points) == nk_success_k,
                          "a swapped pair failed");
        stats.expect_true(exact == swapped, "swapping the sides changed a distance");
        for (raw_distance_t limit : {raw_distance_t(0), exact / 4, exact / 2, exact, exact * 2}) {
            stats.expect_true(
                score(&first, 1, &second, 1, &bounded, nullptr, limit, points, points + 1) == nk_success_k,
                "a bounded pair failed");
            stats.expect_true(exact <= limit ? bounded == exact : bounded > limit,
                              "a limit changed a distance within it or admitted one past it");
        }
    }
    // A scaled copy puts the Hausdorff distance on the gap between radii, the header bound's edge
    if constexpr (kind_ == hausdorffs_k)
        for (std::size_t draw = 0; draw != 256; ++draw) {
            std::size_t const points = 1 + draw % 33;
            random_cloud<scalar_type_>(generator, points, 0, clouds[0]);
            resize_vector(clouds[1], points * 3);
            for (std::size_t i = 0; i != clouds[0].size_values(); ++i)
                clouds[1][i] = narrow<scalar_type_>(to_double(clouds[0][i]) * 1.25);
            auto const packs = pack_clouds(clouds, pack_size, pack, stats);
            void const *const first = packs[0], *const second = packs[1];
            raw_distance_t exact = 0, bounded = 0;
            stats.expect_true(score(&first, 1, &second, 1, &exact, nullptr, infinity, points, points) == nk_success_k,
                              "an unbounded pair failed");
            stats.expect_true(score(&first, 1, &second, 1, &bounded, nullptr, exact, points, points) == nk_success_k,
                              "a bounded pair failed");
            stats.expect_true(bounded == exact, "a limit equal to the distance changed it");
        }
    return stats;
}

/** Checks a Hausdorff kernel through @ref test_shapes_packed. */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename pack_normalized_type_,
          typename kernel_type_>
error_stats_t test_hausdorffs_packed(pack_size_type_ pack_size, pack_type_ pack, pack_normalized_type_ pack_normalized,
                                     kernel_type_ kernel) {
    using raw_distance_t = typename scalar_type_::shapes_distance_t::raw_t;
    auto const score = [&](void const *const *rows, std::size_t rows_count, void const *const *columns,
                           std::size_t columns_count, raw_distance_t *results, nk_f32_t *rotations,
                           raw_distance_t limit, std::size_t row_points, std::size_t column_points) {
        return kernel(rows, rows_count, columns, columns_count, row_points, column_points, results,
                      columns_count * sizeof(raw_distance_t), rotations, &limit, nullptr);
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
    auto const score = [&](void const *const *rows, std::size_t rows_count, void const *const *columns,
                           std::size_t columns_count, raw_distance_t *results, nk_f32_t *rotations,
                           raw_distance_t limit, std::size_t row_points, std::size_t column_points) {
        nk_workspace_t record;
        if (nk_status_t const status = workspace_query(row_points, column_points, &record, nullptr);
            status != nk_success_k)
            return status;
        auto workspace = make_vector<std::byte>(nk::max_of<nk_size_t>(record.fastest_bytes, 1));
        return kernel(rows, rows_count, columns, columns_count, row_points, column_points, results,
                      columns_count * sizeof(raw_distance_t), rotations, &limit, workspace.raw_values_data(),
                      record.fastest_bytes, nullptr);
    };
    error_stats_t stats = test_shapes_packed<scalar_type_, chamfers_k>(pack_size, pack, pack_normalized, score);

    // A stream apart from the one the extended test draws
    split_mix_generator_t generator(case_stream_key(2));
    nk::vector<scalar_type_> row_clouds[1], column_clouds[1];
    random_cloud<scalar_type_>(generator, test_run.settings.shape_points, 0, row_clouds[0]);
    random_cloud<scalar_type_>(generator, test_run.settings.shape_points / 2 + 2, 0, column_clouds[0]);
    auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
    auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
    nk_workspace_t record;
    stats.expect_status(workspace_query(rows.max_points(), columns.max_points(), &record, nullptr));
    auto workspace = make_vector<std::byte>(record.fastest_bytes + nk_default_alignment_k);
    raw_distance_t const limit = distance_t::positive_infinity().raw_;
    raw_distance_t result, fastest;
    nk_f32_t rotation[9];
    auto const launch = [&](void *memory, std::size_t bytes) {
        return kernel(rows.data(), 1, columns.data(), 1, rows.max_points(), columns.max_points(), &result,
                      sizeof(result), rotation, &limit, memory, bytes, nullptr);
    };
    stats.expect_status(launch(workspace.raw_values_data(), record.fastest_bytes));
    fastest = result;
    expect_workspace_sizes(stats, record, workspace.raw_values_data(), launch, [&] {
        stats.expect_true(std::memcmp(&result, &fastest, sizeof(result)) == 0, "a workspace size moved the distance");
    });
    stats.expect_true(launch(workspace.raw_values_data() + 8, record.fastest_bytes) == nk_misaligned_k,
                      "a misaligned workspace was not refused");
    // The host reads every pack, so one above its side's largest is refused
    stats.expect_true(kernel(rows.data(), 1, columns.data(), 1, rows.max_points() - 1, columns.max_points(), &result,
                             sizeof(result), rotation, &limit, workspace.raw_values_data(), record.fastest_bytes,
                             nullptr) == nk_unexpected_dimensions_k,
                      "a pack above its side's largest was accepted");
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
    using raw_distance_t = typename scalar_t::shapes_distance_t::raw_t;
    auto const call_with = [&](nk::shapes_packed<scalar_type_> const &rows,
                               nk::shapes_packed<scalar_type_> const &columns, raw_distance_t *results,
                               nk_f32_t *rotations, void *workspace, nk_size_t bytes) {
        return kernel(rows.data(), rows.size(), columns.data(), columns.size(), rows.max_points(), columns.max_points(),
                      results, columns.size() * sizeof(raw_distance_t), rotations, workspace, bytes, nullptr);
    };
    auto const call = [&](nk::shapes_packed<scalar_type_> const &rows, nk::shapes_packed<scalar_type_> const &columns,
                          raw_distance_t *results, nk_f32_t *rotations) {
        nk_workspace_t record;
        if (nk_status_t const status = workspace_query(rows.max_points(), columns.max_points(), &record, nullptr);
            status != nk_success_k)
            return status;
        auto workspace = make_vector<std::byte>(nk::max_of<nk_size_t>(record.fastest_bytes, 1));
        return call_with(rows, columns, results, rotations, workspace.raw_values_data(), record.fastest_bytes);
    };
    error_stats_t stats = test_shapes_kind<scalar_t, kind_>(pack_size, pack, pack_normalized, call);

    // A stream apart from the one the extended test draws
    split_mix_generator_t generator(case_stream_key(1));
    nk::vector<scalar_t> row_clouds[1], column_clouds[1];
    random_cloud<scalar_t>(generator, test_run.settings.shape_points, 0, row_clouds[0]);
    random_cloud<scalar_t>(generator, test_run.settings.shape_points / 2 + 2, 0, column_clouds[0]);
    auto const rows = pack_clouds(row_clouds, pack_size, pack, stats);
    auto const columns = pack_clouds(column_clouds, pack_size, pack, stats);
    nk_workspace_t record;
    stats.expect_status(workspace_query(rows.max_points(), columns.max_points(), &record, nullptr));
    auto workspace = make_vector<std::byte>(record.fastest_bytes + nk_default_alignment_k);
    raw_distance_t result, fastest;
    nk_f32_t rotation[9];
    auto const launch = [&](void *memory, std::size_t bytes) {
        return call_with(rows, columns, &result, rotation, memory, bytes);
    };
    stats.expect_status(launch(workspace.raw_values_data(), record.fastest_bytes));
    fastest = result;
    expect_workspace_sizes(stats, record, workspace.raw_values_data(), launch, [&] {
        stats.expect_true(std::memcmp(&result, &fastest, sizeof(result)) == 0, "a workspace size moved the distance");
    });
    stats.expect_true(launch(workspace.raw_values_data() + 8, record.fastest_bytes) == nk_misaligned_k,
                      "a misaligned workspace was not refused");
    // The host reads every pack, so one above its side's largest is refused
    stats.expect_true(
        kernel(rows.data(), 1, columns.data(), 1, rows.max_points() - 1, columns.max_points(), &result, sizeof(result),
               rotation, workspace.raw_values_data(), record.fastest_bytes, nullptr) == nk_unexpected_dimensions_k,
        "a pack above its side's largest was accepted");
    // A grid of empty clouds scores zero on the workspace sized for them
    nk::vector<scalar_t> empty_clouds[2];
    auto const empties = pack_clouds(empty_clouds, pack_size, pack, stats);
    nk_workspace_t empty_record;
    stats.expect_status(workspace_query(0, 0, &empty_record, nullptr));
    raw_distance_t empty_results[4] = {-1, -1, -1, -1};
    nk_f32_t empty_rotations[36];
    if (stats.expect_status(call_with(empties, empties, empty_results, empty_rotations, workspace.raw_values_data(),
                                      empty_record.fastest_bytes)))
        stats.expect_true(
            empty_results[0] == 0 && empty_results[1] == 0 && empty_results[2] == 0 && empty_results[3] == 0,
            "a grid of empty clouds did not score zero");
    return stats;
}

/** Kabsch RMSD and rotation of @p b onto @p a, matched by index, in @p reference_type_. */
template <typename reference_type_, typename scalar_type_>
reference_type_ kabsch_reference(nk::vector<scalar_type_> const &a, nk::vector<scalar_type_> const &b,
                                 reference_type_ *rotation) {
    std::size_t const n = a.size_values() / 3;
    reference_type_ const count(to_double(n));
    reference_type_ a_centroid[3] {}, b_centroid[3] {}, cross[9] {};
    auto const at = [](nk::vector<scalar_type_> const &cloud, std::size_t i, std::size_t axis) {
        return reference_type_(to_double(cloud[i * 3 + axis]));
    };
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t axis = 0; axis != 3; ++axis)
            a_centroid[axis] = a_centroid[axis] + at(a, i, axis), b_centroid[axis] = b_centroid[axis] + at(b, i, axis);
    for (std::size_t axis = 0; axis != 3; ++axis)
        a_centroid[axis] = a_centroid[axis] / count, b_centroid[axis] = b_centroid[axis] / count;
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t b_axis = 0; b_axis != 3; ++b_axis)
            for (std::size_t a_axis = 0; a_axis != 3; ++a_axis)
                cross[b_axis * 3 + a_axis] = cross[b_axis * 3 + a_axis] + (at(b, i, b_axis) - b_centroid[b_axis]) *
                                                                              (at(a, i, a_axis) - a_centroid[a_axis]);
    reference_type_ svd_u[9], svd_v[9];
    svd3x3_(cross, svd_u, svd_v);
    rotation_from_svd_(svd_u, svd_v, rotation);
    if (det3x3_(rotation) < reference_type_(0.0)) {
        for (std::size_t row = 0; row != 3; ++row) svd_v[row * 3 + 2] = reference_type_(0.0) - svd_v[row * 3 + 2];
        rotation_from_svd_(svd_u, svd_v, rotation);
    }
    reference_type_ sum {};
    for (std::size_t i = 0; i != n; ++i)
        for (std::size_t row = 0; row != 3; ++row) {
            reference_type_ residual = at(a, i, row) - a_centroid[row];
            for (std::size_t column = 0; column != 3; ++column)
                residual = residual - rotation[row * 3 + column] * (at(b, i, column) - b_centroid[column]);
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
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::uniform_real_distribution<nk_f64_t> shift(-4, 4);
    std::size_t const n = test_run.settings.shape_points;
    // Lattice points may coincide or sit close, where noise lets a swapped plan beat the identity
    auto const closest_pair_distance = [n](nk::vector<scalar_t> const &cloud) {
        nk_f64_t closest = std::numeric_limits<nk_f64_t>::infinity();
        for (std::size_t i = 0; i != n; ++i)
            for (std::size_t k = i + 1; k != n; ++k) {
                nk_f64_t squared = 0;
                for (std::size_t axis = 0; axis != 3; ++axis) {
                    nk_f64_t const difference = to_double(cloud[i * 3 + axis]) - to_double(cloud[k * 3 + axis]);
                    squared += difference * difference;
                }
                closest = nk::min_of(closest, squared);
            }
        return std::sqrt(closest);
    };
    nk::vector<scalar_t> clouds[2];
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();) {
        stretched_cloud<scalar_t>(generator, n, clouds[0]);
        nk_f64_t const noise = nk::min_of(std::ldexp(1.0, -7), closest_pair_distance(clouds[0]) / 32);
        nk::f64_t quaternion[4], rotation_matrix[9], length = 0;
        for (nk::f64_t &value : quaternion) value = normal(generator), length = length + value * value;
        for (nk::f64_t &value : quaternion) value = value / square_root_reference(length);
        quaternion_to_mat3x3_(quaternion, rotation_matrix);
        nk_f64_t motion[9];
        for (std::size_t i = 0; i != 9; ++i) motion[i] = rotation_matrix[i];
        nk_f64_t const translation[3] = {shift(generator), shift(generator), shift(generator)};
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        mapped_cloud(
            clouds[0], order,
            [&](nk_f64_t x, nk_f64_t y, nk_f64_t z) {
                std::array<nk_f64_t, 3> image;
                for (std::size_t axis = 0; axis != 3; ++axis)
                    image[axis] = motion[axis * 3 + 0] * x + motion[axis * 3 + 1] * y + motion[axis * 3 + 2] * z +
                                  translation[axis] + noise * normal(generator);
                return image;
            },
            clouds[1]);
        auto const packs = pack_clouds(clouds, pack_size, pack, stats);
        nk_workspace_t record;
        stats.expect_status(workspace_query(n, n, &record, nullptr));
        auto workspace = make_vector<std::byte>(record.fastest_bytes);
        typename distance_t::raw_t result;
        nk_f32_t rotation[9];
        if (!stats.expect_status(kernel(packs.data(), 1, packs.data() + 1, 1, n, n, &result, sizeof(result), rotation,
                                        workspace.raw_values_data(), record.fastest_bytes, nullptr)))
            continue;

        reference_t reference_rotation[9];
        reference_t const reference = kabsch_reference(clouds[0], clouds[1], reference_rotation);
        shapes_reference_cloud_<reference_t> const a = shapes_pack_reference<scalar_t, reference_t, pack_k>(
            clouds[0].raw_values_data(), n);
        shapes_reference_cloud_<reference_t> const b = shapes_pack_reference<scalar_t, reference_t, pack_k>(
            clouds[1].raw_values_data(), n);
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
nk_f64_t centroid_spread(nk::vector<scalar_type_> const &frame) noexcept {
    std::size_t const n = frame.size_values() / 3;
    if (!n) return 0;
    nk_f64_t centroid[3] = {0, 0, 0}, sum = 0;
    for (std::size_t i = 0; i != n * 3; ++i) centroid[i % 3] += to_double(frame[i]) / n;
    for (std::size_t i = 0; i != n * 3; ++i) {
        nk_f64_t const delta = to_double(frame[i]) - centroid[i % 3];
        sum += delta * delta;
    }
    return std::sqrt(sum / n);
}

/** The largest magnitude of a frame's coordinates. */
template <typename scalar_type_>
nk_f64_t largest_coordinate(nk::vector<scalar_type_> const &frame) noexcept {
    nk_f64_t largest = 0;
    for (std::size_t i = 0; i != frame.size_values(); ++i)
        largest = nk::max_of(largest, std::fabs(to_double(frame[i])));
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
    nk_f64_t const input_roundoff = std::ldexp(1.0, -static_cast<int>(scalar_type_::mantissa_bits()) - 1);
    if constexpr (std::is_same_v<scalar_type_, f16_t>) {
        nk_f64_t const ssd_error = nk_rmsds_error_bound(nk_f16_k, n).magnitude * spread * spread;
        nk_f64_t const root_error = rmsd > 0 ? nk::min_of(std::sqrt(ssd_error), ssd_error / rmsd)
                                             : std::sqrt(ssd_error);
        return input_roundoff * spread + root_error;
    }
    else {
        nk_f64_t const wide_roundoff = std::ldexp(1.0, -53);
        return input_roundoff * spread + (n + 2) * wide_roundoff * largest +
               2 * nk_rmsds_error_bound(scalar_type_::dtype(), n).magnitude * spread;
    }
}

/**
 *  @brief Checks a superposed RMSD kernel over shape packs against Kabsch in the reference type.
 *
 *  Unrelated frames, every other trial far from the origin, and rigid motions of one frame with
 *  noise compare within @ref rmsd_error_bound. Empty frames score zero, and the kernel refuses
 *  frames of other sizes.
 */
template <typename scalar_type_, typename pack_size_type_, typename pack_type_, typename kernel_type_>
error_stats_t test_rmsds_packed(pack_size_type_ pack_size, pack_type_ pack, kernel_type_ kernel) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_t>;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::uniform_real_distribution<nk_f64_t> shift(-4, 4);
    std::size_t const n = test_run.settings.shape_points;
    auto const run = [&](nk::shapes_packed<scalar_type_> const &rows, nk::shapes_packed<scalar_type_> const &columns,
                         std::vector<raw_distance_t> &results) {
        results.assign(rows.size() * columns.size(), raw_distance_t(-1));
        return kernel(rows.data(), rows.size(), columns.data(), columns.size(), rows.max_points(), columns.max_points(),
                      results.data(), columns.size() * sizeof(raw_distance_t), nullptr);
    };
    // A reference reads frames reference_scale times smaller where it would overflow near the range
    // The RMSD of two frames by the reference, and its bound
    auto const judged = [&](nk::vector<scalar_t> const &row_frame, nk::vector<scalar_t> const &column_frame) {
        reference_t rotation[9];
        reference_t const reference = kabsch_reference(row_frame, column_frame, rotation);
        nk_f64_t const spread = centroid_spread(row_frame) + centroid_spread(column_frame);
        nk_f64_t const largest = largest_coordinate(row_frame) + largest_coordinate(column_frame);
        std::size_t const points = row_frame.size_values() / 3;
        return std::pair {reference, rmsd_error_bound<scalar_t>(points, to_double(reference), spread, largest)};
    };
    auto const check_pair = [&](nk::vector<scalar_t> const &row_frame, nk::vector<scalar_t> const &column_frame,
                                raw_distance_t result, nk_f64_t reference_scale = 1) {
        auto const [reference, bound] = judged(row_frame, column_frame);
        stats.accumulate_bounded(distance_t::from_raw(result), reference * reference_t(reference_scale),
                                 reference_scale * bound);
    };
    std::vector<raw_distance_t> results;

    // Empty frames score zero, an empty grid succeeds, and frames of other sizes are refused
    {
        nk::vector<scalar_t> empty[2], mixed[2];
        random_cloud<scalar_t>(generator, n, 0, mixed[0]);
        random_cloud<scalar_t>(generator, n + 1, 0, mixed[1]);
        auto const empty_packs = pack_clouds(empty, pack_size, pack, stats);
        auto const mixed_packs = pack_clouds(mixed, pack_size, pack, stats);
        if (stats.expect_status(run(empty_packs, empty_packs, results)))
            stats.expect_true(std::all_of(results.begin(), results.end(), [](raw_distance_t r) { return r == 0; }),
                              "empty frames score above zero");
        stats.expect_true(run(nk::shapes_packed<scalar_t> {}, mixed_packs, results) == nk_success_k,
                          "an empty grid failed");
        stats.expect_true(run(mixed_packs, mixed_packs, results) == nk_unexpected_dimensions_k,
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
            for (std::size_t i = 0; i != points; ++i)
                for (std::size_t axis = 0; axis != 3; ++axis)
                    frame[i * 3 + axis] = narrow<scalar_t>(offset + line_steps[i] * direction[axis]);
            return frame;
        };
        nk_f64_t const first[3] = {0.48, 0.6, 0.64}, second[3] = {0, 0.6, 0.8};
        nk::vector<scalar_t> row_lines[1], column_lines[2];
        row_lines[0] = line(first, 0, steps);
        column_lines[0] = line(second, 64, steps), column_lines[1] = line(second, 3, fresh_steps);
        auto const rows = pack_clouds(row_lines, pack_size, pack, stats);
        auto const columns = pack_clouds(column_lines, pack_size, pack, stats);
        if (stats.expect_status(run(rows, columns, results)))
            for (std::size_t column = 0; column != columns.size(); ++column)
                check_pair(row_lines[0], column_lines[column], results[column]);
    }

    // Each special value sits in the row or the column frame, read up to its count: a NaN or an
    // infinite coordinate read scores NaN, and finite extremes score finite within the bound
    for (special_case_t const &sweep : special_cases()) {
        nk::vector<scalar_t> buffers[2], frames[2];
        if (!fill_special_clouds(generator, sweep, buffers)) continue;
        std::size_t const points = special_cloud_points(sweep);
        std::span<scalar_t const> const read[2] = {{buffers[0].values_data(), points * 3},
                                                   {buffers[1].values_data(), points * 3}};
        auto const rows = nk::shapes_packed<scalar_t>::make(std::span(read, 1), {}, pack_size, pack);
        auto const columns = nk::shapes_packed<scalar_t>::make(std::span(read + 1, 1), {}, pack_size, pack);
        if (!stats.expect_status(rows.status) || !stats.expect_status(columns.status) ||
            !stats.expect_status(run(rows.value, columns.value, results)))
            continue;
        nk_f64_t const reference_scale = special_reference_clouds(read, frames);
        nk_f64_t expected = std::numeric_limits<nk_f64_t>::quiet_NaN(), bound = 0;
        if (!std::isnan(reference_scale)) {
            auto const [reference, reference_bound] = judged(frames[0], frames[1]);
            expected = to_double(reference) * reference_scale, bound = reference_bound * reference_scale;
        }
        if (!special_value_holds(distance_t::from_raw(results[0]), expected, bound))
            report_special_failure("rmsds", sweep, 0, to_double(distance_t::from_raw(results[0])), expected);
    }

    // Lines in f64's top binade, symmetric and lopsided, score zero against themselves, with the
    // largest coordinate standing in for the spread their squares overflow
    if constexpr (std::is_same_v<scalar_t, f64_t>) {
        nk_f64_t const lines[2][3] = {{-0x1p1023, 0x1p1023, 0}, {-0x1.cp1023, 0x1.cp1023, 0x1.cp1023}};
        for (std::size_t index = 0; index != 2; ++index) {
            std::size_t const points = index ? 3 : 2;
            nk::vector<scalar_t> frames[1] = {make_vector<scalar_t>(points * 3)};
            for (std::size_t i = 0; i != points * 3; ++i)
                frames[0][i] = narrow<scalar_t>(i % 3 ? 0 : lines[index][i / 3]);
            auto const packs = pack_clouds(frames, pack_size, pack, stats);
            nk_f64_t const largest = std::fabs(lines[index][1]);
            if (stats.expect_status(run(packs, packs, results)))
                stats.accumulate_bounded(distance_t::from_raw(results[0]), 0,
                                         rmsd_error_bound<scalar_t>(points, 0, largest, largest));
        }
    }

    nk::vector<scalar_t> row_frames[2], column_frames[3], reference_row_frames[2], reference_column_frames[3];
    nk::vector<scalar_t> bases[1], moved[1];
    std::size_t trial = 0;
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead(); ++trial) {
        nk_f64_t const offset = trial % 2 ? 0 : 64;
        for (nk::vector<scalar_t> &frame : row_frames) random_cloud<scalar_t>(generator, n, offset, frame);
        for (nk::vector<scalar_t> &frame : column_frames) random_cloud<scalar_t>(generator, n, offset, frame);
        // Every third trial moves the first row and two columns near the type's range, and the rest
        // 2⁴⁴ less where Kabsch's fourth powers overflow the reference, which reads them all back
        nk_f64_t reference_scale = 1;
        if (trial % 3 == 2) {
            nk_f64_t const power = range_power<scalar_t>({&row_frames[0], &column_frames[0], &column_frames[1]});
            for (nk::vector<scalar_t> *frame : {&row_frames[0], &column_frames[0], &column_frames[1]})
                scaled_cloud(*frame, power, *frame);
            if constexpr (!std::is_same_v<scalar_t, f16_t>) {
                reference_scale = power / 0x1p44;
                for (nk::vector<scalar_t> *frame : {&row_frames[1], &column_frames[2]})
                    scaled_cloud(*frame, reference_scale, *frame);
            }
        }
        for (std::size_t index = 0; index != std::size(row_frames); ++index)
            scaled_cloud(row_frames[index], 1 / reference_scale, reference_row_frames[index]);
        for (std::size_t index = 0; index != std::size(column_frames); ++index)
            scaled_cloud(column_frames[index], 1 / reference_scale, reference_column_frames[index]);
        auto const rows = pack_clouds(row_frames, pack_size, pack, stats);
        auto const columns = pack_clouds(column_frames, pack_size, pack, stats);
        if (!stats.expect_status(run(rows, columns, results))) continue;
        for (std::size_t row = 0; row != rows.size(); ++row)
            for (std::size_t column = 0; column != columns.size(); ++column)
                check_pair(reference_row_frames[row], reference_column_frames[column],
                           results[row * columns.size() + column], reference_scale);

        // Rigid motions of one frame, with noise well below its spread, align to nearly zero
        random_cloud<scalar_t>(generator, n, offset, bases[0]);
        nk::f64_t quaternion[4], turn[9], length = 0;
        for (nk::f64_t &value : quaternion) value = normal(generator), length = length + value * value;
        for (nk::f64_t &value : quaternion) value = value / square_root_reference(length);
        quaternion_to_mat3x3_(quaternion, turn);
        nk_f64_t const translation[3] = {shift(generator), shift(generator), shift(generator)};
        nk_f64_t const noise = std::ldexp(centroid_spread(bases[0]), -10);
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        mapped_cloud(
            bases[0], order,
            [&](nk_f64_t x, nk_f64_t y, nk_f64_t z) {
                std::array<nk_f64_t, 3> image;
                for (std::size_t axis = 0; axis != 3; ++axis)
                    image[axis] = to_double(turn[axis * 3 + 0]) * x + to_double(turn[axis * 3 + 1]) * y +
                                  to_double(turn[axis * 3 + 2]) * z + translation[axis] + noise * normal(generator);
                return image;
            },
            moved[0]);
        auto const base_packs = pack_clouds(bases, pack_size, pack, stats);
        auto const moved_packs = pack_clouds(moved, pack_size, pack, stats);
        if (stats.expect_status(run(base_packs, moved_packs, results))) check_pair(bases[0], moved[0], results[0]);
    }
    return stats;
}

/**
 *  @brief Checks that a copy of a cloud with tied eigenvalues packs into its frame up to 8 flips.
 *
 *  A tetrahedron, methane and a cube tie all three eigenvalues and benzene ties a plane. Random
 *  clouds whitened to a tied sphere or plane join them but for @c f16, whose rounding leaves their
 *  weakest harmonics within reach of the tolerance. Every turned, moved and noisy copy scores
 *  within its displacement under the best flip, which a frame turned within a tied plane misses by
 *  a share of the radius, and its RMSD stays within @ref rmsd_error_bound.
 */
template <typename scalar_type_>
error_stats_t test_shapes_ties(typename scalar_type_::shapes_pack_size_kernel_t pack_size,
                               typename scalar_type_::shapes_pack_kernel_t pack,
                               typename scalar_type_::rmsds_packed_kernel_t rmsds) {
    using scalar_t = scalar_type_;
    using distance_t = typename scalar_t::shapes_distance_t;
    using raw_distance_t = typename distance_t::raw_t;
    using reference_t = reference_for<scalar_t>;

    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    std::normal_distribution<nk_f64_t> normal(0, 1);
    std::uniform_real_distribution<nk_f64_t> shift(-3, 3), noise(-1e-8, 1e-8);
    nk_f64_t const roundoff = half_ulp<distance_t>(1.0);

    auto const cloud_of = [](std::vector<nk_f64_t> const &coordinates) {
        auto cloud = make_vector<scalar_t>(coordinates.size());
        for (std::size_t i = 0; i != coordinates.size(); ++i) cloud[i] = narrow<scalar_t>(coordinates[i]);
        return cloud;
    };
    // Centered columns orthonormalized and scaled back to unit spread make the covariance 𝐼 / 3
    auto const whitened = [&](std::size_t points, nk_f64_t last_axis_stretch) {
        nk::vector<nk_f64_t> columns = make_vector<nk_f64_t>(points * 3);
        for (nk_f64_t &value : columns) value = normal(generator);
        for (std::size_t axis = 0; axis != 3; ++axis) {
            nk_f64_t *column = &columns[axis * points];
            nk_f64_t mean = std::accumulate(column, column + points, 0.0) / points;
            for (std::size_t i = 0; i != points; ++i) column[i] -= mean;
            for (std::size_t previous = 0; previous != axis; ++previous) {
                nk_f64_t const *other = &columns[previous * points];
                nk_f64_t const overlap = std::inner_product(column, column + points, other, 0.0);
                for (std::size_t i = 0; i != points; ++i) column[i] -= overlap * other[i];
            }
            nk_f64_t const length = std::sqrt(std::inner_product(column, column + points, column, 0.0));
            for (std::size_t i = 0; i != points; ++i) column[i] *= std::sqrt(points / 3.0) / length;
        }
        std::vector<nk_f64_t> coordinates(points * 3);
        for (std::size_t i = 0; i != points; ++i)
            for (std::size_t axis = 0; axis != 3; ++axis)
                coordinates[i * 3 + axis] = columns[axis * points + i] * (axis == 2 ? last_axis_stretch : 1.0);
        return cloud_of(coordinates);
    };
    nk_f64_t const methane = 1.09 / std::sqrt(3.0);
    nk::vector<scalar_t> clouds[6];
    std::size_t clouds_count = 0;
    clouds[clouds_count++] = cloud_of({1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1});
    clouds[clouds_count++] = cloud_of({0, 0, 0, methane, methane, methane, methane, -methane, -methane, -methane,
                                       methane, -methane, -methane, -methane, methane});
    clouds[clouds_count++] = cloud_of(
        {-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1});
    {
        std::vector<nk_f64_t> benzene;
        for (std::size_t atom = 0; atom != 6; ++atom)
            for (nk_f64_t radius : {1.39, 2.48}) {
                nk_f64_t const angle = atom * std::acos(-1.0) / 3;
                benzene.insert(benzene.end(), {radius * std::cos(angle), radius * std::sin(angle), 0});
            }
        clouds[clouds_count++] = cloud_of(benzene);
    }
    if constexpr (!std::is_same_v<scalar_t, f16_t>)
        clouds[clouds_count++] = whitened(test_run.settings.shape_points, 1),
        clouds[clouds_count++] = whitened(test_run.settings.shape_points, 0.5);

    // A pack's points, as its public centroid, frame 𝑄 and scale place the raw cloud
    auto const packed_points = [](void const *packed, nk::vector<scalar_t> const &cloud) {
        using constant_t = typename scalar_t::shapes_distance_t;
        constant_t centroid[3], frame[4], scale;
        std::vector<nk_f64_t> points(cloud.size_values(), std::numeric_limits<nk_f64_t>::quiet_NaN());
        if (nk::failed(nk::shapes_packed_shape<scalar_t>(packed, nullptr, centroid, frame, &scale, nullptr, nullptr,
                                                         nk::default_capabilities())))
            return points;
        nk::f64_t quaternion[4], rotation[9];
        for (std::size_t i = 0; i != 4; ++i) quaternion[i] = nk::f64_t(to_double(frame[i]));
        quaternion_to_mat3x3_(quaternion, rotation);
        for (std::size_t i = 0; i != points.size() / 3; ++i)
            for (std::size_t row = 0; row != 3; ++row) {
                nk_f64_t sum = 0;
                for (std::size_t axis = 0; axis != 3; ++axis)
                    sum += to_double(rotation[row * 3 + axis]) *
                           (to_double(cloud[i * 3 + axis]) - to_double(centroid[axis]));
                points[i * 3 + row] = sum / to_double(scale);
            }
        return points;
    };
    // The larger of the Chamfer and Hausdorff distances between two packs, least over the 8 flips
    auto const flip_distance = [&](void const *a_packed, nk::vector<scalar_t> const &a_cloud, void const *b_packed,
                                   nk::vector<scalar_t> const &b_cloud, std::size_t points) {
        std::vector<nk_f64_t> const a_points = packed_points(a_packed, a_cloud);
        std::vector<nk_f64_t> const b_points = packed_points(b_packed, b_cloud);
        auto const packed_point = [&](std::vector<nk_f64_t> const *side, std::size_t point, std::size_t axis) {
            return (*side)[point * 3 + axis];
        };
        std::vector<nk_f64_t> const *a = &a_points, *b = &b_points;
        nk_f64_t least = std::numeric_limits<nk_f64_t>::infinity();
        for (unsigned flip = 0; flip != 8; ++flip) {
            nk_f64_t sum = 0, maximum = 0;
            for (std::vector<nk_f64_t> const *outer : {a, b})
                for (std::size_t i = 0; i != points; ++i) {
                    nk_f64_t nearest = std::numeric_limits<nk_f64_t>::infinity();
                    for (std::size_t j = 0; j != points; ++j) {
                        nk_f64_t squared = 0;
                        for (std::size_t axis = 0; axis != 3; ++axis) {
                            nk_f64_t const sign = (flip >> axis) & 1 ? -1 : 1;
                            nk_f64_t const difference = outer == a
                                                            ? packed_point(a, i, axis) - sign * packed_point(b, j, axis)
                                                            : sign * packed_point(b, i, axis) -
                                                                  packed_point(a, j, axis);
                            squared += difference * difference;
                        }
                        nearest = nk::min_of(nearest, squared);
                    }
                    sum += std::sqrt(nearest), maximum = nk::max_of(maximum, std::sqrt(nearest));
                }
            least = nk::min_of(least, nk::max_of(sum / (2 * points), maximum));
        }
        return least;
    };

    std::vector<raw_distance_t> results(1);
    nk::vector<scalar_t> originals[1], copies[1];
    for (deadline_t const deadline = test_run.settings.deadline(); deadline.ahead();)
        for (nk::vector<scalar_t> const &cloud : std::span(clouds, clouds_count)) {
            std::size_t const points = cloud.size_values() / 3;
            nk::f64_t quaternion[4], turn[9], length = 0;
            for (nk::f64_t &value : quaternion) value = normal(generator), length = length + value * value;
            for (nk::f64_t &value : quaternion) value = value / square_root_reference(length);
            quaternion_to_mat3x3_(quaternion, turn);
            nk_f64_t const translation[3] = {shift(generator), shift(generator), shift(generator)};
            std::vector<std::size_t> order(points);
            std::iota(order.begin(), order.end(), 0);
            mapped_cloud(
                cloud, order, [](nk_f64_t x, nk_f64_t y, nk_f64_t z) { return std::array<nk_f64_t, 3> {x, y, z}; },
                originals[0]);
            mapped_cloud(
                cloud, order,
                [&](nk_f64_t x, nk_f64_t y, nk_f64_t z) {
                    std::array<nk_f64_t, 3> image;
                    for (std::size_t axis = 0; axis != 3; ++axis)
                        image[axis] = to_double(turn[axis * 3 + 0]) * x + to_double(turn[axis * 3 + 1]) * y +
                                      to_double(turn[axis * 3 + 2]) * z + translation[axis] + noise(generator);
                    return image;
                },
                copies[0]);
            auto const original_packs = pack_clouds(originals, pack_size, pack, stats);
            auto const copy_packs = pack_clouds(copies, pack_size, pack, stats);
            nk_f64_t const radius = largest_coordinate(cloud) * std::sqrt(3.0);
            nk_f64_t const largest_input = largest_coordinate(copies[0]);
            // The copy's noise and input rounding, then each side's packing, a few times over for
            // the harmonics that turn the tied plane
            nk_f64_t const displacement = std::sqrt(3.0) * (1e-8 + half_ulp<scalar_t>(largest_input) +
                                                            2 * half_ulp<scalar_t>(radius)) +
                                          64 * roundoff * (radius + largest_input);
            stats.expect_true(
                flip_distance(original_packs[0], originals[0], copy_packs[0], copies[0], points) <= 64 * displacement,
                "a copy of a tied cloud packs into another frame");
            if (stats.expect_status(rmsds(original_packs.data(), 1, copy_packs.data(), 1, points, points,
                                          results.data(), sizeof(raw_distance_t), nullptr))) {
                reference_t rotation[9];
                reference_t const reference = kabsch_reference(originals[0], copies[0], rotation);
                nk_f64_t const spread = centroid_spread(originals[0]) + centroid_spread(copies[0]);
                nk_f64_t const largest = largest_coordinate(originals[0]) + largest_coordinate(copies[0]);
                stats.accumulate_bounded(distance_t::from_raw(results[0]), reference,
                                         rmsd_error_bound<scalar_t>(points, to_double(reference), spread, largest));
            }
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
    run_kernel_case("nk_rmsds_packed_f64_neon", test_rmsds_packed<f64_t>, neon, dispatched_pack_size<f64_t>,
                    dispatched_pack<f64_t>, nk_rmsds_packed_f64_neon);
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
    run_kernel_case("nk_rmsds_packed_f64_haswell", test_rmsds_packed<f64_t>, haswell, dispatched_pack_size<f64_t>,
                    dispatched_pack<f64_t>, nk_rmsds_packed_f64_haswell);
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
    run_kernel_case("nk_rmsds_packed_f64_skylake", test_rmsds_packed<f64_t>, skylake, dispatched_pack_size<f64_t>,
                    dispatched_pack<f64_t>, nk_rmsds_packed_f64_skylake);
    run_kernel_case("nk_rmsds_packed_f32_skylake", test_rmsds_packed<f32_t>, skylake, nk_shapes_pack_size_f32_skylake,
                    nk_shapes_pack_f32_skylake, nk_rmsds_packed_f32_skylake);
    run_kernel_case("nk_rmsds_packed_f16_skylake", test_rmsds_packed<f16_t>, skylake, nk_shapes_pack_size_f16_skylake,
                    nk_shapes_pack_f16_skylake, nk_rmsds_packed_f16_skylake);
    run_kernel_case("nk_hausdorffs_packed_f64_skylake", test_hausdorffs_packed<f64_t>, skylake,
                    dispatched_pack_size<f64_t>, dispatched_pack<f64_t>, dispatched_pack_normalized<f64_t>,
                    nk_hausdorffs_packed_f64_skylake);
    run_kernel_case("nk_hausdorffs_packed_f32_skylake", test_hausdorffs_packed<f32_t>, skylake,
                    nk_shapes_pack_size_f32_skylake, nk_shapes_pack_f32_skylake, nk_shapes_pack_normalized_f32_skylake,
                    nk_hausdorffs_packed_f32_skylake);
    run_kernel_case("nk_hausdorffs_packed_f16_skylake", test_hausdorffs_packed<f16_t>, skylake,
                    nk_shapes_pack_size_f16_skylake, nk_shapes_pack_f16_skylake, nk_shapes_pack_normalized_f16_skylake,
                    nk_hausdorffs_packed_f16_skylake);
    run_kernel_case("nk_chamfers_packed_f64_skylake", test_chamfers_packed<f64_t>, skylake, dispatched_pack_size<f64_t>,
                    dispatched_pack<f64_t>, dispatched_pack_normalized<f64_t>, nk_chamfers_packed_workspace_f64_skylake,
                    nk_chamfers_packed_f64_skylake);
    run_kernel_case("nk_chamfers_packed_f32_skylake", test_chamfers_packed<f32_t>, skylake,
                    nk_shapes_pack_size_f32_skylake, nk_shapes_pack_f32_skylake, nk_shapes_pack_normalized_f32_skylake,
                    nk_chamfers_packed_workspace_f32_skylake, nk_chamfers_packed_f32_skylake);
    run_kernel_case("nk_chamfers_packed_f16_skylake", test_chamfers_packed<f16_t>, skylake,
                    nk_shapes_pack_size_f16_skylake, nk_shapes_pack_f16_skylake, nk_shapes_pack_normalized_f16_skylake,
                    nk_chamfers_packed_workspace_f16_skylake, nk_chamfers_packed_f16_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f64_t, wassersteinprocrustes_k>(nk_wassersteinprocrustes_packed_f64_skylake)",
        test_shapes_packed_workspace<f64_t, wassersteinprocrustes_k>, skylake, dispatched_pack_size<f64_t>,
        dispatched_pack<f64_t>, dispatched_pack_normalized<f64_t>,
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
                    skylake, dispatched_pack_size<f64_t>, dispatched_pack<f64_t>,
                    nk_wassersteinprocrustes_packed_workspace_f64_skylake, nk_wassersteinprocrustes_packed_f64_skylake);
    run_kernel_case("test_shapes_kabsch<f32_t>(nk_wassersteinprocrustes_packed_f32_skylake)", test_shapes_kabsch<f32_t>,
                    skylake, nk_shapes_pack_size_f32_skylake, nk_shapes_pack_f32_skylake,
                    nk_wassersteinprocrustes_packed_workspace_f32_skylake, nk_wassersteinprocrustes_packed_f32_skylake);
    run_kernel_case("test_shapes_kabsch<f16_t>(nk_wassersteinprocrustes_packed_f16_skylake)", test_shapes_kabsch<f16_t>,
                    skylake, nk_shapes_pack_size_f16_skylake, nk_shapes_pack_f16_skylake,
                    nk_wassersteinprocrustes_packed_workspace_f16_skylake, nk_wassersteinprocrustes_packed_f16_skylake);
    run_kernel_case(
        "test_shapes_packed_workspace<f64_t, gromovwassersteins_k>(nk_gromovwassersteins_packed_f64_skylake)",
        test_shapes_packed_workspace<f64_t, gromovwassersteins_k>, skylake, dispatched_pack_size<f64_t>,
        dispatched_pack<f64_t>, dispatched_pack_normalized<f64_t>, nk_gromovwassersteins_packed_workspace_f64_skylake,
        nk_gromovwassersteins_packed_f64_skylake);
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
    run_kernel_case("nk_rmsds_packed_f64_rvv", test_rmsds_packed<f64_t>, rvv, dispatched_pack_size<f64_t>,
                    dispatched_pack<f64_t>, nk_rmsds_packed_f64_rvv);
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
                    dispatched_pack_size<f64_t>, dispatched_pack<f64_t>, nk_rmsds_packed_f64_v128relaxed);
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
    run_kernel_case("nk_rmsds_packed_f64_powervsx", test_rmsds_packed<f64_t>, powervsx, dispatched_pack_size<f64_t>,
                    dispatched_pack<f64_t>, nk_rmsds_packed_f64_powervsx);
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
