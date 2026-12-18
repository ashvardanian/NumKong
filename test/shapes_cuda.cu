/**
 *  @file test/shapes_cuda.cu
 *  @author Ash Vardanian
 *  @date October 15, 2026
 *  @brief Chamfer, Hausdorff and RMSD exports over each vendor's baseline capability, on CUDA and,
 *      through an include CMake generates, on ROCm.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

/*  The warp packs and walkers come from the vendor's shapes header, whose exports the library
 *  already defines, so this unit switches them off. */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_ROCM
#define NUMKONG_TARGET_ROCM 0
#include "cross_device.hpp" // `test_rmsds_packed`, `test_shapes_flips`

#if NUMKONG_ARCH_CUDA_
#include "numkong/shapes/cuda.cuh" // `nk_shapes_pack_f16_cuda_`, `nk_chamfer_warp_packed_f16_cuda_`
#endif
#if NUMKONG_ARCH_ROCM_
#include "numkong/shapes/rocm.cuh" // `nk_shapes_pack_f16_rocm_`, `nk_chamfer_warp_packed_f16_rocm_`
#endif

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_
static constexpr nk_capability_t shapes_capability_k = nk_cap_cuda_k;
using shapes_stream_t = cudaStream_t;
#endif
#if NUMKONG_ARCH_ROCM_
static constexpr nk_capability_t shapes_capability_k = nk_cap_rocm_k;
using shapes_stream_t = hipStream_t;
#endif

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

/** One cloud packed by every lane of one warp through @p pack_ . */
template <typename raw_type_, auto pack_>
__global__ void warp_pack_kernel_(raw_type_ const *points, nk_size_t count, void *packed) {
    pack_(points, count, packed);
}

/** Each block's warp scores pair @c blockIdx.x through the warp walkers, the transport ones over
 *  its own equal share of @p scratch , and its lane 0 through the single-thread ones, leaving
 *  per pair Chamfer, Hausdorff, their single-thread twins, then Wasserstein-Procrustes and
 *  Gromov-Wasserstein in that order. */
template <typename distance_type_, auto chamfer_, auto hausdorff_, auto single_chamfer_, auto single_hausdorff_,
          auto procrustes_, auto gromov_>
__global__ void walkers_kernel_(void const *const *a_packed, void const *const *b_packed, std::span<nk::byte_t> scratch,
                                distance_type_ *scores) {
    unsigned const pair = blockIdx.x, lane = threadIdx.x;
    std::size_t const slot_bytes = scratch.size() / gridDim.x;
    nk::byte_t *own = scratch.data() + pair * slot_bytes;
    distance_type_ const limit = distance_type_(NUMKONG_F64_INF);
    distance_type_ const chamfer = chamfer_(a_packed[pair], b_packed[pair], limit, lane);
    distance_type_ const hausdorff = hausdorff_(a_packed[pair], b_packed[pair], limit, lane);
    distance_type_ const procrustes = procrustes_(a_packed[pair], b_packed[pair], own, nullptr, 0, 1, lane);
    distance_type_ const gromov = gromov_(a_packed[pair], b_packed[pair], own, nullptr, 0, 1, lane);
    if (lane != 0) return;
    scores[pair * 6 + 0] = chamfer, scores[pair * 6 + 1] = hausdorff;
    scores[pair * 6 + 2] = single_chamfer_(a_packed[pair], b_packed[pair], limit);
    scores[pair * 6 + 3] = single_hausdorff_(a_packed[pair], b_packed[pair], limit);
    scores[pair * 6 + 4] = procrustes, scores[pair * 6 + 5] = gromov;
}

/** The direct Chamfer and Hausdorff walkers, warp and single-thread, and the transport ones,
 *  between a finite cloud, clouds holding NaN, +Inf and -Inf, and an empty one: the finite cloud
 *  against itself scores zero within each kind's bound, every pair with a non-finite cloud is NaN,
 *  even against the empty cloud, and the empty cloud against the finite one is +Inf. Coincident
 *  clouds of 2 and 3 points, whose zero radii need the widest grid, score zero.
 *  @p walkers_ launches @c walkers_kernel_ over the pairs on the backend and synchronizes. */
template <typename scalar_type_, typename backend_type_, auto pack_, auto walkers_>
error_stats_t test_shapes_walkers() {
    using distance_t = typename scalar_type_::shapes_distance_t;
    error_stats_t stats(comparison_family_t::bounded_k);
    auto backend = make_backend<backend_type_>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const points = test_run.settings.shape_points;
    nk::vector<scalar_type_> coordinates = make_vector<scalar_type_>(4 * points * 3);
    fill_random(generator, coordinates);
    nk::tensor_span<scalar_type_, 3> const xyz {coordinates.values_data(), {4, points, 3}};
    xyz.operator[](1, 0, 1) = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::quiet_NaN());
    xyz.operator[](2, 0, 2) = narrow<scalar_type_>(std::numeric_limits<nk_f64_t>::infinity());
    xyz.operator[](3, 0, 0) = narrow<scalar_type_>(-std::numeric_limits<nk_f64_t>::infinity());
    std::vector<std::span<scalar_type_ const>> clouds = back_to_back_clouds(coordinates, 4, points);
    clouds.push_back({});
    nk::vector<scalar_type_> coincident = make_vector<scalar_type_>(3 * 3);
    for (std::size_t index = 0; index != 3 * 3; ++index)
        coincident[index] = narrow<scalar_type_>(static_cast<nk_f64_t>(index % 3) + 1);
    clouds.push_back({coincident.values_data(), 2 * 3}), clouds.push_back({coincident.values_data(), 3 * 3});
    std::size_t const finite = 0, empty = 4, two_coincident = 5, three_coincident = 6;
    std::size_t const pairs[][2] = {{finite, finite}, {two_coincident, three_coincident},
                                    {finite, 1},      {finite, 2},
                                    {finite, 3},      {1, finite},
                                    {empty, 1},       {2, empty},
                                    {empty, 3},       {empty, finite},
                                    {finite, empty}};
    std::vector<std::span<scalar_type_ const>> a_clouds, b_clouds;
    for (auto const &pair : pairs) a_clouds.push_back(clouds[pair[0]]), b_clouds.push_back(clouds[pair[1]]);
    auto const [a_packs, a_status] = device_packs<scalar_type_, pack_>(backend, a_clouds);
    auto const [b_packs, b_status] = device_packs<scalar_type_, pack_>(backend, b_clouds);
    if (!stats.expect_status(a_status) || !stats.expect_status(b_status)) return stats;
    auto results = make_vector<distance_t>(backend, std::size(pairs) * 6);
    nk::matrix_view<distance_t> const scores {results.values_data(), std::size(pairs), 6};
    if (!stats.expect_status(
            walkers_(backend, a_packs.data(), b_packs.data(), std::size(pairs), results.raw_values_data())))
        return stats;
    nk_f64_t const infinity = std::numeric_limits<nk_f64_t>::infinity();
    nk_f64_t const radius = shapes_packed_radius<scalar_type_>(a_packs[0]);
    nk_f64_t const procrustes_bound = shapes_distance_bound<scalar_type_, nk_kernel_wassersteinprocrustes_packed_k>(
        points, points, radius, radius, 0, 0);
    nk_f64_t const gromov_bound = shapes_distance_bound<scalar_type_, nk_kernel_gromovwassersteins_packed_k>(
        points, points, radius, radius, 0, 0);
    // Chamfer and Hausdorff bounds scale with the zero a cloud scores against itself
    for (std::size_t walker = 0; walker != 4; ++walker) stats.accumulate_bounded(scores.operator[](0, walker), 0.0, 0);
    stats.accumulate_bounded(scores.operator[](0, 4), 0.0, procrustes_bound),
        stats.accumulate_bounded(scores.operator[](0, 5), 0.0, gromov_bound);
    for (std::size_t walker = 0; walker != 6; ++walker) stats.accumulate_bounded(scores.operator[](1, walker), 0.0, 0);
    for (std::size_t pair = 2; pair != std::size(pairs); ++pair) {
        bool const finite_pair = pairs[pair][0] % 4 == 0 && pairs[pair][1] % 4 == 0;
        for (std::size_t walker = 0; walker != 6; ++walker) {
            distance_t const actual = scores.operator[](pair, walker);
            stats.accumulate_bounded(actual, finite_pair ? infinity : std::numeric_limits<nk_f64_t>::quiet_NaN(), 0);
        }
    }
    return stats;
}

/** Stages @p count points in the memory of a backend of its own, as the packer gets none, packs
 *  them on one warp or wavefront through @p kernel , and waits for it. */
template <typename backend_type_, typename raw_type_>
static nk_status_t warp_pack_(void (*kernel)(raw_type_ const *, nk_size_t, void *), raw_type_ const *points,
                              nk_size_t count, void *packed) noexcept {
    backend_type_ backend = make_backend<backend_type_>();
    auto staged = make_vector<nk::byte_t>(backend, (count * 3 + 1) * sizeof(raw_type_));
    raw_type_ *staged_points = reinterpret_cast<raw_type_ *>(staged.data());
    if (count) std::memcpy(staged_points, points, count * 3 * sizeof(raw_type_));
    kernel<<<1, 32, 0, reinterpret_cast<shapes_stream_t>(backend.stream)>>>(staged_points, count, packed);
    return backend.synchronize();
}

/** Launches @p kernel over @p pairs pairs on the stream of @p backend , one warp or wavefront each,
 *  over its own @p scratch_bytes of scratch, and waits for it. */
template <typename distance_type_, typename backend_type_>
static nk_status_t warp_walkers_(backend_type_ &backend,
                                 void (*kernel)(void const *const *, void const *const *, std::span<nk::byte_t>,
                                                distance_type_ *),
                                 std::size_t scratch_bytes, void const *const *a_packed, void const *const *b_packed,
                                 std::size_t pairs, distance_type_ *scores) noexcept {
    auto scratch = make_vector<nk::byte_t>(backend, pairs * scratch_bytes);
    kernel<<<static_cast<unsigned>(pairs), 32, 0, reinterpret_cast<shapes_stream_t>(backend.stream)>>>(
        a_packed, b_packed, std::span<nk::byte_t> scratch, scores);
    return backend.synchronize();
}

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_

nk_status_t warp_pack_f16_rocm(nk_f16_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
    return warp_pack_<rocm_backend_t>(warp_pack_kernel_<nk_f16_t, nk_shapes_pack_f16_rocm_>, points, count, packed);
}

nk_status_t warp_pack_f32_rocm(nk_f32_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
    return warp_pack_<rocm_backend_t>(warp_pack_kernel_<nk_f32_t, nk_shapes_pack_f32_rocm_>, points, count, packed);
}

nk_status_t walkers_f16_rocm(rocm_backend_t &backend, void const *const *a, void const *const *b, std::size_t pairs,
                             nk_f32_t *scores) noexcept {
    return warp_walkers_(
        backend,
        walkers_kernel_<nk_f32_t, nk_chamfer_warp_packed_f16_rocm_, nk_hausdorff_warp_packed_f16_rocm_,
                        nk_chamfer_packed_f16_rocm_, nk_hausdorff_packed_f16_rocm_,
                        nk_wassersteinprocrustes_warp_packed_f16_rocm_, nk_gromovwassersteins_warp_packed_f16_rocm_>,
        nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(test_run.settings.shape_points), a, b, pairs, scores);
}

nk_status_t walkers_f32_rocm(rocm_backend_t &backend, void const *const *a, void const *const *b, std::size_t pairs,
                             nk_f64_t *scores) noexcept {
    return warp_walkers_(
        backend,
        walkers_kernel_<nk_f64_t, nk_chamfer_warp_packed_f32_rocm_, nk_hausdorff_warp_packed_f32_rocm_,
                        nk_chamfer_packed_f32_rocm_, nk_hausdorff_packed_f32_rocm_,
                        nk_wassersteinprocrustes_warp_packed_f32_rocm_, nk_gromovwassersteins_warp_packed_f32_rocm_>,
        nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(test_run.settings.shape_points), a, b, pairs, scores);
}

void run_shapes_rocm_cases() {
    nk_capability_t const rocm = shapes_capability_k;
    run_kernel_case("test_rmsds_packed<f16_t, rocm_backend_t>(capability_best<nk_rmsds_packed_f16_best>)",
                    test_rmsds_packed<f16_t, rocm_backend_t, warp_pack_f16_rocm>, rocm,
                    capability_best<shapes_capability_k, nk_rmsds_packed_f16_best>);
    run_kernel_case("test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t>",
                    test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t, warp_pack_f16_rocm>, rocm,
                    capability_best<shapes_capability_k, nk_hausdorffs_packed_f16_best>);
    run_kernel_case("test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, rocm_backend_t>",
                    test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, rocm_backend_t, warp_pack_f16_rocm>, rocm,
                    capability_best<shapes_capability_k, nk_chamfers_packed_f16_best>);
    run_kernel_case("test_rmsds_packed<f32_t, rocm_backend_t>(capability_best<nk_rmsds_packed_f32_best>)",
                    test_rmsds_packed<f32_t, rocm_backend_t, warp_pack_f32_rocm>, rocm,
                    capability_best<shapes_capability_k, nk_rmsds_packed_f32_best>);
    run_kernel_case("test_rmsds_packed<f64_t, rocm_backend_t>(capability_best<nk_rmsds_packed_f64_best>)",
                    test_rmsds_packed<f64_t, rocm_backend_t>, rocm,
                    capability_best<shapes_capability_k, nk_rmsds_packed_f64_best>);
    run_kernel_case("test_shapes_flips<f32_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t>",
                    test_shapes_flips<f32_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t, warp_pack_f32_rocm>, rocm,
                    capability_best<shapes_capability_k, nk_hausdorffs_packed_f32_best>);
    run_kernel_case("test_shapes_flips<f32_t, nk_kernel_chamfers_packed_k, rocm_backend_t>",
                    test_shapes_flips<f32_t, nk_kernel_chamfers_packed_k, rocm_backend_t, warp_pack_f32_rocm>, rocm,
                    capability_best<shapes_capability_k, nk_chamfers_packed_f32_best>);
    run_kernel_case("test_shapes_walkers<f16_t, rocm_backend_t>",
                    test_shapes_walkers<f16_t, rocm_backend_t, warp_pack_f16_rocm, walkers_f16_rocm>, rocm);
    run_kernel_case("test_shapes_walkers<f32_t, rocm_backend_t>",
                    test_shapes_walkers<f32_t, rocm_backend_t, warp_pack_f32_rocm, walkers_f32_rocm>, rocm);
}

#endif // NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_CUDA_

nk_status_t warp_pack_f16_cuda(nk_f16_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
    return warp_pack_<cuda_backend_t>(warp_pack_kernel_<nk_f16_t, nk_shapes_pack_f16_cuda_>, points, count, packed);
}

nk_status_t warp_pack_f32_cuda(nk_f32_t const *points, nk_size_t count, void *packed, nk_stream_t) noexcept {
    return warp_pack_<cuda_backend_t>(warp_pack_kernel_<nk_f32_t, nk_shapes_pack_f32_cuda_>, points, count, packed);
}

nk_status_t walkers_f16_cuda(cuda_backend_t &backend, void const *const *a, void const *const *b, std::size_t pairs,
                             nk_f32_t *scores) noexcept {
    return warp_walkers_(
        backend,
        walkers_kernel_<nk_f32_t, nk_chamfer_warp_packed_f16_cuda_, nk_hausdorff_warp_packed_f16_cuda_,
                        nk_chamfer_packed_f16_cuda_, nk_hausdorff_packed_f16_cuda_,
                        nk_wassersteinprocrustes_warp_packed_f16_cuda_, nk_gromovwassersteins_warp_packed_f16_cuda_>,
        nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(test_run.settings.shape_points), a, b, pairs, scores);
}

nk_status_t walkers_f32_cuda(cuda_backend_t &backend, void const *const *a, void const *const *b, std::size_t pairs,
                             nk_f64_t *scores) noexcept {
    return warp_walkers_(
        backend,
        walkers_kernel_<nk_f64_t, nk_chamfer_warp_packed_f32_cuda_, nk_hausdorff_warp_packed_f32_cuda_,
                        nk_chamfer_packed_f32_cuda_, nk_hausdorff_packed_f32_cuda_,
                        nk_wassersteinprocrustes_warp_packed_f32_cuda_, nk_gromovwassersteins_warp_packed_f32_cuda_>,
        nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(test_run.settings.shape_points), a, b, pairs, scores);
}

void run_shapes_cuda_cases() {
    nk_capability_t const cuda = shapes_capability_k;
    run_kernel_case("test_rmsds_packed<f16_t, cuda_backend_t>(capability_best<nk_rmsds_packed_f16_best>)",
                    test_rmsds_packed<f16_t, cuda_backend_t, warp_pack_f16_cuda>, cuda,
                    capability_best<shapes_capability_k, nk_rmsds_packed_f16_best>);
    run_kernel_case("test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t>",
                    test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t, warp_pack_f16_cuda>, cuda,
                    capability_best<shapes_capability_k, nk_hausdorffs_packed_f16_best>);
    run_kernel_case("test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, cuda_backend_t>",
                    test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, cuda_backend_t, warp_pack_f16_cuda>, cuda,
                    capability_best<shapes_capability_k, nk_chamfers_packed_f16_best>);
    run_kernel_case("test_rmsds_packed<f32_t, cuda_backend_t>(capability_best<nk_rmsds_packed_f32_best>)",
                    test_rmsds_packed<f32_t, cuda_backend_t, warp_pack_f32_cuda>, cuda,
                    capability_best<shapes_capability_k, nk_rmsds_packed_f32_best>);
    run_kernel_case("test_rmsds_packed<f64_t, cuda_backend_t>(capability_best<nk_rmsds_packed_f64_best>)",
                    test_rmsds_packed<f64_t, cuda_backend_t>, cuda,
                    capability_best<shapes_capability_k, nk_rmsds_packed_f64_best>);
    run_kernel_case("test_shapes_flips<f32_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t>",
                    test_shapes_flips<f32_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t, warp_pack_f32_cuda>, cuda,
                    capability_best<shapes_capability_k, nk_hausdorffs_packed_f32_best>);
    run_kernel_case("test_shapes_flips<f32_t, nk_kernel_chamfers_packed_k, cuda_backend_t>",
                    test_shapes_flips<f32_t, nk_kernel_chamfers_packed_k, cuda_backend_t, warp_pack_f32_cuda>, cuda,
                    capability_best<shapes_capability_k, nk_chamfers_packed_f32_best>);
    run_kernel_case("test_shapes_walkers<f16_t, cuda_backend_t>",
                    test_shapes_walkers<f16_t, cuda_backend_t, warp_pack_f16_cuda, walkers_f16_cuda>, cuda);
    run_kernel_case("test_shapes_walkers<f32_t, cuda_backend_t>",
                    test_shapes_walkers<f32_t, cuda_backend_t, warp_pack_f32_cuda, walkers_f32_cuda>, cuda);
}

#endif // NUMKONG_ARCH_CUDA_
#if !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)
void run_shapes_cuda_cases() {}
#endif // !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)

} // namespace ashvardanian::numkong::test
