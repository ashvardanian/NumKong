/**
 *  @file test/alignments_cuda.cu
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief The Warping-Procrustes warp scorers, device building blocks no export offers, against the
 *      CPU's dispatch, on CUDA and, through an include that CMake generates, on ROCm as well.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

/*  The Warping-Procrustes warp entries come from the vendor's shapes header, whose exports the
 *  library already defines, so this unit switches them off. */
#undef NUMKONG_TARGET_CUDA
#define NUMKONG_TARGET_CUDA 0
#undef NUMKONG_TARGET_ROCM
#define NUMKONG_TARGET_ROCM 0
#include "cross_device.hpp" // `test_warpingprocrustes_device`

#if NUMKONG_ARCH_CUDA_
#include "numkong/shapes/cuda.cuh" // `nk_warpingprocrustes_warp_packed_f16_cuda_`
#endif
#if NUMKONG_ARCH_ROCM_
#include "numkong/shapes/rocm.cuh" // `nk_warpingprocrustes_warp_packed_f16_rocm_`
#endif

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_
static constexpr nk_capability_t alignments_capability_k = nk_cap_cuda_k;
using alignments_stream_t = cudaStream_t;
#endif
#if NUMKONG_ARCH_ROCM_
static constexpr nk_capability_t alignments_capability_k = nk_cap_rocm_k;
using alignments_stream_t = hipStream_t;
#endif

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

/** Each block's warp scores pair @c blockIdx.x of @p chains packs, row pack by column pack,
 *  through @p entry_ over its own equal share of @p scratch . */
template <typename distance_type_, auto entry_>
__global__ void warpingprocrustes_warps_kernel_(nk_shapes_packs_t packs, std::size_t chains,
                                                std::span<nk::byte_t> scratch, distance_type_ *results) {
    unsigned const pair = blockIdx.x, lane = threadIdx.x;
    std::size_t const slot_bytes = scratch.size() / gridDim.x;
    distance_type_ const distance = entry_(nk_shapes_pack_simt_(packs, pair / chains),
                                           nk_shapes_pack_simt_(packs, pair % chains),
                                           scratch.data() + pair * slot_bytes, lane);
    if (lane == 0) results[pair] = distance;
}

/** Scores every pair of @p packs on one warp or wavefront each through @p kernel on the stream of
 *  @p backend , each over its own @p scratch_bytes of scratch, and waits for it. */
template <typename distance_type_, typename backend_type_, typename packs_type_>
static nk_status_t warpingprocrustes_warps_(
    backend_type_ &backend, void (*kernel)(nk_shapes_packs_t, std::size_t, std::span<nk::byte_t>, distance_type_ *),
    std::size_t scratch_bytes, packs_type_ const &packs, distance_type_ *results) noexcept {
    std::size_t const chains = packs.size(), slot_bytes = nk_size_round_up_to_multiple_(scratch_bytes, 256);
    auto scratch = make_vector<nk::byte_t>(backend, chains * chains * slot_bytes);
    nk_shapes_packs_t const view = {static_cast<nk_byte_t const *>(packs.device()), 0};
    kernel<<<static_cast<unsigned>(chains * chains), 32, 0, reinterpret_cast<alignments_stream_t>(backend.stream)>>>(
        view, chains, scratch, results);
    return backend.synchronize();
}

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_

inline constexpr auto warpingprocrustes_warps_f16_rocm = [](rocm_backend_t &backend, auto const &packs,
                                                            std::size_t largest, nk_f32_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f32_t, nk_warpingprocrustes_warp_packed_f16_rocm_>,
        nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(largest), packs, results);
};

inline constexpr auto warpingprocrustes_warps_f32_rocm = [](rocm_backend_t &backend, auto const &packs,
                                                            std::size_t largest, nk_f64_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f64_t, nk_warpingprocrustes_warp_packed_f32_rocm_>,
        nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(largest), packs, results);
};

void run_alignments_rocm_cases() {
    nk_capability_t const rocm = alignments_capability_k;
    run_kernel_case("test_warpingprocrustes_device<f32_t, rocm_backend_t>(warpingprocrustes_warps_f32_rocm)",
                    test_warpingprocrustes_device<f32_t, rocm_backend_t>, rocm, warpingprocrustes_warps_f32_rocm);
    run_kernel_case("test_warpingprocrustes_device<f16_t, rocm_backend_t>(warpingprocrustes_warps_f16_rocm)",
                    test_warpingprocrustes_device<f16_t, rocm_backend_t>, rocm, warpingprocrustes_warps_f16_rocm);
}

#endif // NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_CUDA_

inline constexpr auto warpingprocrustes_warps_f16_cuda = [](cuda_backend_t &backend, auto const &packs,
                                                            std::size_t largest, nk_f32_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f32_t, nk_warpingprocrustes_warp_packed_f16_cuda_>,
        nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(largest), packs, results);
};

inline constexpr auto warpingprocrustes_warps_f32_cuda = [](cuda_backend_t &backend, auto const &packs,
                                                            std::size_t largest, nk_f64_t *results) noexcept {
    return warpingprocrustes_warps_(
        backend, warpingprocrustes_warps_kernel_<nk_f64_t, nk_warpingprocrustes_warp_packed_f32_cuda_>,
        nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(largest), packs, results);
};

void run_alignments_cuda_cases() {
    nk_capability_t const cuda = alignments_capability_k;
    run_kernel_case("test_warpingprocrustes_device<f32_t, cuda_backend_t>(warpingprocrustes_warps_f32_cuda)",
                    test_warpingprocrustes_device<f32_t, cuda_backend_t>, cuda, warpingprocrustes_warps_f32_cuda);
    run_kernel_case("test_warpingprocrustes_device<f16_t, cuda_backend_t>(warpingprocrustes_warps_f16_cuda)",
                    test_warpingprocrustes_device<f16_t, cuda_backend_t>, cuda, warpingprocrustes_warps_f16_cuda);
}

#endif // NUMKONG_ARCH_CUDA_
#if !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)
void run_alignments_cuda_cases() {}
#endif // !(NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_)

} // namespace ashvardanian::numkong::test
