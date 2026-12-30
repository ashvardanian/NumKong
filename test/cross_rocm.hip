/**
 *  @file test/cross_rocm.hip
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Batch operation tests - ROCm capabilities.
 *
 *  Compiled with every capability that some listed architecture runs: the ROCm baseline, then
 *  CDNA3, CDNA4 and CDNA5.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "cross_device.hpp" // `test_transport_packed`
#include "geospatial.hpp"   // `test_geodesics_packed`, `test_terrain_packed`
#include "reduce.hpp"       // `test_reduce_moments`, `test_reduce_minmax`

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_ROCM_

/** A block freed without a stream goes to nobody else while a destroyed stream, which the default
 *  one doesn't wait for, still has to copy from it. A device block freed on the legacy stream's
 *  handle, which Python's scratch names, goes behind it without waiting for another one. */
static error_stats_t test_free_without_stream() {
    error_stats_t stats(comparison_family_t::exact_k);
    constexpr std::size_t bytes = 1 << 20;
    auto const succeeds = [&](hipError_t status) { return stats.expect_true(status == hipSuccess, "HIP failed"); };
    auto const hold = [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
    int previous = 0;
    void *received = nullptr;
    if (!succeeds(hipGetDevice(&previous)) ||
        !succeeds(hipSetDevice(static_cast<int>(test_run.settings.device_ordinal))) ||
        !succeeds(hipMalloc(&received, bytes)))
        return stats;
    for (auto const initialize :
         {nk_allocator_init_device_rocm, nk_allocator_init_pinned_rocm, nk_allocator_init_unified_rocm}) {
        nk_allocator_t policy;
        hipStream_t reader = nullptr;
        if (!stats.expect_status(initialize(&policy)) ||
            !succeeds(hipStreamCreateWithFlags(&reader, hipStreamNonBlocking)))
            return stats;
        void *const block = policy.allocate(bytes, policy.handle, (nk_stream_t)reader);
        if (!stats.expect_true(block, "no block to read") || !succeeds(hipMemsetAsync(block, 7, bytes, reader)) ||
            !succeeds(hipLaunchHostFunc(reader, hold, nullptr)) ||
            !succeeds(hipMemcpyAsync(received, block, bytes, hipMemcpyDefault, reader)) ||
            !succeeds(hipStreamDestroy(reader)))
            return stats;
        policy.free(block, bytes, policy.handle, nullptr);

        void *const next = policy.allocate(bytes, policy.handle, nullptr);
        nk_u8_t seen = 0;
        if (!stats.expect_true(next, "no block to write") || !succeeds(hipMemsetAsync(next, 9, bytes, nullptr)) ||
            !succeeds(hipDeviceSynchronize()) || !succeeds(hipMemcpy(&seen, received, 1, hipMemcpyDeviceToHost)))
            return stats;
        policy.free(next, bytes, policy.handle, nullptr);
        stats.expect_true(seen == 7, "a freed block was written before its last reader ran");
    }

    nk_allocator_t policy;
    hipStream_t busy = nullptr;
    if (!stats.expect_status(nk_allocator_init_device_rocm(&policy)) ||
        !succeeds(hipStreamCreateWithFlags(&busy, hipStreamNonBlocking)))
        return stats;
    void *const block = policy.allocate(bytes, policy.handle, nullptr);
    if (!stats.expect_true(block, "no block to free") || !succeeds(hipLaunchHostFunc(busy, hold, nullptr)))
        return stats;
    policy.free(block, bytes, policy.handle, (nk_stream_t)hipStreamLegacy);
    stats.expect_true(hipStreamQuery(busy) == hipErrorNotReady, "a free on the legacy stream waited for another one");
    succeeds(hipStreamSynchronize(busy)), succeeds(hipStreamDestroy(busy));
    succeeds(hipFree(received));
    succeeds(hipSetDevice(previous));
    return stats;
}

void run_cross_rocm_cases() {
    auto const rocm = nk_cap_rocm_k;
    run_kernel_case("test_free_without_stream", test_free_without_stream, rocm);
    run_kernel_case("nk_dots_packed_f64_rocm", test_dots_packed<f64_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f64_rocm, nk_dots_packed_shape_f64_rocm, nk_dots_pack_f64_rocm,
                    with_workspace(nk_dots_packed_f64_rocm, nk_dots_packed_workspace_f64_rocm));
    run_kernel_case("test_dots_launch_contract<f64_t, rocm_backend_t>(nk_dots_packed_f64_rocm)",
                    test_dots_launch_contract<f64_t, rocm_backend_t>, rocm, nk_dots_pack_size_f64_rocm,
                    nk_dots_pack_f64_rocm, nk_dots_packed_f64_rocm, nk_dots_symmetric_f64_rocm);
    run_kernel_case("nk_dots_symmetric_f64_rocm", test_dots_symmetric<f64_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_f64_rocm, nk_dots_symmetric_workspace_f64_rocm));
    run_kernel_case("nk_dots_packed_f32_rocm", test_dots_packed<f32_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f32_rocm, nk_dots_packed_shape_f32_rocm, nk_dots_pack_f32_rocm,
                    with_workspace(nk_dots_packed_f32_rocm, nk_dots_packed_workspace_f32_rocm),
                    nk_dots_pack_transposed_f32_rocm, nk_angulars_packed_f32_rocm);
    run_kernel_case("test_dots_launch_contract<f32_t, rocm_backend_t>(nk_dots_packed_f32_rocm)",
                    test_dots_launch_contract<f32_t, rocm_backend_t>, rocm, nk_dots_pack_size_f32_rocm,
                    nk_dots_pack_f32_rocm, nk_dots_packed_f32_rocm, nk_dots_symmetric_f32_rocm);
    run_kernel_case("nk_dots_symmetric_f32_rocm", test_dots_symmetric<f32_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_f32_rocm, nk_dots_symmetric_workspace_f32_rocm));
    run_kernel_case("nk_dots_packed_bf16_rocm", test_dots_packed<bf16_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_bf16_rocm, nk_dots_packed_shape_bf16_rocm, nk_dots_pack_bf16_rocm,
                    with_workspace(nk_dots_packed_bf16_rocm, nk_dots_packed_workspace_bf16_rocm),
                    nk_dots_pack_transposed_bf16_rocm, nk_angulars_packed_bf16_rocm);
    run_kernel_case("nk_dots_packed_gradients_bf16_rocm", test_dots_packed_gradients<bf16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_packed_gradients_bf16_rocm, nk_dots_packed_gradients_workspace_bf16_rocm));
    run_kernel_case("test_dots_launch_contract<bf16_t, rocm_backend_t>(nk_dots_packed_bf16_rocm)",
                    test_dots_launch_contract<bf16_t, rocm_backend_t>, rocm, nk_dots_pack_size_bf16_rocm,
                    nk_dots_pack_bf16_rocm, nk_dots_packed_bf16_rocm, nk_dots_symmetric_bf16_rocm);
    run_kernel_case("nk_dots_symmetric_bf16_rocm", test_dots_symmetric<bf16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_bf16_rocm, nk_dots_symmetric_workspace_bf16_rocm));
    run_kernel_case("nk_dots_packed_f16_rocm", test_dots_packed<f16_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f16_rocm, nk_dots_packed_shape_f16_rocm, nk_dots_pack_f16_rocm,
                    with_workspace(nk_dots_packed_f16_rocm, nk_dots_packed_workspace_f16_rocm),
                    nk_dots_pack_transposed_f16_rocm, nk_angulars_packed_f16_rocm);
    run_kernel_case("nk_dots_packed_gradients_f16_rocm", test_dots_packed_gradients<f16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_packed_gradients_f16_rocm, nk_dots_packed_gradients_workspace_f16_rocm));
    run_kernel_case("test_dots_launch_contract<f16_t, rocm_backend_t>(nk_dots_packed_f16_rocm)",
                    test_dots_launch_contract<f16_t, rocm_backend_t>, rocm, nk_dots_pack_size_f16_rocm,
                    nk_dots_pack_f16_rocm, nk_dots_packed_f16_rocm, nk_dots_symmetric_f16_rocm);
    run_kernel_case("nk_dots_symmetric_f16_rocm", test_dots_symmetric<f16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_f16_rocm, nk_dots_symmetric_workspace_f16_rocm));
    run_kernel_case("nk_dots_packed_e5m2_rocm", test_dots_packed<e5m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e5m2_rocm, nk_dots_packed_shape_e5m2_rocm, nk_dots_pack_e5m2_rocm,
                    with_workspace(nk_dots_packed_e5m2_rocm, nk_dots_packed_workspace_e5m2_rocm));
    run_kernel_case("test_dots_launch_contract<e5m2_t, rocm_backend_t>(nk_dots_packed_e5m2_rocm)",
                    test_dots_launch_contract<e5m2_t, rocm_backend_t>, rocm, nk_dots_pack_size_e5m2_rocm,
                    nk_dots_pack_e5m2_rocm, nk_dots_packed_e5m2_rocm, nk_dots_symmetric_e5m2_rocm);
    run_kernel_case("nk_dots_symmetric_e5m2_rocm", test_dots_symmetric<e5m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_e5m2_rocm, nk_dots_symmetric_workspace_e5m2_rocm));
    run_kernel_case("nk_dots_packed_e4m3_rocm", test_dots_packed<e4m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e4m3_rocm, nk_dots_packed_shape_e4m3_rocm, nk_dots_pack_e4m3_rocm,
                    with_workspace(nk_dots_packed_e4m3_rocm, nk_dots_packed_workspace_e4m3_rocm));
    run_kernel_case("test_dots_launch_contract<e4m3_t, rocm_backend_t>(nk_dots_packed_e4m3_rocm)",
                    test_dots_launch_contract<e4m3_t, rocm_backend_t>, rocm, nk_dots_pack_size_e4m3_rocm,
                    nk_dots_pack_e4m3_rocm, nk_dots_packed_e4m3_rocm, nk_dots_symmetric_e4m3_rocm);
    run_kernel_case("nk_dots_symmetric_e4m3_rocm", test_dots_symmetric<e4m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_e4m3_rocm, nk_dots_symmetric_workspace_e4m3_rocm));
    run_kernel_case("nk_dots_packed_e3m2_rocm", test_dots_packed<e3m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e3m2_rocm, nk_dots_packed_shape_e3m2_rocm, nk_dots_pack_e3m2_rocm,
                    with_workspace(nk_dots_packed_e3m2_rocm, nk_dots_packed_workspace_e3m2_rocm));
    run_kernel_case("test_dots_launch_contract<e3m2_t, rocm_backend_t>(nk_dots_packed_e3m2_rocm)",
                    test_dots_launch_contract<e3m2_t, rocm_backend_t>, rocm, nk_dots_pack_size_e3m2_rocm,
                    nk_dots_pack_e3m2_rocm, nk_dots_packed_e3m2_rocm, nk_dots_symmetric_e3m2_rocm);
    run_kernel_case("nk_dots_symmetric_e3m2_rocm", test_dots_symmetric<e3m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_e3m2_rocm, nk_dots_symmetric_workspace_e3m2_rocm));
    run_kernel_case("nk_dots_packed_e2m3_rocm", test_dots_packed<e2m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e2m3_rocm, nk_dots_packed_shape_e2m3_rocm, nk_dots_pack_e2m3_rocm,
                    with_workspace(nk_dots_packed_e2m3_rocm, nk_dots_packed_workspace_e2m3_rocm));
    run_kernel_case("test_dots_launch_contract<e2m3_t, rocm_backend_t>(nk_dots_packed_e2m3_rocm)",
                    test_dots_launch_contract<e2m3_t, rocm_backend_t>, rocm, nk_dots_pack_size_e2m3_rocm,
                    nk_dots_pack_e2m3_rocm, nk_dots_packed_e2m3_rocm, nk_dots_symmetric_e2m3_rocm);
    run_kernel_case("nk_dots_symmetric_e2m3_rocm", test_dots_symmetric<e2m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_e2m3_rocm, nk_dots_symmetric_workspace_e2m3_rocm));
    run_kernel_case("nk_dots_packed_e2m1_rocm", test_dots_packed<e2m1x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e2m1_rocm, nk_dots_packed_shape_e2m1_rocm, nk_dots_pack_e2m1_rocm,
                    with_workspace(nk_dots_packed_e2m1_rocm, nk_dots_packed_workspace_e2m1_rocm));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, rocm_backend_t>(nk_dots_packed_e2m1_rocm)",
                    test_dots_launch_contract<e2m1x2_t, rocm_backend_t>, rocm, nk_dots_pack_size_e2m1_rocm,
                    nk_dots_pack_e2m1_rocm, nk_dots_packed_e2m1_rocm, nk_dots_symmetric_e2m1_rocm);
    run_kernel_case("nk_dots_symmetric_e2m1_rocm", test_dots_symmetric<e2m1x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_e2m1_rocm, nk_dots_symmetric_workspace_e2m1_rocm));
    run_kernel_case("nk_dots_packed_i8_rocm", test_dots_packed<i8_t, rocm_backend_t>, rocm, nk_dots_pack_size_i8_rocm,
                    nk_dots_packed_shape_i8_rocm, nk_dots_pack_i8_rocm,
                    with_workspace(nk_dots_packed_i8_rocm, nk_dots_packed_workspace_i8_rocm));
    run_kernel_case("test_dots_launch_contract<i8_t, rocm_backend_t>(nk_dots_packed_i8_rocm)",
                    test_dots_launch_contract<i8_t, rocm_backend_t>, rocm, nk_dots_pack_size_i8_rocm,
                    nk_dots_pack_i8_rocm, nk_dots_packed_i8_rocm, nk_dots_symmetric_i8_rocm);
    run_kernel_case("nk_dots_symmetric_i8_rocm", test_dots_symmetric<i8_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_i8_rocm, nk_dots_symmetric_workspace_i8_rocm));
    run_kernel_case("nk_dots_packed_u8_rocm", test_dots_packed<u8_t, rocm_backend_t>, rocm, nk_dots_pack_size_u8_rocm,
                    nk_dots_packed_shape_u8_rocm, nk_dots_pack_u8_rocm,
                    with_workspace(nk_dots_packed_u8_rocm, nk_dots_packed_workspace_u8_rocm));
    run_kernel_case("test_dots_launch_contract<u8_t, rocm_backend_t>(nk_dots_packed_u8_rocm)",
                    test_dots_launch_contract<u8_t, rocm_backend_t>, rocm, nk_dots_pack_size_u8_rocm,
                    nk_dots_pack_u8_rocm, nk_dots_packed_u8_rocm, nk_dots_symmetric_u8_rocm);
    run_kernel_case("nk_dots_symmetric_u8_rocm", test_dots_symmetric<u8_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_u8_rocm, nk_dots_symmetric_workspace_u8_rocm));
    run_kernel_case("nk_dots_packed_i4_rocm", test_dots_packed<i4x2_t, rocm_backend_t>, rocm, nk_dots_pack_size_i4_rocm,
                    nk_dots_packed_shape_i4_rocm, nk_dots_pack_i4_rocm,
                    with_workspace(nk_dots_packed_i4_rocm, nk_dots_packed_workspace_i4_rocm));
    run_kernel_case("test_dots_launch_contract<i4x2_t, rocm_backend_t>(nk_dots_packed_i4_rocm)",
                    test_dots_launch_contract<i4x2_t, rocm_backend_t>, rocm, nk_dots_pack_size_i4_rocm,
                    nk_dots_pack_i4_rocm, nk_dots_packed_i4_rocm, nk_dots_symmetric_i4_rocm);
    run_kernel_case("nk_dots_symmetric_i4_rocm", test_dots_symmetric<i4x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_i4_rocm, nk_dots_symmetric_workspace_i4_rocm));
    run_kernel_case("nk_dots_packed_u4_rocm", test_dots_packed<u4x2_t, rocm_backend_t>, rocm, nk_dots_pack_size_u4_rocm,
                    nk_dots_packed_shape_u4_rocm, nk_dots_pack_u4_rocm,
                    with_workspace(nk_dots_packed_u4_rocm, nk_dots_packed_workspace_u4_rocm));
    run_kernel_case("test_dots_launch_contract<u4x2_t, rocm_backend_t>(nk_dots_packed_u4_rocm)",
                    test_dots_launch_contract<u4x2_t, rocm_backend_t>, rocm, nk_dots_pack_size_u4_rocm,
                    nk_dots_pack_u4_rocm, nk_dots_packed_u4_rocm, nk_dots_symmetric_u4_rocm);
    run_kernel_case("nk_dots_symmetric_u4_rocm", test_dots_symmetric<u4x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_u4_rocm, nk_dots_symmetric_workspace_u4_rocm));
    run_kernel_case("nk_dots_packed_nvfp4_rocm", test_dots_packed<nvfp4_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_nvfp4_rocm, nk_dots_packed_shape_nvfp4_rocm, nk_dots_pack_nvfp4_rocm,
                    with_workspace(nk_dots_packed_nvfp4_rocm, nk_dots_packed_workspace_nvfp4_rocm));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, rocm_backend_t>(nk_dots_packed_nvfp4_rocm)",
                    test_dots_launch_contract<nvfp4_t, rocm_backend_t>, rocm, nk_dots_pack_size_nvfp4_rocm,
                    nk_dots_pack_nvfp4_rocm, nk_dots_packed_nvfp4_rocm, nk_dots_symmetric_nvfp4_rocm);
    run_kernel_case("nk_dots_symmetric_nvfp4_rocm", test_dots_symmetric<nvfp4_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_nvfp4_rocm, nk_dots_symmetric_workspace_nvfp4_rocm));
    run_kernel_case("nk_dots_packed_mxfp4_rocm", test_dots_packed<mxfp4_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp4_rocm, nk_dots_packed_shape_mxfp4_rocm, nk_dots_pack_mxfp4_rocm,
                    with_workspace(nk_dots_packed_mxfp4_rocm, nk_dots_packed_workspace_mxfp4_rocm));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, rocm_backend_t>(nk_dots_packed_mxfp4_rocm)",
                    test_dots_launch_contract<mxfp4_t, rocm_backend_t>, rocm, nk_dots_pack_size_mxfp4_rocm,
                    nk_dots_pack_mxfp4_rocm, nk_dots_packed_mxfp4_rocm, nk_dots_symmetric_mxfp4_rocm);
    run_kernel_case("nk_dots_symmetric_mxfp4_rocm", test_dots_symmetric<mxfp4_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_mxfp4_rocm, nk_dots_symmetric_workspace_mxfp4_rocm));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_rocm", test_dots_packed<mxfp6e2m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp6e2m3_rocm, nk_dots_packed_shape_mxfp6e2m3_rocm, nk_dots_pack_mxfp6e2m3_rocm,
                    with_workspace(nk_dots_packed_mxfp6e2m3_rocm, nk_dots_packed_workspace_mxfp6e2m3_rocm));
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, rocm_backend_t>(nk_dots_packed_mxfp6e2m3_rocm)",
                    test_dots_launch_contract<mxfp6e2m3_t, rocm_backend_t>, rocm, nk_dots_pack_size_mxfp6e2m3_rocm,
                    nk_dots_pack_mxfp6e2m3_rocm, nk_dots_packed_mxfp6e2m3_rocm, nk_dots_symmetric_mxfp6e2m3_rocm);
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_rocm", test_dots_symmetric<mxfp6e2m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_rocm, nk_dots_symmetric_workspace_mxfp6e2m3_rocm));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_rocm", test_dots_packed<mxfp6e3m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp6e3m2_rocm, nk_dots_packed_shape_mxfp6e3m2_rocm, nk_dots_pack_mxfp6e3m2_rocm,
                    with_workspace(nk_dots_packed_mxfp6e3m2_rocm, nk_dots_packed_workspace_mxfp6e3m2_rocm));
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, rocm_backend_t>(nk_dots_packed_mxfp6e3m2_rocm)",
                    test_dots_launch_contract<mxfp6e3m2_t, rocm_backend_t>, rocm, nk_dots_pack_size_mxfp6e3m2_rocm,
                    nk_dots_pack_mxfp6e3m2_rocm, nk_dots_packed_mxfp6e3m2_rocm, nk_dots_symmetric_mxfp6e3m2_rocm);
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_rocm", test_dots_symmetric<mxfp6e3m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_rocm, nk_dots_symmetric_workspace_mxfp6e3m2_rocm));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_rocm", test_dots_packed<mxfp8e4m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp8e4m3_rocm, nk_dots_packed_shape_mxfp8e4m3_rocm, nk_dots_pack_mxfp8e4m3_rocm,
                    with_workspace(nk_dots_packed_mxfp8e4m3_rocm, nk_dots_packed_workspace_mxfp8e4m3_rocm));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, rocm_backend_t>(nk_dots_packed_mxfp8e4m3_rocm)",
                    test_dots_launch_contract<mxfp8e4m3_t, rocm_backend_t>, rocm, nk_dots_pack_size_mxfp8e4m3_rocm,
                    nk_dots_pack_mxfp8e4m3_rocm, nk_dots_packed_mxfp8e4m3_rocm, nk_dots_symmetric_mxfp8e4m3_rocm);
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_rocm", test_dots_symmetric<mxfp8e4m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_rocm, nk_dots_symmetric_workspace_mxfp8e4m3_rocm));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_rocm", test_dots_packed<mxfp8e5m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp8e5m2_rocm, nk_dots_packed_shape_mxfp8e5m2_rocm, nk_dots_pack_mxfp8e5m2_rocm,
                    with_workspace(nk_dots_packed_mxfp8e5m2_rocm, nk_dots_packed_workspace_mxfp8e5m2_rocm));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, rocm_backend_t>(nk_dots_packed_mxfp8e5m2_rocm)",
                    test_dots_launch_contract<mxfp8e5m2_t, rocm_backend_t>, rocm, nk_dots_pack_size_mxfp8e5m2_rocm,
                    nk_dots_pack_mxfp8e5m2_rocm, nk_dots_packed_mxfp8e5m2_rocm, nk_dots_symmetric_mxfp8e5m2_rocm);
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_rocm", test_dots_symmetric<mxfp8e5m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_rocm, nk_dots_symmetric_workspace_mxfp8e5m2_rocm));
    run_kernel_case("nk_angulars_packed_f64_rocm", test_angulars_packed<f64_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f64_rocm, nk_dots_pack_f64_rocm,
                    with_workspace(nk_angulars_packed_f64_rocm, nk_angulars_packed_workspace_f64_rocm));
    run_kernel_case("nk_angulars_symmetric_f64_rocm", test_angulars_symmetric<f64_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_f64_rocm, nk_angulars_symmetric_workspace_f64_rocm));
    run_kernel_case("nk_euclideans_packed_f64_rocm", test_euclideans_packed<f64_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f64_rocm, nk_dots_pack_f64_rocm,
                    with_workspace(nk_euclideans_packed_f64_rocm, nk_euclideans_packed_workspace_f64_rocm));
    run_kernel_case("nk_euclideans_symmetric_f64_rocm", test_euclideans_symmetric<f64_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_f64_rocm, nk_euclideans_symmetric_workspace_f64_rocm));
    run_kernel_case("nk_angulars_packed_f32_rocm", test_angulars_packed<f32_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f32_rocm, nk_dots_pack_f32_rocm,
                    with_workspace(nk_angulars_packed_f32_rocm, nk_angulars_packed_workspace_f32_rocm));
    run_kernel_case("nk_angulars_symmetric_f32_rocm", test_angulars_symmetric<f32_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_f32_rocm, nk_angulars_symmetric_workspace_f32_rocm));
    run_kernel_case("nk_euclideans_packed_f32_rocm", test_euclideans_packed<f32_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f32_rocm, nk_dots_pack_f32_rocm,
                    with_workspace(nk_euclideans_packed_f32_rocm, nk_euclideans_packed_workspace_f32_rocm));
    run_kernel_case("nk_euclideans_symmetric_f32_rocm", test_euclideans_symmetric<f32_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_f32_rocm, nk_euclideans_symmetric_workspace_f32_rocm));
    run_kernel_case("nk_angulars_packed_bf16_rocm", test_angulars_packed<bf16_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_bf16_rocm, nk_dots_pack_bf16_rocm,
                    with_workspace(nk_angulars_packed_bf16_rocm, nk_angulars_packed_workspace_bf16_rocm));
    run_kernel_case("nk_angulars_symmetric_bf16_rocm", test_angulars_symmetric<bf16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_bf16_rocm, nk_angulars_symmetric_workspace_bf16_rocm));
    run_kernel_case("nk_euclideans_packed_bf16_rocm", test_euclideans_packed<bf16_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_bf16_rocm, nk_dots_pack_bf16_rocm,
                    with_workspace(nk_euclideans_packed_bf16_rocm, nk_euclideans_packed_workspace_bf16_rocm));
    run_kernel_case("nk_euclideans_symmetric_bf16_rocm", test_euclideans_symmetric<bf16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_bf16_rocm, nk_euclideans_symmetric_workspace_bf16_rocm));
    run_kernel_case("nk_angulars_packed_f16_rocm", test_angulars_packed<f16_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f16_rocm, nk_dots_pack_f16_rocm,
                    with_workspace(nk_angulars_packed_f16_rocm, nk_angulars_packed_workspace_f16_rocm));
    run_kernel_case("nk_angulars_symmetric_f16_rocm", test_angulars_symmetric<f16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_f16_rocm, nk_angulars_symmetric_workspace_f16_rocm));
    run_kernel_case("nk_euclideans_packed_f16_rocm", test_euclideans_packed<f16_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_f16_rocm, nk_dots_pack_f16_rocm,
                    with_workspace(nk_euclideans_packed_f16_rocm, nk_euclideans_packed_workspace_f16_rocm));
    run_kernel_case("nk_euclideans_symmetric_f16_rocm", test_euclideans_symmetric<f16_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_f16_rocm, nk_euclideans_symmetric_workspace_f16_rocm));
    run_kernel_case("nk_angulars_packed_e5m2_rocm", test_angulars_packed<e5m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e5m2_rocm, nk_dots_pack_e5m2_rocm,
                    with_workspace(nk_angulars_packed_e5m2_rocm, nk_angulars_packed_workspace_e5m2_rocm));
    run_kernel_case("nk_angulars_symmetric_e5m2_rocm", test_angulars_symmetric<e5m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_e5m2_rocm, nk_angulars_symmetric_workspace_e5m2_rocm));
    run_kernel_case("nk_euclideans_packed_e5m2_rocm", test_euclideans_packed<e5m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e5m2_rocm, nk_dots_pack_e5m2_rocm,
                    with_workspace(nk_euclideans_packed_e5m2_rocm, nk_euclideans_packed_workspace_e5m2_rocm));
    run_kernel_case("nk_euclideans_symmetric_e5m2_rocm", test_euclideans_symmetric<e5m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_e5m2_rocm, nk_euclideans_symmetric_workspace_e5m2_rocm));
    run_kernel_case("nk_angulars_packed_e4m3_rocm", test_angulars_packed<e4m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e4m3_rocm, nk_dots_pack_e4m3_rocm,
                    with_workspace(nk_angulars_packed_e4m3_rocm, nk_angulars_packed_workspace_e4m3_rocm));
    run_kernel_case("nk_angulars_symmetric_e4m3_rocm", test_angulars_symmetric<e4m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_e4m3_rocm, nk_angulars_symmetric_workspace_e4m3_rocm));
    run_kernel_case("nk_euclideans_packed_e4m3_rocm", test_euclideans_packed<e4m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e4m3_rocm, nk_dots_pack_e4m3_rocm,
                    with_workspace(nk_euclideans_packed_e4m3_rocm, nk_euclideans_packed_workspace_e4m3_rocm));
    run_kernel_case("nk_euclideans_symmetric_e4m3_rocm", test_euclideans_symmetric<e4m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_e4m3_rocm, nk_euclideans_symmetric_workspace_e4m3_rocm));
    run_kernel_case("nk_angulars_packed_e3m2_rocm", test_angulars_packed<e3m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e3m2_rocm, nk_dots_pack_e3m2_rocm,
                    with_workspace(nk_angulars_packed_e3m2_rocm, nk_angulars_packed_workspace_e3m2_rocm));
    run_kernel_case("nk_angulars_symmetric_e3m2_rocm", test_angulars_symmetric<e3m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_e3m2_rocm, nk_angulars_symmetric_workspace_e3m2_rocm));
    run_kernel_case("nk_euclideans_packed_e3m2_rocm", test_euclideans_packed<e3m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e3m2_rocm, nk_dots_pack_e3m2_rocm,
                    with_workspace(nk_euclideans_packed_e3m2_rocm, nk_euclideans_packed_workspace_e3m2_rocm));
    run_kernel_case("nk_euclideans_symmetric_e3m2_rocm", test_euclideans_symmetric<e3m2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_e3m2_rocm, nk_euclideans_symmetric_workspace_e3m2_rocm));
    run_kernel_case("nk_angulars_packed_e2m3_rocm", test_angulars_packed<e2m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e2m3_rocm, nk_dots_pack_e2m3_rocm,
                    with_workspace(nk_angulars_packed_e2m3_rocm, nk_angulars_packed_workspace_e2m3_rocm));
    run_kernel_case("nk_angulars_symmetric_e2m3_rocm", test_angulars_symmetric<e2m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_e2m3_rocm, nk_angulars_symmetric_workspace_e2m3_rocm));
    run_kernel_case("nk_euclideans_packed_e2m3_rocm", test_euclideans_packed<e2m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e2m3_rocm, nk_dots_pack_e2m3_rocm,
                    with_workspace(nk_euclideans_packed_e2m3_rocm, nk_euclideans_packed_workspace_e2m3_rocm));
    run_kernel_case("nk_euclideans_symmetric_e2m3_rocm", test_euclideans_symmetric<e2m3_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_e2m3_rocm, nk_euclideans_symmetric_workspace_e2m3_rocm));
    run_kernel_case("nk_angulars_packed_e2m1_rocm", test_angulars_packed<e2m1x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e2m1_rocm, nk_dots_pack_e2m1_rocm,
                    with_workspace(nk_angulars_packed_e2m1_rocm, nk_angulars_packed_workspace_e2m1_rocm));
    run_kernel_case("nk_angulars_symmetric_e2m1_rocm", test_angulars_symmetric<e2m1x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_e2m1_rocm, nk_angulars_symmetric_workspace_e2m1_rocm));
    run_kernel_case("nk_euclideans_packed_e2m1_rocm", test_euclideans_packed<e2m1x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_e2m1_rocm, nk_dots_pack_e2m1_rocm,
                    with_workspace(nk_euclideans_packed_e2m1_rocm, nk_euclideans_packed_workspace_e2m1_rocm));
    run_kernel_case("nk_euclideans_symmetric_e2m1_rocm", test_euclideans_symmetric<e2m1x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_e2m1_rocm, nk_euclideans_symmetric_workspace_e2m1_rocm));
    run_kernel_case("nk_angulars_packed_nvfp4_rocm", test_angulars_packed<nvfp4_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_nvfp4_rocm, nk_dots_pack_nvfp4_rocm,
                    with_workspace(nk_angulars_packed_nvfp4_rocm, nk_angulars_packed_workspace_nvfp4_rocm));
    run_kernel_case("nk_angulars_symmetric_nvfp4_rocm", test_angulars_symmetric<nvfp4_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_nvfp4_rocm, nk_angulars_symmetric_workspace_nvfp4_rocm));
    run_kernel_case("nk_euclideans_packed_nvfp4_rocm", test_euclideans_packed<nvfp4_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_nvfp4_rocm, nk_dots_pack_nvfp4_rocm,
                    with_workspace(nk_euclideans_packed_nvfp4_rocm, nk_euclideans_packed_workspace_nvfp4_rocm));
    run_kernel_case("nk_euclideans_symmetric_nvfp4_rocm", test_euclideans_symmetric<nvfp4_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_nvfp4_rocm, nk_euclideans_symmetric_workspace_nvfp4_rocm));
    run_kernel_case("nk_angulars_packed_mxfp4_rocm", test_angulars_packed<mxfp4_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp4_rocm, nk_dots_pack_mxfp4_rocm,
                    with_workspace(nk_angulars_packed_mxfp4_rocm, nk_angulars_packed_workspace_mxfp4_rocm));
    run_kernel_case("nk_angulars_symmetric_mxfp4_rocm", test_angulars_symmetric<mxfp4_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_mxfp4_rocm, nk_angulars_symmetric_workspace_mxfp4_rocm));
    run_kernel_case("nk_euclideans_packed_mxfp4_rocm", test_euclideans_packed<mxfp4_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp4_rocm, nk_dots_pack_mxfp4_rocm,
                    with_workspace(nk_euclideans_packed_mxfp4_rocm, nk_euclideans_packed_workspace_mxfp4_rocm));
    run_kernel_case("nk_euclideans_symmetric_mxfp4_rocm", test_euclideans_symmetric<mxfp4_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_mxfp4_rocm, nk_euclideans_symmetric_workspace_mxfp4_rocm));
    run_kernel_case("nk_angulars_packed_mxfp6e2m3_rocm", test_angulars_packed<mxfp6e2m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp6e2m3_rocm, nk_dots_pack_mxfp6e2m3_rocm,
                    with_workspace(nk_angulars_packed_mxfp6e2m3_rocm, nk_angulars_packed_workspace_mxfp6e2m3_rocm));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e2m3_rocm", test_angulars_symmetric<mxfp6e2m3_t, rocm_backend_t>, rocm,
        with_workspace(nk_angulars_symmetric_mxfp6e2m3_rocm, nk_angulars_symmetric_workspace_mxfp6e2m3_rocm));
    run_kernel_case("nk_euclideans_packed_mxfp6e2m3_rocm", test_euclideans_packed<mxfp6e2m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp6e2m3_rocm, nk_dots_pack_mxfp6e2m3_rocm,
                    with_workspace(nk_euclideans_packed_mxfp6e2m3_rocm, nk_euclideans_packed_workspace_mxfp6e2m3_rocm));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e2m3_rocm", test_euclideans_symmetric<mxfp6e2m3_t, rocm_backend_t>, rocm,
        with_workspace(nk_euclideans_symmetric_mxfp6e2m3_rocm, nk_euclideans_symmetric_workspace_mxfp6e2m3_rocm));
    run_kernel_case("nk_angulars_packed_mxfp6e3m2_rocm", test_angulars_packed<mxfp6e3m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp6e3m2_rocm, nk_dots_pack_mxfp6e3m2_rocm,
                    with_workspace(nk_angulars_packed_mxfp6e3m2_rocm, nk_angulars_packed_workspace_mxfp6e3m2_rocm));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e3m2_rocm", test_angulars_symmetric<mxfp6e3m2_t, rocm_backend_t>, rocm,
        with_workspace(nk_angulars_symmetric_mxfp6e3m2_rocm, nk_angulars_symmetric_workspace_mxfp6e3m2_rocm));
    run_kernel_case("nk_euclideans_packed_mxfp6e3m2_rocm", test_euclideans_packed<mxfp6e3m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp6e3m2_rocm, nk_dots_pack_mxfp6e3m2_rocm,
                    with_workspace(nk_euclideans_packed_mxfp6e3m2_rocm, nk_euclideans_packed_workspace_mxfp6e3m2_rocm));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e3m2_rocm", test_euclideans_symmetric<mxfp6e3m2_t, rocm_backend_t>, rocm,
        with_workspace(nk_euclideans_symmetric_mxfp6e3m2_rocm, nk_euclideans_symmetric_workspace_mxfp6e3m2_rocm));
    run_kernel_case("nk_angulars_packed_mxfp8e4m3_rocm", test_angulars_packed<mxfp8e4m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp8e4m3_rocm, nk_dots_pack_mxfp8e4m3_rocm,
                    with_workspace(nk_angulars_packed_mxfp8e4m3_rocm, nk_angulars_packed_workspace_mxfp8e4m3_rocm));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e4m3_rocm", test_angulars_symmetric<mxfp8e4m3_t, rocm_backend_t>, rocm,
        with_workspace(nk_angulars_symmetric_mxfp8e4m3_rocm, nk_angulars_symmetric_workspace_mxfp8e4m3_rocm));
    run_kernel_case("nk_euclideans_packed_mxfp8e4m3_rocm", test_euclideans_packed<mxfp8e4m3_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp8e4m3_rocm, nk_dots_pack_mxfp8e4m3_rocm,
                    with_workspace(nk_euclideans_packed_mxfp8e4m3_rocm, nk_euclideans_packed_workspace_mxfp8e4m3_rocm));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e4m3_rocm", test_euclideans_symmetric<mxfp8e4m3_t, rocm_backend_t>, rocm,
        with_workspace(nk_euclideans_symmetric_mxfp8e4m3_rocm, nk_euclideans_symmetric_workspace_mxfp8e4m3_rocm));
    run_kernel_case("nk_angulars_packed_mxfp8e5m2_rocm", test_angulars_packed<mxfp8e5m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp8e5m2_rocm, nk_dots_pack_mxfp8e5m2_rocm,
                    with_workspace(nk_angulars_packed_mxfp8e5m2_rocm, nk_angulars_packed_workspace_mxfp8e5m2_rocm));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e5m2_rocm", test_angulars_symmetric<mxfp8e5m2_t, rocm_backend_t>, rocm,
        with_workspace(nk_angulars_symmetric_mxfp8e5m2_rocm, nk_angulars_symmetric_workspace_mxfp8e5m2_rocm));
    run_kernel_case("nk_euclideans_packed_mxfp8e5m2_rocm", test_euclideans_packed<mxfp8e5m2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_mxfp8e5m2_rocm, nk_dots_pack_mxfp8e5m2_rocm,
                    with_workspace(nk_euclideans_packed_mxfp8e5m2_rocm, nk_euclideans_packed_workspace_mxfp8e5m2_rocm));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e5m2_rocm", test_euclideans_symmetric<mxfp8e5m2_t, rocm_backend_t>, rocm,
        with_workspace(nk_euclideans_symmetric_mxfp8e5m2_rocm, nk_euclideans_symmetric_workspace_mxfp8e5m2_rocm));
    run_kernel_case("nk_angulars_packed_i8_rocm", test_angulars_packed<i8_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_i8_rocm, nk_dots_pack_i8_rocm,
                    with_workspace(nk_angulars_packed_i8_rocm, nk_angulars_packed_workspace_i8_rocm));
    run_kernel_case("nk_angulars_symmetric_i8_rocm", test_angulars_symmetric<i8_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_i8_rocm, nk_angulars_symmetric_workspace_i8_rocm));
    run_kernel_case("nk_euclideans_packed_i8_rocm", test_euclideans_packed<i8_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_i8_rocm, nk_dots_pack_i8_rocm,
                    with_workspace(nk_euclideans_packed_i8_rocm, nk_euclideans_packed_workspace_i8_rocm));
    run_kernel_case("nk_euclideans_symmetric_i8_rocm", test_euclideans_symmetric<i8_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_i8_rocm, nk_euclideans_symmetric_workspace_i8_rocm));
    run_kernel_case("nk_angulars_packed_u8_rocm", test_angulars_packed<u8_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_u8_rocm, nk_dots_pack_u8_rocm,
                    with_workspace(nk_angulars_packed_u8_rocm, nk_angulars_packed_workspace_u8_rocm));
    run_kernel_case("nk_angulars_symmetric_u8_rocm", test_angulars_symmetric<u8_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_u8_rocm, nk_angulars_symmetric_workspace_u8_rocm));
    run_kernel_case("nk_euclideans_packed_u8_rocm", test_euclideans_packed<u8_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_u8_rocm, nk_dots_pack_u8_rocm,
                    with_workspace(nk_euclideans_packed_u8_rocm, nk_euclideans_packed_workspace_u8_rocm));
    run_kernel_case("nk_euclideans_symmetric_u8_rocm", test_euclideans_symmetric<u8_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_u8_rocm, nk_euclideans_symmetric_workspace_u8_rocm));
    run_kernel_case("nk_angulars_packed_i4_rocm", test_angulars_packed<i4x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_i4_rocm, nk_dots_pack_i4_rocm,
                    with_workspace(nk_angulars_packed_i4_rocm, nk_angulars_packed_workspace_i4_rocm));
    run_kernel_case("nk_angulars_symmetric_i4_rocm", test_angulars_symmetric<i4x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_i4_rocm, nk_angulars_symmetric_workspace_i4_rocm));
    run_kernel_case("nk_euclideans_packed_i4_rocm", test_euclideans_packed<i4x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_i4_rocm, nk_dots_pack_i4_rocm,
                    with_workspace(nk_euclideans_packed_i4_rocm, nk_euclideans_packed_workspace_i4_rocm));
    run_kernel_case("nk_euclideans_symmetric_i4_rocm", test_euclideans_symmetric<i4x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_i4_rocm, nk_euclideans_symmetric_workspace_i4_rocm));
    run_kernel_case("nk_angulars_packed_u4_rocm", test_angulars_packed<u4x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_u4_rocm, nk_dots_pack_u4_rocm,
                    with_workspace(nk_angulars_packed_u4_rocm, nk_angulars_packed_workspace_u4_rocm));
    run_kernel_case("nk_angulars_symmetric_u4_rocm", test_angulars_symmetric<u4x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_angulars_symmetric_u4_rocm, nk_angulars_symmetric_workspace_u4_rocm));
    run_kernel_case("nk_euclideans_packed_u4_rocm", test_euclideans_packed<u4x2_t, rocm_backend_t>, rocm,
                    nk_dots_pack_size_u4_rocm, nk_dots_pack_u4_rocm,
                    with_workspace(nk_euclideans_packed_u4_rocm, nk_euclideans_packed_workspace_u4_rocm));
    run_kernel_case("nk_euclideans_symmetric_u4_rocm", test_euclideans_symmetric<u4x2_t, rocm_backend_t>, rocm,
                    with_workspace(nk_euclideans_symmetric_u4_rocm, nk_euclideans_symmetric_workspace_u4_rocm));
    run_kernel_case("nk_attention_packed_bf16_rocm",
                    test_attention_packed<bf16_t, rocm_backend_t, attention_weights_t::bits_8_k>, rocm,
                    nk_attention_pack_size_bf16_rocm, nk_attention_pack_bf16_rocm,
                    with_workspace(nk_attention_packed_bf16_rocm, nk_attention_packed_workspace_bf16_rocm));
    run_kernel_case("nk_attention_packed_f16_rocm",
                    test_attention_packed<f16_t, rocm_backend_t, attention_weights_t::bits_11_k>, rocm,
                    nk_attention_pack_size_f16_rocm, nk_attention_pack_f16_rocm,
                    with_workspace(nk_attention_packed_f16_rocm, nk_attention_packed_workspace_f16_rocm));
    run_kernel_case("nk_attention_packed_e4m3_rocm",
                    test_attention_packed<e4m3_t, rocm_backend_t, attention_weights_t::bits_11_k>, rocm,
                    nk_attention_pack_size_e4m3_rocm, nk_attention_pack_e4m3_rocm,
                    with_workspace(nk_attention_packed_e4m3_rocm, nk_attention_packed_workspace_e4m3_rocm));
    run_kernel_case("nk_attention_packed_nvfp4_rocm", test_attention_packed<nvfp4_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_nvfp4_rocm, nk_attention_pack_nvfp4_rocm,
                    with_workspace(nk_attention_packed_nvfp4_rocm, nk_attention_packed_workspace_nvfp4_rocm));
    run_kernel_case("nk_attention_packed_mxfp4_rocm", test_attention_packed<mxfp4_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp4_rocm, nk_attention_pack_mxfp4_rocm,
                    with_workspace(nk_attention_packed_mxfp4_rocm, nk_attention_packed_workspace_mxfp4_rocm));
    run_kernel_case("nk_attention_packed_mxfp6e2m3_rocm", test_attention_packed<mxfp6e2m3_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp6e2m3_rocm, nk_attention_pack_mxfp6e2m3_rocm,
                    with_workspace(nk_attention_packed_mxfp6e2m3_rocm, nk_attention_packed_workspace_mxfp6e2m3_rocm));
    run_kernel_case("nk_attention_packed_mxfp6e3m2_rocm", test_attention_packed<mxfp6e3m2_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp6e3m2_rocm, nk_attention_pack_mxfp6e3m2_rocm,
                    with_workspace(nk_attention_packed_mxfp6e3m2_rocm, nk_attention_packed_workspace_mxfp6e3m2_rocm));
    run_kernel_case("nk_attention_packed_mxfp8e4m3_rocm", test_attention_packed<mxfp8e4m3_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp8e4m3_rocm, nk_attention_pack_mxfp8e4m3_rocm,
                    with_workspace(nk_attention_packed_mxfp8e4m3_rocm, nk_attention_packed_workspace_mxfp8e4m3_rocm));
    run_kernel_case("nk_attention_packed_mxfp8e5m2_rocm", test_attention_packed<mxfp8e5m2_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp8e5m2_rocm, nk_attention_pack_mxfp8e5m2_rocm,
                    with_workspace(nk_attention_packed_mxfp8e5m2_rocm, nk_attention_packed_workspace_mxfp8e5m2_rocm));
    run_kernel_case("nk_attention_append_bf16_rocm", test_attention_append<bf16_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_bf16_rocm, nk_attention_packed_shape_bf16_rocm, nk_attention_pack_bf16_rocm,
                    nk_attention_append_bf16_rocm);
    run_kernel_case("nk_attention_append_f16_rocm", test_attention_append<f16_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_f16_rocm, nk_attention_packed_shape_f16_rocm, nk_attention_pack_f16_rocm,
                    nk_attention_append_f16_rocm);
    run_kernel_case("nk_attention_append_e4m3_rocm", test_attention_append<e4m3_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_e4m3_rocm, nk_attention_packed_shape_e4m3_rocm, nk_attention_pack_e4m3_rocm,
                    nk_attention_append_e4m3_rocm);
    run_kernel_case("nk_attention_append_i8_rocm", test_attention_append<i8_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_i8_rocm, nk_attention_packed_shape_i8_rocm, nk_attention_pack_i8_rocm,
                    nk_attention_append_i8_rocm);
    run_kernel_case("nk_attention_append_nvfp4_rocm", test_attention_append<nvfp4_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_nvfp4_rocm, nk_attention_packed_shape_nvfp4_rocm,
                    nk_attention_pack_nvfp4_rocm, nk_attention_append_nvfp4_rocm);
    run_kernel_case("nk_attention_append_mxfp4_rocm", test_attention_append<mxfp4_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp4_rocm, nk_attention_packed_shape_mxfp4_rocm,
                    nk_attention_pack_mxfp4_rocm, nk_attention_append_mxfp4_rocm);
    run_kernel_case("nk_attention_append_mxfp6e2m3_rocm", test_attention_append<mxfp6e2m3_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp6e2m3_rocm, nk_attention_packed_shape_mxfp6e2m3_rocm,
                    nk_attention_pack_mxfp6e2m3_rocm, nk_attention_append_mxfp6e2m3_rocm);
    run_kernel_case("nk_attention_append_mxfp6e3m2_rocm", test_attention_append<mxfp6e3m2_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp6e3m2_rocm, nk_attention_packed_shape_mxfp6e3m2_rocm,
                    nk_attention_pack_mxfp6e3m2_rocm, nk_attention_append_mxfp6e3m2_rocm);
    run_kernel_case("nk_attention_append_mxfp8e4m3_rocm", test_attention_append<mxfp8e4m3_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp8e4m3_rocm, nk_attention_packed_shape_mxfp8e4m3_rocm,
                    nk_attention_pack_mxfp8e4m3_rocm, nk_attention_append_mxfp8e4m3_rocm);
    run_kernel_case("nk_attention_append_mxfp8e5m2_rocm", test_attention_append<mxfp8e5m2_t, rocm_backend_t>, rocm,
                    nk_attention_pack_size_mxfp8e5m2_rocm, nk_attention_packed_shape_mxfp8e5m2_rocm,
                    nk_attention_pack_mxfp8e5m2_rocm, nk_attention_append_mxfp8e5m2_rocm);
    run_kernel_case("nk_attention_packed_i8_rocm",
                    test_attention_packed<i8_t, rocm_backend_t, attention_weights_t::bits_8_k>, rocm,
                    nk_attention_pack_size_i8_rocm, nk_attention_pack_i8_rocm,
                    with_workspace(nk_attention_packed_i8_rocm, nk_attention_packed_workspace_i8_rocm));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_rocm", test_attention_packed_gradients<bf16_t, rocm_backend_t>, rocm,
        nk_attention_pack_size_bf16_rocm, nk_attention_pack_bf16_rocm,
        with_workspace(nk_attention_packed_gradients_bf16_rocm, nk_attention_packed_gradients_workspace_bf16_rocm));
    run_kernel_case("nk_attention_rope_f32_rocm", test_attention_rope<f32_t, rocm_backend_t>, rocm,
                    nk_attention_rope_f32_rocm);
    run_kernel_case("nk_attention_rope_bf16_rocm", test_attention_rope<bf16_t, rocm_backend_t>, rocm,
                    nk_attention_rope_bf16_rocm);
    run_kernel_case("nk_attention_rope_e4m3_rocm", test_attention_rope<e4m3_t, rocm_backend_t>, rocm,
                    nk_attention_rope_e4m3_rocm);
    run_kernel_case("nk_haversines_packed_f64_rocm",
                    test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k, rocm_backend_t>, rocm,
                    nk_haversines_pack_size_f64_rocm, nk_haversines_pack_f64_rocm, nk_haversines_packed_f64_rocm);
    run_kernel_case("nk_vincentys_packed_f64_rocm",
                    test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k, rocm_backend_t>, rocm,
                    nk_vincentys_pack_size_f64_rocm, nk_vincentys_pack_f64_rocm, nk_vincentys_packed_f64_rocm);
    run_kernel_case("nk_clearances_packed_f32_rocm", test_terrain_packed<f32_t, rocm_backend_t>, rocm,
                    nk_terrain_pack_size_f32_rocm, nk_terrain_pack_f32_rocm, nk_terrain_heights_packed_f32_rocm,
                    nk_clearances_packed_f32_rocm);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f32_rocm",
        test_transport_packed<f32_t, nk_kernel_wassersteinprocrustes_packed_k, rocm_backend_t, device_pack_f32_rocm>,
        rocm, nk_wassersteinprocrustes_packed_workspace_f32_rocm, nk_wassersteinprocrustes_packed_f32_rocm);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f16_rocm",
        test_transport_packed<f16_t, nk_kernel_wassersteinprocrustes_packed_k, rocm_backend_t, device_pack_f16_rocm>,
        rocm, nk_wassersteinprocrustes_packed_workspace_f16_rocm, nk_wassersteinprocrustes_packed_f16_rocm);
    run_kernel_case("test_transport_concurrent<f32_t, rocm_backend_t>(nk_wassersteinprocrustes_packed_f32_rocm)",
                    test_transport_concurrent<f32_t, rocm_backend_t>, rocm,
                    nk_wassersteinprocrustes_packed_workspace_f32_rocm, nk_wassersteinprocrustes_packed_f32_rocm);
    run_kernel_case(
        "nk_gromovwassersteins_packed_f32_rocm",
        test_transport_packed<f32_t, nk_kernel_gromovwassersteins_packed_k, rocm_backend_t, device_pack_f32_rocm>, rocm,
        nk_gromovwassersteins_packed_workspace_f32_rocm, nk_gromovwassersteins_packed_f32_rocm);
    run_kernel_case(
        "nk_gromovwassersteins_packed_f16_rocm",
        test_transport_packed<f16_t, nk_kernel_gromovwassersteins_packed_k, rocm_backend_t, device_pack_f16_rocm>, rocm,
        nk_gromovwassersteins_packed_workspace_f16_rocm, nk_gromovwassersteins_packed_f16_rocm);
    run_kernel_case("nk_rmsds_packed_f16_rocm", test_rmsds_packed<f16_t, rocm_backend_t, device_pack_f16_rocm>, rocm,
                    nk_rmsds_packed_f16_rocm);
    run_kernel_case("nk_hausdorffs_packed_f16_rocm",
                    test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t, device_pack_f16_rocm>, rocm,
                    nk_hausdorffs_packed_f16_rocm);
    run_kernel_case("nk_chamfers_packed_f16_rocm",
                    test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, rocm_backend_t, device_pack_f16_rocm>, rocm,
                    nk_chamfers_packed_f16_rocm);
    run_kernel_case("nk_rmsds_packed_f32_rocm", test_rmsds_packed<f32_t, rocm_backend_t, device_pack_f32_rocm>, rocm,
                    nk_rmsds_packed_f32_rocm);
    run_kernel_case("nk_hausdorffs_packed_f32_rocm",
                    test_shapes_flips<f32_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t, device_pack_f32_rocm>, rocm,
                    nk_hausdorffs_packed_f32_rocm);
    run_kernel_case("nk_chamfers_packed_f32_rocm",
                    test_shapes_flips<f32_t, nk_kernel_chamfers_packed_k, rocm_backend_t, device_pack_f32_rocm>, rocm,
                    nk_chamfers_packed_f32_rocm);
    run_kernel_case("nk_rmsds_packed_f64_rocm", test_rmsds_packed<f64_t, rocm_backend_t>, rocm,
                    nk_rmsds_packed_f64_rocm);
    run_kernel_case("nk_shapes_pack_f64_rocm", test_shapes_pack_device<f64_t, rocm_backend_t>, rocm,
                    nk_shapes_pack_size_f64_rocm, nk_shapes_pack_f64_rocm, nk_shapes_pack_normalized_f64_rocm);
    run_kernel_case("nk_shapes_pack_f32_rocm", test_shapes_pack_device<f32_t, rocm_backend_t>, rocm,
                    nk_shapes_pack_size_f32_rocm, nk_shapes_pack_f32_rocm, nk_shapes_pack_normalized_f32_rocm);
    run_kernel_case("nk_shapes_pack_f16_rocm", test_shapes_pack_device<f16_t, rocm_backend_t>, rocm,
                    nk_shapes_pack_size_f16_rocm, nk_shapes_pack_f16_rocm, nk_shapes_pack_normalized_f16_rocm);
    run_kernel_case("test_shapes_rows<f32_t, rocm_backend_t>(nk_hausdorffs_packed_f32_rocm)",
                    test_shapes_rows<f32_t, nk_kernel_hausdorffs_packed_k, rocm_backend_t>, rocm, nullptr,
                    nk_hausdorffs_packed_f32_rocm);
    run_kernel_case("test_shapes_rows<f32_t, rocm_backend_t>(nk_wassersteinprocrustes_packed_f32_rocm)",
                    test_shapes_rows<f32_t, nk_kernel_wassersteinprocrustes_packed_k, rocm_backend_t>, rocm,
                    nk_wassersteinprocrustes_packed_workspace_f32_rocm, nk_wassersteinprocrustes_packed_f32_rocm);
    run_kernel_case("nk_alignment_f64_rocm", test_alignments_device<f64_t, rocm_backend_t>, rocm,
                    nk_alignment_workspace_f64_rocm, nk_alignment_f64_rocm, nk_warping_f64_rocm);
    run_kernel_case("nk_alignment_f32_rocm", test_alignments_device<f32_t, rocm_backend_t>, rocm,
                    nk_alignment_workspace_f32_rocm, nk_alignment_f32_rocm, nk_warping_f32_rocm);
    run_kernel_case("nk_superposition_f64_rocm", test_superposition_device<f64_t, rocm_backend_t>, rocm,
                    nk_superposition_f64_rocm);
    run_kernel_case("nk_superposition_f32_rocm", test_superposition_device<f32_t, rocm_backend_t>, rocm,
                    nk_superposition_f32_rocm);
    run_kernel_case("nk_warpingprocrustes_packed_f32_rocm", test_warpingprocrustes_device<f32_t, rocm_backend_t>, rocm,
                    warpingprocrustes_batched<nk_warpingprocrustes_packed_workspace_f32_rocm,
                                              nk_warpingprocrustes_packed_f32_rocm>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_rocm", test_warpingprocrustes_device<f16_t, rocm_backend_t>, rocm,
                    warpingprocrustes_batched<nk_warpingprocrustes_packed_workspace_f16_rocm,
                                              nk_warpingprocrustes_packed_f16_rocm>);

    run_kernel_case("nk_reduce_moments_f32_rocm", test_reduce_moments<f32_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_f32_rocm);
    run_kernel_case("nk_reduce_moments_f64_rocm", test_reduce_moments<f64_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_f64_rocm);
    run_kernel_case("nk_reduce_moments_i8_rocm", test_reduce_moments<i8_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_i8_rocm);
    run_kernel_case("nk_reduce_moments_u8_rocm", test_reduce_moments<u8_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_u8_rocm);
    run_kernel_case("nk_reduce_moments_i16_rocm", test_reduce_moments<i16_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_i16_rocm);
    run_kernel_case("nk_reduce_moments_u16_rocm", test_reduce_moments<u16_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_u16_rocm);
    run_kernel_case("nk_reduce_moments_i32_rocm", test_reduce_moments<i32_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_i32_rocm);
    run_kernel_case("nk_reduce_moments_u32_rocm", test_reduce_moments<u32_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_u32_rocm);
    run_kernel_case("nk_reduce_moments_i64_rocm", test_reduce_moments<i64_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_i64_rocm);
    run_kernel_case("nk_reduce_moments_u64_rocm", test_reduce_moments<u64_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_u64_rocm);
    run_kernel_case("nk_reduce_moments_f16_rocm", test_reduce_moments<f16_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_f16_rocm);
    run_kernel_case("nk_reduce_moments_bf16_rocm", test_reduce_moments<bf16_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_bf16_rocm);
    run_kernel_case("nk_reduce_moments_e4m3_rocm", test_reduce_moments<e4m3_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_e4m3_rocm);
    run_kernel_case("nk_reduce_moments_e5m2_rocm", test_reduce_moments<e5m2_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_e5m2_rocm);
    run_kernel_case("nk_reduce_moments_e2m3_rocm", test_reduce_moments<e2m3_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_e2m3_rocm);
    run_kernel_case("nk_reduce_moments_e3m2_rocm", test_reduce_moments<e3m2_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_e3m2_rocm);
    run_kernel_case("nk_reduce_moments_e2m1_rocm", test_reduce_moments<e2m1x2_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_e2m1_rocm);
    run_kernel_case("nk_reduce_moments_i4_rocm", test_reduce_moments<i4x2_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_i4_rocm);
    run_kernel_case("nk_reduce_moments_u4_rocm", test_reduce_moments<u4x2_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_u4_rocm);
    run_kernel_case("nk_reduce_moments_u1_rocm", test_reduce_moments<u1x8_t, rocm_backend_t>, rocm,
                    nk_reduce_moments_u1_rocm);
    run_kernel_case("nk_reduce_minmax_f32_rocm", test_reduce_minmax<f32_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_f32_rocm);
    run_kernel_case("nk_reduce_minmax_f64_rocm", test_reduce_minmax<f64_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_f64_rocm);
    run_kernel_case("nk_reduce_minmax_i8_rocm", test_reduce_minmax<i8_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_i8_rocm);
    run_kernel_case("nk_reduce_minmax_u8_rocm", test_reduce_minmax<u8_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_u8_rocm);
    run_kernel_case("nk_reduce_minmax_i16_rocm", test_reduce_minmax<i16_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_i16_rocm);
    run_kernel_case("nk_reduce_minmax_u16_rocm", test_reduce_minmax<u16_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_u16_rocm);
    run_kernel_case("nk_reduce_minmax_i32_rocm", test_reduce_minmax<i32_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_i32_rocm);
    run_kernel_case("nk_reduce_minmax_u32_rocm", test_reduce_minmax<u32_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_u32_rocm);
    run_kernel_case("nk_reduce_minmax_i64_rocm", test_reduce_minmax<i64_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_i64_rocm);
    run_kernel_case("nk_reduce_minmax_u64_rocm", test_reduce_minmax<u64_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_u64_rocm);
    run_kernel_case("nk_reduce_minmax_f16_rocm", test_reduce_minmax<f16_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_f16_rocm);
    run_kernel_case("nk_reduce_minmax_bf16_rocm", test_reduce_minmax<bf16_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_bf16_rocm);
    run_kernel_case("nk_reduce_minmax_e4m3_rocm", test_reduce_minmax<e4m3_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_e4m3_rocm);
    run_kernel_case("nk_reduce_minmax_e5m2_rocm", test_reduce_minmax<e5m2_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_e5m2_rocm);
    run_kernel_case("nk_reduce_minmax_e2m3_rocm", test_reduce_minmax<e2m3_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_e2m3_rocm);
    run_kernel_case("nk_reduce_minmax_e3m2_rocm", test_reduce_minmax<e3m2_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_e3m2_rocm);
    run_kernel_case("nk_reduce_minmax_i4_rocm", test_reduce_minmax<i4x2_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_i4_rocm);
    run_kernel_case("nk_reduce_minmax_u4_rocm", test_reduce_minmax<u4x2_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_u4_rocm);
    run_kernel_case("nk_reduce_minmax_u1_rocm", test_reduce_minmax<u1x8_t, rocm_backend_t>, rocm,
                    nk_reduce_minmax_u1_rocm);

#if NUMKONG_TARGET_CDNA3
    auto const cdna3 = nk_cap_cdna3_k;
    run_kernel_case("nk_dots_packed_bf16_cdna3", test_dots_packed<bf16_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_bf16_cdna3, nk_dots_packed_shape_bf16_cdna3, nk_dots_pack_bf16_cdna3,
                    with_workspace(nk_dots_packed_bf16_cdna3, nk_dots_packed_workspace_bf16_cdna3),
                    nk_dots_pack_transposed_bf16_cdna3, nk_angulars_packed_bf16_cdna3);
    run_kernel_case("test_dots_launch_contract<bf16_t, rocm_backend_t>(nk_dots_packed_bf16_cdna3)",
                    test_dots_launch_contract<bf16_t, rocm_backend_t>, cdna3, nk_dots_pack_size_bf16_cdna3,
                    nk_dots_pack_bf16_cdna3, nk_dots_packed_bf16_cdna3, nk_dots_symmetric_bf16_cdna3);
    run_kernel_case("nk_dots_symmetric_bf16_cdna3", test_dots_symmetric<bf16_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_bf16_cdna3, nk_dots_symmetric_workspace_bf16_cdna3));
    run_kernel_case("nk_dots_packed_f16_cdna3", test_dots_packed<f16_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_f16_cdna3, nk_dots_packed_shape_f16_cdna3, nk_dots_pack_f16_cdna3,
                    with_workspace(nk_dots_packed_f16_cdna3, nk_dots_packed_workspace_f16_cdna3),
                    nk_dots_pack_transposed_f16_cdna3, nk_angulars_packed_f16_cdna3);
    run_kernel_case("test_dots_launch_contract<f16_t, rocm_backend_t>(nk_dots_packed_f16_cdna3)",
                    test_dots_launch_contract<f16_t, rocm_backend_t>, cdna3, nk_dots_pack_size_f16_cdna3,
                    nk_dots_pack_f16_cdna3, nk_dots_packed_f16_cdna3, nk_dots_symmetric_f16_cdna3);
    run_kernel_case("nk_dots_symmetric_f16_cdna3", test_dots_symmetric<f16_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_f16_cdna3, nk_dots_symmetric_workspace_f16_cdna3));
    run_kernel_case("nk_dots_packed_e5m2_cdna3", test_dots_packed<e5m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e5m2_cdna3, nk_dots_packed_shape_e5m2_cdna3, nk_dots_pack_e5m2_cdna3,
                    with_workspace(nk_dots_packed_e5m2_cdna3, nk_dots_packed_workspace_e5m2_cdna3));
    run_kernel_case("test_dots_launch_contract<e5m2_t, rocm_backend_t>(nk_dots_packed_e5m2_cdna3)",
                    test_dots_launch_contract<e5m2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_e5m2_cdna3,
                    nk_dots_pack_e5m2_cdna3, nk_dots_packed_e5m2_cdna3, nk_dots_symmetric_e5m2_cdna3);
    run_kernel_case("nk_dots_symmetric_e5m2_cdna3", test_dots_symmetric<e5m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_e5m2_cdna3, nk_dots_symmetric_workspace_e5m2_cdna3));
    run_kernel_case("nk_dots_packed_e4m3_cdna3", test_dots_packed<e4m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e4m3_cdna3, nk_dots_packed_shape_e4m3_cdna3, nk_dots_pack_e4m3_cdna3,
                    with_workspace(nk_dots_packed_e4m3_cdna3, nk_dots_packed_workspace_e4m3_cdna3));
    run_kernel_case("test_dots_launch_contract<e4m3_t, rocm_backend_t>(nk_dots_packed_e4m3_cdna3)",
                    test_dots_launch_contract<e4m3_t, rocm_backend_t>, cdna3, nk_dots_pack_size_e4m3_cdna3,
                    nk_dots_pack_e4m3_cdna3, nk_dots_packed_e4m3_cdna3, nk_dots_symmetric_e4m3_cdna3);
    run_kernel_case("nk_dots_symmetric_e4m3_cdna3", test_dots_symmetric<e4m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_e4m3_cdna3, nk_dots_symmetric_workspace_e4m3_cdna3));
    run_kernel_case("nk_dots_packed_e3m2_cdna3", test_dots_packed<e3m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e3m2_cdna3, nk_dots_packed_shape_e3m2_cdna3, nk_dots_pack_e3m2_cdna3,
                    with_workspace(nk_dots_packed_e3m2_cdna3, nk_dots_packed_workspace_e3m2_cdna3));
    run_kernel_case("test_dots_launch_contract<e3m2_t, rocm_backend_t>(nk_dots_packed_e3m2_cdna3)",
                    test_dots_launch_contract<e3m2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_e3m2_cdna3,
                    nk_dots_pack_e3m2_cdna3, nk_dots_packed_e3m2_cdna3, nk_dots_symmetric_e3m2_cdna3);
    run_kernel_case("nk_dots_symmetric_e3m2_cdna3", test_dots_symmetric<e3m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_e3m2_cdna3, nk_dots_symmetric_workspace_e3m2_cdna3));
    run_kernel_case("nk_dots_packed_e2m3_cdna3", test_dots_packed<e2m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e2m3_cdna3, nk_dots_packed_shape_e2m3_cdna3, nk_dots_pack_e2m3_cdna3,
                    with_workspace(nk_dots_packed_e2m3_cdna3, nk_dots_packed_workspace_e2m3_cdna3));
    run_kernel_case("test_dots_launch_contract<e2m3_t, rocm_backend_t>(nk_dots_packed_e2m3_cdna3)",
                    test_dots_launch_contract<e2m3_t, rocm_backend_t>, cdna3, nk_dots_pack_size_e2m3_cdna3,
                    nk_dots_pack_e2m3_cdna3, nk_dots_packed_e2m3_cdna3, nk_dots_symmetric_e2m3_cdna3);
    run_kernel_case("nk_dots_symmetric_e2m3_cdna3", test_dots_symmetric<e2m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_e2m3_cdna3, nk_dots_symmetric_workspace_e2m3_cdna3));
    run_kernel_case("nk_dots_packed_e2m1_cdna3", test_dots_packed<e2m1x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e2m1_cdna3, nk_dots_packed_shape_e2m1_cdna3, nk_dots_pack_e2m1_cdna3,
                    with_workspace(nk_dots_packed_e2m1_cdna3, nk_dots_packed_workspace_e2m1_cdna3));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, rocm_backend_t>(nk_dots_packed_e2m1_cdna3)",
                    test_dots_launch_contract<e2m1x2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_e2m1_cdna3,
                    nk_dots_pack_e2m1_cdna3, nk_dots_packed_e2m1_cdna3, nk_dots_symmetric_e2m1_cdna3);
    run_kernel_case("nk_dots_symmetric_e2m1_cdna3", test_dots_symmetric<e2m1x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_e2m1_cdna3, nk_dots_symmetric_workspace_e2m1_cdna3));
    run_kernel_case("nk_dots_packed_i8_cdna3", test_dots_packed<i8_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_i8_cdna3, nk_dots_packed_shape_i8_cdna3, nk_dots_pack_i8_cdna3,
                    with_workspace(nk_dots_packed_i8_cdna3, nk_dots_packed_workspace_i8_cdna3));
    run_kernel_case("test_dots_launch_contract<i8_t, rocm_backend_t>(nk_dots_packed_i8_cdna3)",
                    test_dots_launch_contract<i8_t, rocm_backend_t>, cdna3, nk_dots_pack_size_i8_cdna3,
                    nk_dots_pack_i8_cdna3, nk_dots_packed_i8_cdna3, nk_dots_symmetric_i8_cdna3);
    run_kernel_case("nk_dots_symmetric_i8_cdna3", test_dots_symmetric<i8_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_i8_cdna3, nk_dots_symmetric_workspace_i8_cdna3));
    run_kernel_case("nk_dots_packed_i4_cdna3", test_dots_packed<i4x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_i4_cdna3, nk_dots_packed_shape_i4_cdna3, nk_dots_pack_i4_cdna3,
                    with_workspace(nk_dots_packed_i4_cdna3, nk_dots_packed_workspace_i4_cdna3));
    run_kernel_case("test_dots_launch_contract<i4x2_t, rocm_backend_t>(nk_dots_packed_i4_cdna3)",
                    test_dots_launch_contract<i4x2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_i4_cdna3,
                    nk_dots_pack_i4_cdna3, nk_dots_packed_i4_cdna3, nk_dots_symmetric_i4_cdna3);
    run_kernel_case("nk_dots_symmetric_i4_cdna3", test_dots_symmetric<i4x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_i4_cdna3, nk_dots_symmetric_workspace_i4_cdna3));
    run_kernel_case("nk_dots_packed_u8_cdna3", test_dots_packed<u8_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_u8_cdna3, nk_dots_packed_shape_u8_cdna3, nk_dots_pack_u8_cdna3,
                    with_workspace(nk_dots_packed_u8_cdna3, nk_dots_packed_workspace_u8_cdna3));
    run_kernel_case("test_dots_launch_contract<u8_t, rocm_backend_t>(nk_dots_packed_u8_cdna3)",
                    test_dots_launch_contract<u8_t, rocm_backend_t>, cdna3, nk_dots_pack_size_u8_cdna3,
                    nk_dots_pack_u8_cdna3, nk_dots_packed_u8_cdna3, nk_dots_symmetric_u8_cdna3);
    run_kernel_case("nk_dots_symmetric_u8_cdna3", test_dots_symmetric<u8_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_u8_cdna3, nk_dots_symmetric_workspace_u8_cdna3));
    run_kernel_case("nk_dots_packed_u4_cdna3", test_dots_packed<u4x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_u4_cdna3, nk_dots_packed_shape_u4_cdna3, nk_dots_pack_u4_cdna3,
                    with_workspace(nk_dots_packed_u4_cdna3, nk_dots_packed_workspace_u4_cdna3));
    run_kernel_case("test_dots_launch_contract<u4x2_t, rocm_backend_t>(nk_dots_packed_u4_cdna3)",
                    test_dots_launch_contract<u4x2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_u4_cdna3,
                    nk_dots_pack_u4_cdna3, nk_dots_packed_u4_cdna3, nk_dots_symmetric_u4_cdna3);
    run_kernel_case("nk_dots_symmetric_u4_cdna3", test_dots_symmetric<u4x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_u4_cdna3, nk_dots_symmetric_workspace_u4_cdna3));
    run_kernel_case("nk_dots_packed_nvfp4_cdna3", test_dots_packed<nvfp4_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_nvfp4_cdna3, nk_dots_packed_shape_nvfp4_cdna3, nk_dots_pack_nvfp4_cdna3,
                    with_workspace(nk_dots_packed_nvfp4_cdna3, nk_dots_packed_workspace_nvfp4_cdna3));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, rocm_backend_t>(nk_dots_packed_nvfp4_cdna3)",
                    test_dots_launch_contract<nvfp4_t, rocm_backend_t>, cdna3, nk_dots_pack_size_nvfp4_cdna3,
                    nk_dots_pack_nvfp4_cdna3, nk_dots_packed_nvfp4_cdna3, nk_dots_symmetric_nvfp4_cdna3);
    run_kernel_case("nk_dots_symmetric_nvfp4_cdna3", test_dots_symmetric<nvfp4_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_nvfp4_cdna3, nk_dots_symmetric_workspace_nvfp4_cdna3));
    run_kernel_case("nk_dots_packed_mxfp4_cdna3", test_dots_packed<mxfp4_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp4_cdna3, nk_dots_packed_shape_mxfp4_cdna3, nk_dots_pack_mxfp4_cdna3,
                    with_workspace(nk_dots_packed_mxfp4_cdna3, nk_dots_packed_workspace_mxfp4_cdna3));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, rocm_backend_t>(nk_dots_packed_mxfp4_cdna3)",
                    test_dots_launch_contract<mxfp4_t, rocm_backend_t>, cdna3, nk_dots_pack_size_mxfp4_cdna3,
                    nk_dots_pack_mxfp4_cdna3, nk_dots_packed_mxfp4_cdna3, nk_dots_symmetric_mxfp4_cdna3);
    run_kernel_case("nk_dots_symmetric_mxfp4_cdna3", test_dots_symmetric<mxfp4_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_mxfp4_cdna3, nk_dots_symmetric_workspace_mxfp4_cdna3));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_cdna3", test_dots_packed<mxfp6e2m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp6e2m3_cdna3, nk_dots_packed_shape_mxfp6e2m3_cdna3,
                    nk_dots_pack_mxfp6e2m3_cdna3,
                    with_workspace(nk_dots_packed_mxfp6e2m3_cdna3, nk_dots_packed_workspace_mxfp6e2m3_cdna3));
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, rocm_backend_t>(nk_dots_packed_mxfp6e2m3_cdna3)",
                    test_dots_launch_contract<mxfp6e2m3_t, rocm_backend_t>, cdna3, nk_dots_pack_size_mxfp6e2m3_cdna3,
                    nk_dots_pack_mxfp6e2m3_cdna3, nk_dots_packed_mxfp6e2m3_cdna3, nk_dots_symmetric_mxfp6e2m3_cdna3);
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_cdna3", test_dots_symmetric<mxfp6e2m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_cdna3, nk_dots_symmetric_workspace_mxfp6e2m3_cdna3));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_cdna3", test_dots_packed<mxfp6e3m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp6e3m2_cdna3, nk_dots_packed_shape_mxfp6e3m2_cdna3,
                    nk_dots_pack_mxfp6e3m2_cdna3,
                    with_workspace(nk_dots_packed_mxfp6e3m2_cdna3, nk_dots_packed_workspace_mxfp6e3m2_cdna3));
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, rocm_backend_t>(nk_dots_packed_mxfp6e3m2_cdna3)",
                    test_dots_launch_contract<mxfp6e3m2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_mxfp6e3m2_cdna3,
                    nk_dots_pack_mxfp6e3m2_cdna3, nk_dots_packed_mxfp6e3m2_cdna3, nk_dots_symmetric_mxfp6e3m2_cdna3);
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_cdna3", test_dots_symmetric<mxfp6e3m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_cdna3, nk_dots_symmetric_workspace_mxfp6e3m2_cdna3));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_cdna3", test_dots_packed<mxfp8e4m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp8e4m3_cdna3, nk_dots_packed_shape_mxfp8e4m3_cdna3,
                    nk_dots_pack_mxfp8e4m3_cdna3,
                    with_workspace(nk_dots_packed_mxfp8e4m3_cdna3, nk_dots_packed_workspace_mxfp8e4m3_cdna3));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, rocm_backend_t>(nk_dots_packed_mxfp8e4m3_cdna3)",
                    test_dots_launch_contract<mxfp8e4m3_t, rocm_backend_t>, cdna3, nk_dots_pack_size_mxfp8e4m3_cdna3,
                    nk_dots_pack_mxfp8e4m3_cdna3, nk_dots_packed_mxfp8e4m3_cdna3, nk_dots_symmetric_mxfp8e4m3_cdna3);
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_cdna3", test_dots_symmetric<mxfp8e4m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_cdna3, nk_dots_symmetric_workspace_mxfp8e4m3_cdna3));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_cdna3", test_dots_packed<mxfp8e5m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp8e5m2_cdna3, nk_dots_packed_shape_mxfp8e5m2_cdna3,
                    nk_dots_pack_mxfp8e5m2_cdna3,
                    with_workspace(nk_dots_packed_mxfp8e5m2_cdna3, nk_dots_packed_workspace_mxfp8e5m2_cdna3));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, rocm_backend_t>(nk_dots_packed_mxfp8e5m2_cdna3)",
                    test_dots_launch_contract<mxfp8e5m2_t, rocm_backend_t>, cdna3, nk_dots_pack_size_mxfp8e5m2_cdna3,
                    nk_dots_pack_mxfp8e5m2_cdna3, nk_dots_packed_mxfp8e5m2_cdna3, nk_dots_symmetric_mxfp8e5m2_cdna3);
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_cdna3", test_dots_symmetric<mxfp8e5m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_cdna3, nk_dots_symmetric_workspace_mxfp8e5m2_cdna3));
    run_kernel_case("nk_angulars_packed_bf16_cdna3", test_angulars_packed<bf16_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_bf16_cdna3, nk_dots_pack_bf16_cdna3,
                    with_workspace(nk_angulars_packed_bf16_cdna3, nk_angulars_packed_workspace_bf16_cdna3));
    run_kernel_case("nk_angulars_symmetric_bf16_cdna3", test_angulars_symmetric<bf16_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_bf16_cdna3, nk_angulars_symmetric_workspace_bf16_cdna3));
    run_kernel_case("nk_euclideans_packed_bf16_cdna3", test_euclideans_packed<bf16_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_bf16_cdna3, nk_dots_pack_bf16_cdna3,
                    with_workspace(nk_euclideans_packed_bf16_cdna3, nk_euclideans_packed_workspace_bf16_cdna3));
    run_kernel_case("nk_euclideans_symmetric_bf16_cdna3", test_euclideans_symmetric<bf16_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_bf16_cdna3, nk_euclideans_symmetric_workspace_bf16_cdna3));
    run_kernel_case("nk_angulars_packed_f16_cdna3", test_angulars_packed<f16_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_f16_cdna3, nk_dots_pack_f16_cdna3,
                    with_workspace(nk_angulars_packed_f16_cdna3, nk_angulars_packed_workspace_f16_cdna3));
    run_kernel_case("nk_angulars_symmetric_f16_cdna3", test_angulars_symmetric<f16_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_f16_cdna3, nk_angulars_symmetric_workspace_f16_cdna3));
    run_kernel_case("nk_euclideans_packed_f16_cdna3", test_euclideans_packed<f16_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_f16_cdna3, nk_dots_pack_f16_cdna3,
                    with_workspace(nk_euclideans_packed_f16_cdna3, nk_euclideans_packed_workspace_f16_cdna3));
    run_kernel_case("nk_euclideans_symmetric_f16_cdna3", test_euclideans_symmetric<f16_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_f16_cdna3, nk_euclideans_symmetric_workspace_f16_cdna3));
    run_kernel_case("nk_angulars_packed_e5m2_cdna3", test_angulars_packed<e5m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e5m2_cdna3, nk_dots_pack_e5m2_cdna3,
                    with_workspace(nk_angulars_packed_e5m2_cdna3, nk_angulars_packed_workspace_e5m2_cdna3));
    run_kernel_case("nk_angulars_symmetric_e5m2_cdna3", test_angulars_symmetric<e5m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_e5m2_cdna3, nk_angulars_symmetric_workspace_e5m2_cdna3));
    run_kernel_case("nk_euclideans_packed_e5m2_cdna3", test_euclideans_packed<e5m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e5m2_cdna3, nk_dots_pack_e5m2_cdna3,
                    with_workspace(nk_euclideans_packed_e5m2_cdna3, nk_euclideans_packed_workspace_e5m2_cdna3));
    run_kernel_case("nk_euclideans_symmetric_e5m2_cdna3", test_euclideans_symmetric<e5m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_e5m2_cdna3, nk_euclideans_symmetric_workspace_e5m2_cdna3));
    run_kernel_case("nk_angulars_packed_e4m3_cdna3", test_angulars_packed<e4m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e4m3_cdna3, nk_dots_pack_e4m3_cdna3,
                    with_workspace(nk_angulars_packed_e4m3_cdna3, nk_angulars_packed_workspace_e4m3_cdna3));
    run_kernel_case("nk_angulars_symmetric_e4m3_cdna3", test_angulars_symmetric<e4m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_e4m3_cdna3, nk_angulars_symmetric_workspace_e4m3_cdna3));
    run_kernel_case("nk_euclideans_packed_e4m3_cdna3", test_euclideans_packed<e4m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e4m3_cdna3, nk_dots_pack_e4m3_cdna3,
                    with_workspace(nk_euclideans_packed_e4m3_cdna3, nk_euclideans_packed_workspace_e4m3_cdna3));
    run_kernel_case("nk_euclideans_symmetric_e4m3_cdna3", test_euclideans_symmetric<e4m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_e4m3_cdna3, nk_euclideans_symmetric_workspace_e4m3_cdna3));
    run_kernel_case("nk_angulars_packed_e3m2_cdna3", test_angulars_packed<e3m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e3m2_cdna3, nk_dots_pack_e3m2_cdna3,
                    with_workspace(nk_angulars_packed_e3m2_cdna3, nk_angulars_packed_workspace_e3m2_cdna3));
    run_kernel_case("nk_angulars_symmetric_e3m2_cdna3", test_angulars_symmetric<e3m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_e3m2_cdna3, nk_angulars_symmetric_workspace_e3m2_cdna3));
    run_kernel_case("nk_euclideans_packed_e3m2_cdna3", test_euclideans_packed<e3m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e3m2_cdna3, nk_dots_pack_e3m2_cdna3,
                    with_workspace(nk_euclideans_packed_e3m2_cdna3, nk_euclideans_packed_workspace_e3m2_cdna3));
    run_kernel_case("nk_euclideans_symmetric_e3m2_cdna3", test_euclideans_symmetric<e3m2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_e3m2_cdna3, nk_euclideans_symmetric_workspace_e3m2_cdna3));
    run_kernel_case("nk_angulars_packed_e2m3_cdna3", test_angulars_packed<e2m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e2m3_cdna3, nk_dots_pack_e2m3_cdna3,
                    with_workspace(nk_angulars_packed_e2m3_cdna3, nk_angulars_packed_workspace_e2m3_cdna3));
    run_kernel_case("nk_angulars_symmetric_e2m3_cdna3", test_angulars_symmetric<e2m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_e2m3_cdna3, nk_angulars_symmetric_workspace_e2m3_cdna3));
    run_kernel_case("nk_euclideans_packed_e2m3_cdna3", test_euclideans_packed<e2m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e2m3_cdna3, nk_dots_pack_e2m3_cdna3,
                    with_workspace(nk_euclideans_packed_e2m3_cdna3, nk_euclideans_packed_workspace_e2m3_cdna3));
    run_kernel_case("nk_euclideans_symmetric_e2m3_cdna3", test_euclideans_symmetric<e2m3_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_e2m3_cdna3, nk_euclideans_symmetric_workspace_e2m3_cdna3));
    run_kernel_case("nk_angulars_packed_e2m1_cdna3", test_angulars_packed<e2m1x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e2m1_cdna3, nk_dots_pack_e2m1_cdna3,
                    with_workspace(nk_angulars_packed_e2m1_cdna3, nk_angulars_packed_workspace_e2m1_cdna3));
    run_kernel_case("nk_angulars_symmetric_e2m1_cdna3", test_angulars_symmetric<e2m1x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_e2m1_cdna3, nk_angulars_symmetric_workspace_e2m1_cdna3));
    run_kernel_case("nk_euclideans_packed_e2m1_cdna3", test_euclideans_packed<e2m1x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_e2m1_cdna3, nk_dots_pack_e2m1_cdna3,
                    with_workspace(nk_euclideans_packed_e2m1_cdna3, nk_euclideans_packed_workspace_e2m1_cdna3));
    run_kernel_case("nk_euclideans_symmetric_e2m1_cdna3", test_euclideans_symmetric<e2m1x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_e2m1_cdna3, nk_euclideans_symmetric_workspace_e2m1_cdna3));
    run_kernel_case("nk_angulars_packed_nvfp4_cdna3", test_angulars_packed<nvfp4_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_nvfp4_cdna3, nk_dots_pack_nvfp4_cdna3,
                    with_workspace(nk_angulars_packed_nvfp4_cdna3, nk_angulars_packed_workspace_nvfp4_cdna3));
    run_kernel_case("nk_angulars_symmetric_nvfp4_cdna3", test_angulars_symmetric<nvfp4_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_nvfp4_cdna3, nk_angulars_symmetric_workspace_nvfp4_cdna3));
    run_kernel_case("nk_euclideans_packed_nvfp4_cdna3", test_euclideans_packed<nvfp4_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_nvfp4_cdna3, nk_dots_pack_nvfp4_cdna3,
                    with_workspace(nk_euclideans_packed_nvfp4_cdna3, nk_euclideans_packed_workspace_nvfp4_cdna3));
    run_kernel_case("nk_euclideans_symmetric_nvfp4_cdna3", test_euclideans_symmetric<nvfp4_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_nvfp4_cdna3, nk_euclideans_symmetric_workspace_nvfp4_cdna3));
    run_kernel_case("nk_angulars_packed_mxfp4_cdna3", test_angulars_packed<mxfp4_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp4_cdna3, nk_dots_pack_mxfp4_cdna3,
                    with_workspace(nk_angulars_packed_mxfp4_cdna3, nk_angulars_packed_workspace_mxfp4_cdna3));
    run_kernel_case("nk_angulars_symmetric_mxfp4_cdna3", test_angulars_symmetric<mxfp4_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_mxfp4_cdna3, nk_angulars_symmetric_workspace_mxfp4_cdna3));
    run_kernel_case("nk_euclideans_packed_mxfp4_cdna3", test_euclideans_packed<mxfp4_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp4_cdna3, nk_dots_pack_mxfp4_cdna3,
                    with_workspace(nk_euclideans_packed_mxfp4_cdna3, nk_euclideans_packed_workspace_mxfp4_cdna3));
    run_kernel_case("nk_euclideans_symmetric_mxfp4_cdna3", test_euclideans_symmetric<mxfp4_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_mxfp4_cdna3, nk_euclideans_symmetric_workspace_mxfp4_cdna3));
    run_kernel_case("nk_angulars_packed_mxfp6e2m3_cdna3", test_angulars_packed<mxfp6e2m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp6e2m3_cdna3, nk_dots_pack_mxfp6e2m3_cdna3,
                    with_workspace(nk_angulars_packed_mxfp6e2m3_cdna3, nk_angulars_packed_workspace_mxfp6e2m3_cdna3));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e2m3_cdna3", test_angulars_symmetric<mxfp6e2m3_t, rocm_backend_t>, cdna3,
        with_workspace(nk_angulars_symmetric_mxfp6e2m3_cdna3, nk_angulars_symmetric_workspace_mxfp6e2m3_cdna3));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e2m3_cdna3", test_euclideans_packed<mxfp6e2m3_t, rocm_backend_t>, cdna3,
        nk_dots_pack_size_mxfp6e2m3_cdna3, nk_dots_pack_mxfp6e2m3_cdna3,
        with_workspace(nk_euclideans_packed_mxfp6e2m3_cdna3, nk_euclideans_packed_workspace_mxfp6e2m3_cdna3));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e2m3_cdna3", test_euclideans_symmetric<mxfp6e2m3_t, rocm_backend_t>, cdna3,
        with_workspace(nk_euclideans_symmetric_mxfp6e2m3_cdna3, nk_euclideans_symmetric_workspace_mxfp6e2m3_cdna3));
    run_kernel_case("nk_angulars_packed_mxfp6e3m2_cdna3", test_angulars_packed<mxfp6e3m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp6e3m2_cdna3, nk_dots_pack_mxfp6e3m2_cdna3,
                    with_workspace(nk_angulars_packed_mxfp6e3m2_cdna3, nk_angulars_packed_workspace_mxfp6e3m2_cdna3));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e3m2_cdna3", test_angulars_symmetric<mxfp6e3m2_t, rocm_backend_t>, cdna3,
        with_workspace(nk_angulars_symmetric_mxfp6e3m2_cdna3, nk_angulars_symmetric_workspace_mxfp6e3m2_cdna3));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e3m2_cdna3", test_euclideans_packed<mxfp6e3m2_t, rocm_backend_t>, cdna3,
        nk_dots_pack_size_mxfp6e3m2_cdna3, nk_dots_pack_mxfp6e3m2_cdna3,
        with_workspace(nk_euclideans_packed_mxfp6e3m2_cdna3, nk_euclideans_packed_workspace_mxfp6e3m2_cdna3));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e3m2_cdna3", test_euclideans_symmetric<mxfp6e3m2_t, rocm_backend_t>, cdna3,
        with_workspace(nk_euclideans_symmetric_mxfp6e3m2_cdna3, nk_euclideans_symmetric_workspace_mxfp6e3m2_cdna3));
    run_kernel_case("nk_angulars_packed_mxfp8e4m3_cdna3", test_angulars_packed<mxfp8e4m3_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp8e4m3_cdna3, nk_dots_pack_mxfp8e4m3_cdna3,
                    with_workspace(nk_angulars_packed_mxfp8e4m3_cdna3, nk_angulars_packed_workspace_mxfp8e4m3_cdna3));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e4m3_cdna3", test_angulars_symmetric<mxfp8e4m3_t, rocm_backend_t>, cdna3,
        with_workspace(nk_angulars_symmetric_mxfp8e4m3_cdna3, nk_angulars_symmetric_workspace_mxfp8e4m3_cdna3));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e4m3_cdna3", test_euclideans_packed<mxfp8e4m3_t, rocm_backend_t>, cdna3,
        nk_dots_pack_size_mxfp8e4m3_cdna3, nk_dots_pack_mxfp8e4m3_cdna3,
        with_workspace(nk_euclideans_packed_mxfp8e4m3_cdna3, nk_euclideans_packed_workspace_mxfp8e4m3_cdna3));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e4m3_cdna3", test_euclideans_symmetric<mxfp8e4m3_t, rocm_backend_t>, cdna3,
        with_workspace(nk_euclideans_symmetric_mxfp8e4m3_cdna3, nk_euclideans_symmetric_workspace_mxfp8e4m3_cdna3));
    run_kernel_case("nk_angulars_packed_mxfp8e5m2_cdna3", test_angulars_packed<mxfp8e5m2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_mxfp8e5m2_cdna3, nk_dots_pack_mxfp8e5m2_cdna3,
                    with_workspace(nk_angulars_packed_mxfp8e5m2_cdna3, nk_angulars_packed_workspace_mxfp8e5m2_cdna3));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e5m2_cdna3", test_angulars_symmetric<mxfp8e5m2_t, rocm_backend_t>, cdna3,
        with_workspace(nk_angulars_symmetric_mxfp8e5m2_cdna3, nk_angulars_symmetric_workspace_mxfp8e5m2_cdna3));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e5m2_cdna3", test_euclideans_packed<mxfp8e5m2_t, rocm_backend_t>, cdna3,
        nk_dots_pack_size_mxfp8e5m2_cdna3, nk_dots_pack_mxfp8e5m2_cdna3,
        with_workspace(nk_euclideans_packed_mxfp8e5m2_cdna3, nk_euclideans_packed_workspace_mxfp8e5m2_cdna3));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e5m2_cdna3", test_euclideans_symmetric<mxfp8e5m2_t, rocm_backend_t>, cdna3,
        with_workspace(nk_euclideans_symmetric_mxfp8e5m2_cdna3, nk_euclideans_symmetric_workspace_mxfp8e5m2_cdna3));
    run_kernel_case("nk_angulars_packed_i8_cdna3", test_angulars_packed<i8_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_i8_cdna3, nk_dots_pack_i8_cdna3,
                    with_workspace(nk_angulars_packed_i8_cdna3, nk_angulars_packed_workspace_i8_cdna3));
    run_kernel_case("nk_angulars_symmetric_i8_cdna3", test_angulars_symmetric<i8_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_i8_cdna3, nk_angulars_symmetric_workspace_i8_cdna3));
    run_kernel_case("nk_euclideans_packed_i8_cdna3", test_euclideans_packed<i8_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_i8_cdna3, nk_dots_pack_i8_cdna3,
                    with_workspace(nk_euclideans_packed_i8_cdna3, nk_euclideans_packed_workspace_i8_cdna3));
    run_kernel_case("nk_euclideans_symmetric_i8_cdna3", test_euclideans_symmetric<i8_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_i8_cdna3, nk_euclideans_symmetric_workspace_i8_cdna3));
    run_kernel_case("nk_angulars_packed_i4_cdna3", test_angulars_packed<i4x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_i4_cdna3, nk_dots_pack_i4_cdna3,
                    with_workspace(nk_angulars_packed_i4_cdna3, nk_angulars_packed_workspace_i4_cdna3));
    run_kernel_case("nk_angulars_symmetric_i4_cdna3", test_angulars_symmetric<i4x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_i4_cdna3, nk_angulars_symmetric_workspace_i4_cdna3));
    run_kernel_case("nk_euclideans_packed_i4_cdna3", test_euclideans_packed<i4x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_i4_cdna3, nk_dots_pack_i4_cdna3,
                    with_workspace(nk_euclideans_packed_i4_cdna3, nk_euclideans_packed_workspace_i4_cdna3));
    run_kernel_case("nk_euclideans_symmetric_i4_cdna3", test_euclideans_symmetric<i4x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_i4_cdna3, nk_euclideans_symmetric_workspace_i4_cdna3));
    run_kernel_case("nk_angulars_packed_u8_cdna3", test_angulars_packed<u8_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_u8_cdna3, nk_dots_pack_u8_cdna3,
                    with_workspace(nk_angulars_packed_u8_cdna3, nk_angulars_packed_workspace_u8_cdna3));
    run_kernel_case("nk_angulars_symmetric_u8_cdna3", test_angulars_symmetric<u8_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_u8_cdna3, nk_angulars_symmetric_workspace_u8_cdna3));
    run_kernel_case("nk_euclideans_packed_u8_cdna3", test_euclideans_packed<u8_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_u8_cdna3, nk_dots_pack_u8_cdna3,
                    with_workspace(nk_euclideans_packed_u8_cdna3, nk_euclideans_packed_workspace_u8_cdna3));
    run_kernel_case("nk_euclideans_symmetric_u8_cdna3", test_euclideans_symmetric<u8_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_u8_cdna3, nk_euclideans_symmetric_workspace_u8_cdna3));
    run_kernel_case("nk_angulars_packed_u4_cdna3", test_angulars_packed<u4x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_u4_cdna3, nk_dots_pack_u4_cdna3,
                    with_workspace(nk_angulars_packed_u4_cdna3, nk_angulars_packed_workspace_u4_cdna3));
    run_kernel_case("nk_angulars_symmetric_u4_cdna3", test_angulars_symmetric<u4x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_angulars_symmetric_u4_cdna3, nk_angulars_symmetric_workspace_u4_cdna3));
    run_kernel_case("nk_euclideans_packed_u4_cdna3", test_euclideans_packed<u4x2_t, rocm_backend_t>, cdna3,
                    nk_dots_pack_size_u4_cdna3, nk_dots_pack_u4_cdna3,
                    with_workspace(nk_euclideans_packed_u4_cdna3, nk_euclideans_packed_workspace_u4_cdna3));
    run_kernel_case("nk_euclideans_symmetric_u4_cdna3", test_euclideans_symmetric<u4x2_t, rocm_backend_t>, cdna3,
                    with_workspace(nk_euclideans_symmetric_u4_cdna3, nk_euclideans_symmetric_workspace_u4_cdna3));
    run_kernel_case("nk_attention_packed_bf16_cdna3",
                    test_attention_packed<bf16_t, rocm_backend_t, attention_weights_t::bits_8_k>, cdna3,
                    nk_attention_pack_size_bf16_cdna3, nk_attention_pack_bf16_cdna3,
                    with_workspace(nk_attention_packed_bf16_cdna3, nk_attention_packed_workspace_bf16_cdna3));
    run_kernel_case("nk_attention_packed_i8_cdna3",
                    test_attention_packed<i8_t, rocm_backend_t, attention_weights_t::bits_8_k>, cdna3,
                    nk_attention_pack_size_i8_cdna3, nk_attention_pack_i8_cdna3,
                    with_workspace(nk_attention_packed_i8_cdna3, nk_attention_packed_workspace_i8_cdna3));
    run_kernel_case("nk_attention_packed_nvfp4_cdna3", test_attention_packed<nvfp4_t, rocm_backend_t>, cdna3,
                    nk_attention_pack_size_nvfp4_cdna3, nk_attention_pack_nvfp4_cdna3,
                    with_workspace(nk_attention_packed_nvfp4_cdna3, nk_attention_packed_workspace_nvfp4_cdna3));
    run_kernel_case("nk_attention_append_bf16_cdna3", test_attention_append<bf16_t, rocm_backend_t>, cdna3,
                    nk_attention_pack_size_bf16_cdna3, nk_attention_packed_shape_bf16_cdna3,
                    nk_attention_pack_bf16_cdna3, nk_attention_append_bf16_cdna3);
    run_kernel_case("nk_attention_append_i8_cdna3", test_attention_append<i8_t, rocm_backend_t>, cdna3,
                    nk_attention_pack_size_i8_cdna3, nk_attention_packed_shape_i8_cdna3, nk_attention_pack_i8_cdna3,
                    nk_attention_append_i8_cdna3);
    run_kernel_case("nk_attention_append_nvfp4_cdna3", test_attention_append<nvfp4_t, rocm_backend_t>, cdna3,
                    nk_attention_pack_size_nvfp4_cdna3, nk_attention_packed_shape_nvfp4_cdna3,
                    nk_attention_pack_nvfp4_cdna3, nk_attention_append_nvfp4_cdna3);
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_cdna3", test_attention_packed_gradients<bf16_t, rocm_backend_t>, cdna3,
        nk_attention_pack_size_bf16_cdna3, nk_attention_pack_bf16_cdna3,
        with_workspace(nk_attention_packed_gradients_bf16_cdna3, nk_attention_packed_gradients_workspace_bf16_cdna3));
#endif // NUMKONG_TARGET_CDNA3

#if NUMKONG_TARGET_CDNA4
    auto const cdna4 = nk_cap_cdna4_k;
    run_kernel_case("nk_dots_packed_bf16_cdna4", test_dots_packed<bf16_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_bf16_cdna4, nk_dots_packed_shape_bf16_cdna4, nk_dots_pack_bf16_cdna4,
                    with_workspace(nk_dots_packed_bf16_cdna4, nk_dots_packed_workspace_bf16_cdna4),
                    nk_dots_pack_transposed_bf16_cdna4, nk_angulars_packed_bf16_cdna4);
    run_kernel_case("test_dots_launch_contract<bf16_t, rocm_backend_t>(nk_dots_packed_bf16_cdna4)",
                    test_dots_launch_contract<bf16_t, rocm_backend_t>, cdna4, nk_dots_pack_size_bf16_cdna4,
                    nk_dots_pack_bf16_cdna4, nk_dots_packed_bf16_cdna4, nk_dots_symmetric_bf16_cdna4);
    run_kernel_case("nk_dots_symmetric_bf16_cdna4", test_dots_symmetric<bf16_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_bf16_cdna4, nk_dots_symmetric_workspace_bf16_cdna4));
    run_kernel_case("nk_dots_packed_f16_cdna4", test_dots_packed<f16_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_f16_cdna4, nk_dots_packed_shape_f16_cdna4, nk_dots_pack_f16_cdna4,
                    with_workspace(nk_dots_packed_f16_cdna4, nk_dots_packed_workspace_f16_cdna4),
                    nk_dots_pack_transposed_f16_cdna4, nk_angulars_packed_f16_cdna4);
    run_kernel_case("test_dots_launch_contract<f16_t, rocm_backend_t>(nk_dots_packed_f16_cdna4)",
                    test_dots_launch_contract<f16_t, rocm_backend_t>, cdna4, nk_dots_pack_size_f16_cdna4,
                    nk_dots_pack_f16_cdna4, nk_dots_packed_f16_cdna4, nk_dots_symmetric_f16_cdna4);
    run_kernel_case("nk_dots_symmetric_f16_cdna4", test_dots_symmetric<f16_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_f16_cdna4, nk_dots_symmetric_workspace_f16_cdna4));
    run_kernel_case("nk_dots_packed_e5m2_cdna4", test_dots_packed<e5m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e5m2_cdna4, nk_dots_packed_shape_e5m2_cdna4, nk_dots_pack_e5m2_cdna4,
                    with_workspace(nk_dots_packed_e5m2_cdna4, nk_dots_packed_workspace_e5m2_cdna4));
    run_kernel_case("test_dots_launch_contract<e5m2_t, rocm_backend_t>(nk_dots_packed_e5m2_cdna4)",
                    test_dots_launch_contract<e5m2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_e5m2_cdna4,
                    nk_dots_pack_e5m2_cdna4, nk_dots_packed_e5m2_cdna4, nk_dots_symmetric_e5m2_cdna4);
    run_kernel_case("nk_dots_symmetric_e5m2_cdna4", test_dots_symmetric<e5m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_e5m2_cdna4, nk_dots_symmetric_workspace_e5m2_cdna4));
    run_kernel_case("nk_dots_packed_e4m3_cdna4", test_dots_packed<e4m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e4m3_cdna4, nk_dots_packed_shape_e4m3_cdna4, nk_dots_pack_e4m3_cdna4,
                    with_workspace(nk_dots_packed_e4m3_cdna4, nk_dots_packed_workspace_e4m3_cdna4));
    run_kernel_case("test_dots_launch_contract<e4m3_t, rocm_backend_t>(nk_dots_packed_e4m3_cdna4)",
                    test_dots_launch_contract<e4m3_t, rocm_backend_t>, cdna4, nk_dots_pack_size_e4m3_cdna4,
                    nk_dots_pack_e4m3_cdna4, nk_dots_packed_e4m3_cdna4, nk_dots_symmetric_e4m3_cdna4);
    run_kernel_case("nk_dots_symmetric_e4m3_cdna4", test_dots_symmetric<e4m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_e4m3_cdna4, nk_dots_symmetric_workspace_e4m3_cdna4));
    run_kernel_case("nk_dots_packed_e3m2_cdna4", test_dots_packed<e3m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e3m2_cdna4, nk_dots_packed_shape_e3m2_cdna4, nk_dots_pack_e3m2_cdna4,
                    with_workspace(nk_dots_packed_e3m2_cdna4, nk_dots_packed_workspace_e3m2_cdna4));
    run_kernel_case("test_dots_launch_contract<e3m2_t, rocm_backend_t>(nk_dots_packed_e3m2_cdna4)",
                    test_dots_launch_contract<e3m2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_e3m2_cdna4,
                    nk_dots_pack_e3m2_cdna4, nk_dots_packed_e3m2_cdna4, nk_dots_symmetric_e3m2_cdna4);
    run_kernel_case("nk_dots_symmetric_e3m2_cdna4", test_dots_symmetric<e3m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_e3m2_cdna4, nk_dots_symmetric_workspace_e3m2_cdna4));
    run_kernel_case("nk_dots_packed_e2m3_cdna4", test_dots_packed<e2m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e2m3_cdna4, nk_dots_packed_shape_e2m3_cdna4, nk_dots_pack_e2m3_cdna4,
                    with_workspace(nk_dots_packed_e2m3_cdna4, nk_dots_packed_workspace_e2m3_cdna4));
    run_kernel_case("test_dots_launch_contract<e2m3_t, rocm_backend_t>(nk_dots_packed_e2m3_cdna4)",
                    test_dots_launch_contract<e2m3_t, rocm_backend_t>, cdna4, nk_dots_pack_size_e2m3_cdna4,
                    nk_dots_pack_e2m3_cdna4, nk_dots_packed_e2m3_cdna4, nk_dots_symmetric_e2m3_cdna4);
    run_kernel_case("nk_dots_symmetric_e2m3_cdna4", test_dots_symmetric<e2m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_e2m3_cdna4, nk_dots_symmetric_workspace_e2m3_cdna4));
    run_kernel_case("nk_dots_packed_e2m1_cdna4", test_dots_packed<e2m1x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e2m1_cdna4, nk_dots_packed_shape_e2m1_cdna4, nk_dots_pack_e2m1_cdna4,
                    with_workspace(nk_dots_packed_e2m1_cdna4, nk_dots_packed_workspace_e2m1_cdna4));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, rocm_backend_t>(nk_dots_packed_e2m1_cdna4)",
                    test_dots_launch_contract<e2m1x2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_e2m1_cdna4,
                    nk_dots_pack_e2m1_cdna4, nk_dots_packed_e2m1_cdna4, nk_dots_symmetric_e2m1_cdna4);
    run_kernel_case("nk_dots_symmetric_e2m1_cdna4", test_dots_symmetric<e2m1x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_e2m1_cdna4, nk_dots_symmetric_workspace_e2m1_cdna4));
    run_kernel_case("nk_dots_packed_i8_cdna4", test_dots_packed<i8_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_i8_cdna4, nk_dots_packed_shape_i8_cdna4, nk_dots_pack_i8_cdna4,
                    with_workspace(nk_dots_packed_i8_cdna4, nk_dots_packed_workspace_i8_cdna4));
    run_kernel_case("test_dots_launch_contract<i8_t, rocm_backend_t>(nk_dots_packed_i8_cdna4)",
                    test_dots_launch_contract<i8_t, rocm_backend_t>, cdna4, nk_dots_pack_size_i8_cdna4,
                    nk_dots_pack_i8_cdna4, nk_dots_packed_i8_cdna4, nk_dots_symmetric_i8_cdna4);
    run_kernel_case("nk_dots_symmetric_i8_cdna4", test_dots_symmetric<i8_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_i8_cdna4, nk_dots_symmetric_workspace_i8_cdna4));
    run_kernel_case("nk_dots_packed_u8_cdna4", test_dots_packed<u8_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_u8_cdna4, nk_dots_packed_shape_u8_cdna4, nk_dots_pack_u8_cdna4,
                    with_workspace(nk_dots_packed_u8_cdna4, nk_dots_packed_workspace_u8_cdna4));
    run_kernel_case("test_dots_launch_contract<u8_t, rocm_backend_t>(nk_dots_packed_u8_cdna4)",
                    test_dots_launch_contract<u8_t, rocm_backend_t>, cdna4, nk_dots_pack_size_u8_cdna4,
                    nk_dots_pack_u8_cdna4, nk_dots_packed_u8_cdna4, nk_dots_symmetric_u8_cdna4);
    run_kernel_case("nk_dots_symmetric_u8_cdna4", test_dots_symmetric<u8_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_u8_cdna4, nk_dots_symmetric_workspace_u8_cdna4));
    run_kernel_case("nk_dots_packed_i4_cdna4", test_dots_packed<i4x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_i4_cdna4, nk_dots_packed_shape_i4_cdna4, nk_dots_pack_i4_cdna4,
                    with_workspace(nk_dots_packed_i4_cdna4, nk_dots_packed_workspace_i4_cdna4));
    run_kernel_case("test_dots_launch_contract<i4x2_t, rocm_backend_t>(nk_dots_packed_i4_cdna4)",
                    test_dots_launch_contract<i4x2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_i4_cdna4,
                    nk_dots_pack_i4_cdna4, nk_dots_packed_i4_cdna4, nk_dots_symmetric_i4_cdna4);
    run_kernel_case("nk_dots_symmetric_i4_cdna4", test_dots_symmetric<i4x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_i4_cdna4, nk_dots_symmetric_workspace_i4_cdna4));
    run_kernel_case("nk_dots_packed_u4_cdna4", test_dots_packed<u4x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_u4_cdna4, nk_dots_packed_shape_u4_cdna4, nk_dots_pack_u4_cdna4,
                    with_workspace(nk_dots_packed_u4_cdna4, nk_dots_packed_workspace_u4_cdna4));
    run_kernel_case("test_dots_launch_contract<u4x2_t, rocm_backend_t>(nk_dots_packed_u4_cdna4)",
                    test_dots_launch_contract<u4x2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_u4_cdna4,
                    nk_dots_pack_u4_cdna4, nk_dots_packed_u4_cdna4, nk_dots_symmetric_u4_cdna4);
    run_kernel_case("nk_dots_symmetric_u4_cdna4", test_dots_symmetric<u4x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_u4_cdna4, nk_dots_symmetric_workspace_u4_cdna4));
    run_kernel_case("nk_dots_packed_nvfp4_cdna4", test_dots_packed<nvfp4_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_nvfp4_cdna4, nk_dots_packed_shape_nvfp4_cdna4, nk_dots_pack_nvfp4_cdna4,
                    with_workspace(nk_dots_packed_nvfp4_cdna4, nk_dots_packed_workspace_nvfp4_cdna4));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, rocm_backend_t>(nk_dots_packed_nvfp4_cdna4)",
                    test_dots_launch_contract<nvfp4_t, rocm_backend_t>, cdna4, nk_dots_pack_size_nvfp4_cdna4,
                    nk_dots_pack_nvfp4_cdna4, nk_dots_packed_nvfp4_cdna4, nk_dots_symmetric_nvfp4_cdna4);
    run_kernel_case("nk_dots_symmetric_nvfp4_cdna4", test_dots_symmetric<nvfp4_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_nvfp4_cdna4, nk_dots_symmetric_workspace_nvfp4_cdna4));
    run_kernel_case("nk_dots_packed_mxfp4_cdna4", test_dots_packed<mxfp4_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp4_cdna4, nk_dots_packed_shape_mxfp4_cdna4, nk_dots_pack_mxfp4_cdna4,
                    with_workspace(nk_dots_packed_mxfp4_cdna4, nk_dots_packed_workspace_mxfp4_cdna4));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, rocm_backend_t>(nk_dots_packed_mxfp4_cdna4)",
                    test_dots_launch_contract<mxfp4_t, rocm_backend_t>, cdna4, nk_dots_pack_size_mxfp4_cdna4,
                    nk_dots_pack_mxfp4_cdna4, nk_dots_packed_mxfp4_cdna4, nk_dots_symmetric_mxfp4_cdna4);
    run_kernel_case("nk_dots_symmetric_mxfp4_cdna4", test_dots_symmetric<mxfp4_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_mxfp4_cdna4, nk_dots_symmetric_workspace_mxfp4_cdna4));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_cdna4", test_dots_packed<mxfp6e2m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp6e2m3_cdna4, nk_dots_packed_shape_mxfp6e2m3_cdna4,
                    nk_dots_pack_mxfp6e2m3_cdna4,
                    with_workspace(nk_dots_packed_mxfp6e2m3_cdna4, nk_dots_packed_workspace_mxfp6e2m3_cdna4));
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, rocm_backend_t>(nk_dots_packed_mxfp6e2m3_cdna4)",
                    test_dots_launch_contract<mxfp6e2m3_t, rocm_backend_t>, cdna4, nk_dots_pack_size_mxfp6e2m3_cdna4,
                    nk_dots_pack_mxfp6e2m3_cdna4, nk_dots_packed_mxfp6e2m3_cdna4, nk_dots_symmetric_mxfp6e2m3_cdna4);
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_cdna4", test_dots_symmetric<mxfp6e2m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_cdna4, nk_dots_symmetric_workspace_mxfp6e2m3_cdna4));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_cdna4", test_dots_packed<mxfp6e3m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp6e3m2_cdna4, nk_dots_packed_shape_mxfp6e3m2_cdna4,
                    nk_dots_pack_mxfp6e3m2_cdna4,
                    with_workspace(nk_dots_packed_mxfp6e3m2_cdna4, nk_dots_packed_workspace_mxfp6e3m2_cdna4));
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, rocm_backend_t>(nk_dots_packed_mxfp6e3m2_cdna4)",
                    test_dots_launch_contract<mxfp6e3m2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_mxfp6e3m2_cdna4,
                    nk_dots_pack_mxfp6e3m2_cdna4, nk_dots_packed_mxfp6e3m2_cdna4, nk_dots_symmetric_mxfp6e3m2_cdna4);
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_cdna4", test_dots_symmetric<mxfp6e3m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_cdna4, nk_dots_symmetric_workspace_mxfp6e3m2_cdna4));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_cdna4", test_dots_packed<mxfp8e4m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp8e4m3_cdna4, nk_dots_packed_shape_mxfp8e4m3_cdna4,
                    nk_dots_pack_mxfp8e4m3_cdna4,
                    with_workspace(nk_dots_packed_mxfp8e4m3_cdna4, nk_dots_packed_workspace_mxfp8e4m3_cdna4));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, rocm_backend_t>(nk_dots_packed_mxfp8e4m3_cdna4)",
                    test_dots_launch_contract<mxfp8e4m3_t, rocm_backend_t>, cdna4, nk_dots_pack_size_mxfp8e4m3_cdna4,
                    nk_dots_pack_mxfp8e4m3_cdna4, nk_dots_packed_mxfp8e4m3_cdna4, nk_dots_symmetric_mxfp8e4m3_cdna4);
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_cdna4", test_dots_symmetric<mxfp8e4m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_cdna4, nk_dots_symmetric_workspace_mxfp8e4m3_cdna4));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_cdna4", test_dots_packed<mxfp8e5m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp8e5m2_cdna4, nk_dots_packed_shape_mxfp8e5m2_cdna4,
                    nk_dots_pack_mxfp8e5m2_cdna4,
                    with_workspace(nk_dots_packed_mxfp8e5m2_cdna4, nk_dots_packed_workspace_mxfp8e5m2_cdna4));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, rocm_backend_t>(nk_dots_packed_mxfp8e5m2_cdna4)",
                    test_dots_launch_contract<mxfp8e5m2_t, rocm_backend_t>, cdna4, nk_dots_pack_size_mxfp8e5m2_cdna4,
                    nk_dots_pack_mxfp8e5m2_cdna4, nk_dots_packed_mxfp8e5m2_cdna4, nk_dots_symmetric_mxfp8e5m2_cdna4);
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_cdna4", test_dots_symmetric<mxfp8e5m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_cdna4, nk_dots_symmetric_workspace_mxfp8e5m2_cdna4));
    run_kernel_case("nk_angulars_packed_bf16_cdna4", test_angulars_packed<bf16_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_bf16_cdna4, nk_dots_pack_bf16_cdna4,
                    with_workspace(nk_angulars_packed_bf16_cdna4, nk_angulars_packed_workspace_bf16_cdna4));
    run_kernel_case("nk_angulars_symmetric_bf16_cdna4", test_angulars_symmetric<bf16_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_bf16_cdna4, nk_angulars_symmetric_workspace_bf16_cdna4));
    run_kernel_case("nk_euclideans_packed_bf16_cdna4", test_euclideans_packed<bf16_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_bf16_cdna4, nk_dots_pack_bf16_cdna4,
                    with_workspace(nk_euclideans_packed_bf16_cdna4, nk_euclideans_packed_workspace_bf16_cdna4));
    run_kernel_case("nk_euclideans_symmetric_bf16_cdna4", test_euclideans_symmetric<bf16_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_bf16_cdna4, nk_euclideans_symmetric_workspace_bf16_cdna4));
    run_kernel_case("nk_angulars_packed_f16_cdna4", test_angulars_packed<f16_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_f16_cdna4, nk_dots_pack_f16_cdna4,
                    with_workspace(nk_angulars_packed_f16_cdna4, nk_angulars_packed_workspace_f16_cdna4));
    run_kernel_case("nk_angulars_symmetric_f16_cdna4", test_angulars_symmetric<f16_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_f16_cdna4, nk_angulars_symmetric_workspace_f16_cdna4));
    run_kernel_case("nk_euclideans_packed_f16_cdna4", test_euclideans_packed<f16_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_f16_cdna4, nk_dots_pack_f16_cdna4,
                    with_workspace(nk_euclideans_packed_f16_cdna4, nk_euclideans_packed_workspace_f16_cdna4));
    run_kernel_case("nk_euclideans_symmetric_f16_cdna4", test_euclideans_symmetric<f16_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_f16_cdna4, nk_euclideans_symmetric_workspace_f16_cdna4));
    run_kernel_case("nk_angulars_packed_e5m2_cdna4", test_angulars_packed<e5m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e5m2_cdna4, nk_dots_pack_e5m2_cdna4,
                    with_workspace(nk_angulars_packed_e5m2_cdna4, nk_angulars_packed_workspace_e5m2_cdna4));
    run_kernel_case("nk_angulars_symmetric_e5m2_cdna4", test_angulars_symmetric<e5m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_e5m2_cdna4, nk_angulars_symmetric_workspace_e5m2_cdna4));
    run_kernel_case("nk_euclideans_packed_e5m2_cdna4", test_euclideans_packed<e5m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e5m2_cdna4, nk_dots_pack_e5m2_cdna4,
                    with_workspace(nk_euclideans_packed_e5m2_cdna4, nk_euclideans_packed_workspace_e5m2_cdna4));
    run_kernel_case("nk_euclideans_symmetric_e5m2_cdna4", test_euclideans_symmetric<e5m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_e5m2_cdna4, nk_euclideans_symmetric_workspace_e5m2_cdna4));
    run_kernel_case("nk_angulars_packed_e4m3_cdna4", test_angulars_packed<e4m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e4m3_cdna4, nk_dots_pack_e4m3_cdna4,
                    with_workspace(nk_angulars_packed_e4m3_cdna4, nk_angulars_packed_workspace_e4m3_cdna4));
    run_kernel_case("nk_angulars_symmetric_e4m3_cdna4", test_angulars_symmetric<e4m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_e4m3_cdna4, nk_angulars_symmetric_workspace_e4m3_cdna4));
    run_kernel_case("nk_euclideans_packed_e4m3_cdna4", test_euclideans_packed<e4m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e4m3_cdna4, nk_dots_pack_e4m3_cdna4,
                    with_workspace(nk_euclideans_packed_e4m3_cdna4, nk_euclideans_packed_workspace_e4m3_cdna4));
    run_kernel_case("nk_euclideans_symmetric_e4m3_cdna4", test_euclideans_symmetric<e4m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_e4m3_cdna4, nk_euclideans_symmetric_workspace_e4m3_cdna4));
    run_kernel_case("nk_angulars_packed_e3m2_cdna4", test_angulars_packed<e3m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e3m2_cdna4, nk_dots_pack_e3m2_cdna4,
                    with_workspace(nk_angulars_packed_e3m2_cdna4, nk_angulars_packed_workspace_e3m2_cdna4));
    run_kernel_case("nk_angulars_symmetric_e3m2_cdna4", test_angulars_symmetric<e3m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_e3m2_cdna4, nk_angulars_symmetric_workspace_e3m2_cdna4));
    run_kernel_case("nk_euclideans_packed_e3m2_cdna4", test_euclideans_packed<e3m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e3m2_cdna4, nk_dots_pack_e3m2_cdna4,
                    with_workspace(nk_euclideans_packed_e3m2_cdna4, nk_euclideans_packed_workspace_e3m2_cdna4));
    run_kernel_case("nk_euclideans_symmetric_e3m2_cdna4", test_euclideans_symmetric<e3m2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_e3m2_cdna4, nk_euclideans_symmetric_workspace_e3m2_cdna4));
    run_kernel_case("nk_angulars_packed_e2m3_cdna4", test_angulars_packed<e2m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e2m3_cdna4, nk_dots_pack_e2m3_cdna4,
                    with_workspace(nk_angulars_packed_e2m3_cdna4, nk_angulars_packed_workspace_e2m3_cdna4));
    run_kernel_case("nk_angulars_symmetric_e2m3_cdna4", test_angulars_symmetric<e2m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_e2m3_cdna4, nk_angulars_symmetric_workspace_e2m3_cdna4));
    run_kernel_case("nk_euclideans_packed_e2m3_cdna4", test_euclideans_packed<e2m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e2m3_cdna4, nk_dots_pack_e2m3_cdna4,
                    with_workspace(nk_euclideans_packed_e2m3_cdna4, nk_euclideans_packed_workspace_e2m3_cdna4));
    run_kernel_case("nk_euclideans_symmetric_e2m3_cdna4", test_euclideans_symmetric<e2m3_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_e2m3_cdna4, nk_euclideans_symmetric_workspace_e2m3_cdna4));
    run_kernel_case("nk_angulars_packed_e2m1_cdna4", test_angulars_packed<e2m1x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e2m1_cdna4, nk_dots_pack_e2m1_cdna4,
                    with_workspace(nk_angulars_packed_e2m1_cdna4, nk_angulars_packed_workspace_e2m1_cdna4));
    run_kernel_case("nk_angulars_symmetric_e2m1_cdna4", test_angulars_symmetric<e2m1x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_e2m1_cdna4, nk_angulars_symmetric_workspace_e2m1_cdna4));
    run_kernel_case("nk_euclideans_packed_e2m1_cdna4", test_euclideans_packed<e2m1x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_e2m1_cdna4, nk_dots_pack_e2m1_cdna4,
                    with_workspace(nk_euclideans_packed_e2m1_cdna4, nk_euclideans_packed_workspace_e2m1_cdna4));
    run_kernel_case("nk_euclideans_symmetric_e2m1_cdna4", test_euclideans_symmetric<e2m1x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_e2m1_cdna4, nk_euclideans_symmetric_workspace_e2m1_cdna4));
    run_kernel_case("nk_angulars_packed_nvfp4_cdna4", test_angulars_packed<nvfp4_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_nvfp4_cdna4, nk_dots_pack_nvfp4_cdna4,
                    with_workspace(nk_angulars_packed_nvfp4_cdna4, nk_angulars_packed_workspace_nvfp4_cdna4));
    run_kernel_case("nk_angulars_symmetric_nvfp4_cdna4", test_angulars_symmetric<nvfp4_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_nvfp4_cdna4, nk_angulars_symmetric_workspace_nvfp4_cdna4));
    run_kernel_case("nk_euclideans_packed_nvfp4_cdna4", test_euclideans_packed<nvfp4_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_nvfp4_cdna4, nk_dots_pack_nvfp4_cdna4,
                    with_workspace(nk_euclideans_packed_nvfp4_cdna4, nk_euclideans_packed_workspace_nvfp4_cdna4));
    run_kernel_case("nk_euclideans_symmetric_nvfp4_cdna4", test_euclideans_symmetric<nvfp4_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_nvfp4_cdna4, nk_euclideans_symmetric_workspace_nvfp4_cdna4));
    run_kernel_case("nk_angulars_packed_mxfp4_cdna4", test_angulars_packed<mxfp4_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp4_cdna4, nk_dots_pack_mxfp4_cdna4,
                    with_workspace(nk_angulars_packed_mxfp4_cdna4, nk_angulars_packed_workspace_mxfp4_cdna4));
    run_kernel_case("nk_angulars_symmetric_mxfp4_cdna4", test_angulars_symmetric<mxfp4_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_mxfp4_cdna4, nk_angulars_symmetric_workspace_mxfp4_cdna4));
    run_kernel_case("nk_euclideans_packed_mxfp4_cdna4", test_euclideans_packed<mxfp4_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp4_cdna4, nk_dots_pack_mxfp4_cdna4,
                    with_workspace(nk_euclideans_packed_mxfp4_cdna4, nk_euclideans_packed_workspace_mxfp4_cdna4));
    run_kernel_case("nk_euclideans_symmetric_mxfp4_cdna4", test_euclideans_symmetric<mxfp4_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_mxfp4_cdna4, nk_euclideans_symmetric_workspace_mxfp4_cdna4));
    run_kernel_case("nk_angulars_packed_mxfp6e2m3_cdna4", test_angulars_packed<mxfp6e2m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp6e2m3_cdna4, nk_dots_pack_mxfp6e2m3_cdna4,
                    with_workspace(nk_angulars_packed_mxfp6e2m3_cdna4, nk_angulars_packed_workspace_mxfp6e2m3_cdna4));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e2m3_cdna4", test_angulars_symmetric<mxfp6e2m3_t, rocm_backend_t>, cdna4,
        with_workspace(nk_angulars_symmetric_mxfp6e2m3_cdna4, nk_angulars_symmetric_workspace_mxfp6e2m3_cdna4));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e2m3_cdna4", test_euclideans_packed<mxfp6e2m3_t, rocm_backend_t>, cdna4,
        nk_dots_pack_size_mxfp6e2m3_cdna4, nk_dots_pack_mxfp6e2m3_cdna4,
        with_workspace(nk_euclideans_packed_mxfp6e2m3_cdna4, nk_euclideans_packed_workspace_mxfp6e2m3_cdna4));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e2m3_cdna4", test_euclideans_symmetric<mxfp6e2m3_t, rocm_backend_t>, cdna4,
        with_workspace(nk_euclideans_symmetric_mxfp6e2m3_cdna4, nk_euclideans_symmetric_workspace_mxfp6e2m3_cdna4));
    run_kernel_case("nk_angulars_packed_mxfp6e3m2_cdna4", test_angulars_packed<mxfp6e3m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp6e3m2_cdna4, nk_dots_pack_mxfp6e3m2_cdna4,
                    with_workspace(nk_angulars_packed_mxfp6e3m2_cdna4, nk_angulars_packed_workspace_mxfp6e3m2_cdna4));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e3m2_cdna4", test_angulars_symmetric<mxfp6e3m2_t, rocm_backend_t>, cdna4,
        with_workspace(nk_angulars_symmetric_mxfp6e3m2_cdna4, nk_angulars_symmetric_workspace_mxfp6e3m2_cdna4));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e3m2_cdna4", test_euclideans_packed<mxfp6e3m2_t, rocm_backend_t>, cdna4,
        nk_dots_pack_size_mxfp6e3m2_cdna4, nk_dots_pack_mxfp6e3m2_cdna4,
        with_workspace(nk_euclideans_packed_mxfp6e3m2_cdna4, nk_euclideans_packed_workspace_mxfp6e3m2_cdna4));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e3m2_cdna4", test_euclideans_symmetric<mxfp6e3m2_t, rocm_backend_t>, cdna4,
        with_workspace(nk_euclideans_symmetric_mxfp6e3m2_cdna4, nk_euclideans_symmetric_workspace_mxfp6e3m2_cdna4));
    run_kernel_case("nk_angulars_packed_mxfp8e4m3_cdna4", test_angulars_packed<mxfp8e4m3_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp8e4m3_cdna4, nk_dots_pack_mxfp8e4m3_cdna4,
                    with_workspace(nk_angulars_packed_mxfp8e4m3_cdna4, nk_angulars_packed_workspace_mxfp8e4m3_cdna4));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e4m3_cdna4", test_angulars_symmetric<mxfp8e4m3_t, rocm_backend_t>, cdna4,
        with_workspace(nk_angulars_symmetric_mxfp8e4m3_cdna4, nk_angulars_symmetric_workspace_mxfp8e4m3_cdna4));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e4m3_cdna4", test_euclideans_packed<mxfp8e4m3_t, rocm_backend_t>, cdna4,
        nk_dots_pack_size_mxfp8e4m3_cdna4, nk_dots_pack_mxfp8e4m3_cdna4,
        with_workspace(nk_euclideans_packed_mxfp8e4m3_cdna4, nk_euclideans_packed_workspace_mxfp8e4m3_cdna4));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e4m3_cdna4", test_euclideans_symmetric<mxfp8e4m3_t, rocm_backend_t>, cdna4,
        with_workspace(nk_euclideans_symmetric_mxfp8e4m3_cdna4, nk_euclideans_symmetric_workspace_mxfp8e4m3_cdna4));
    run_kernel_case("nk_angulars_packed_mxfp8e5m2_cdna4", test_angulars_packed<mxfp8e5m2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_mxfp8e5m2_cdna4, nk_dots_pack_mxfp8e5m2_cdna4,
                    with_workspace(nk_angulars_packed_mxfp8e5m2_cdna4, nk_angulars_packed_workspace_mxfp8e5m2_cdna4));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e5m2_cdna4", test_angulars_symmetric<mxfp8e5m2_t, rocm_backend_t>, cdna4,
        with_workspace(nk_angulars_symmetric_mxfp8e5m2_cdna4, nk_angulars_symmetric_workspace_mxfp8e5m2_cdna4));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e5m2_cdna4", test_euclideans_packed<mxfp8e5m2_t, rocm_backend_t>, cdna4,
        nk_dots_pack_size_mxfp8e5m2_cdna4, nk_dots_pack_mxfp8e5m2_cdna4,
        with_workspace(nk_euclideans_packed_mxfp8e5m2_cdna4, nk_euclideans_packed_workspace_mxfp8e5m2_cdna4));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e5m2_cdna4", test_euclideans_symmetric<mxfp8e5m2_t, rocm_backend_t>, cdna4,
        with_workspace(nk_euclideans_symmetric_mxfp8e5m2_cdna4, nk_euclideans_symmetric_workspace_mxfp8e5m2_cdna4));
    run_kernel_case("nk_angulars_packed_i8_cdna4", test_angulars_packed<i8_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_i8_cdna4, nk_dots_pack_i8_cdna4,
                    with_workspace(nk_angulars_packed_i8_cdna4, nk_angulars_packed_workspace_i8_cdna4));
    run_kernel_case("nk_angulars_symmetric_i8_cdna4", test_angulars_symmetric<i8_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_i8_cdna4, nk_angulars_symmetric_workspace_i8_cdna4));
    run_kernel_case("nk_euclideans_packed_i8_cdna4", test_euclideans_packed<i8_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_i8_cdna4, nk_dots_pack_i8_cdna4,
                    with_workspace(nk_euclideans_packed_i8_cdna4, nk_euclideans_packed_workspace_i8_cdna4));
    run_kernel_case("nk_euclideans_symmetric_i8_cdna4", test_euclideans_symmetric<i8_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_i8_cdna4, nk_euclideans_symmetric_workspace_i8_cdna4));
    run_kernel_case("nk_angulars_packed_u8_cdna4", test_angulars_packed<u8_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_u8_cdna4, nk_dots_pack_u8_cdna4,
                    with_workspace(nk_angulars_packed_u8_cdna4, nk_angulars_packed_workspace_u8_cdna4));
    run_kernel_case("nk_angulars_symmetric_u8_cdna4", test_angulars_symmetric<u8_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_u8_cdna4, nk_angulars_symmetric_workspace_u8_cdna4));
    run_kernel_case("nk_euclideans_packed_u8_cdna4", test_euclideans_packed<u8_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_u8_cdna4, nk_dots_pack_u8_cdna4,
                    with_workspace(nk_euclideans_packed_u8_cdna4, nk_euclideans_packed_workspace_u8_cdna4));
    run_kernel_case("nk_euclideans_symmetric_u8_cdna4", test_euclideans_symmetric<u8_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_u8_cdna4, nk_euclideans_symmetric_workspace_u8_cdna4));
    run_kernel_case("nk_angulars_packed_i4_cdna4", test_angulars_packed<i4x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_i4_cdna4, nk_dots_pack_i4_cdna4,
                    with_workspace(nk_angulars_packed_i4_cdna4, nk_angulars_packed_workspace_i4_cdna4));
    run_kernel_case("nk_angulars_symmetric_i4_cdna4", test_angulars_symmetric<i4x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_i4_cdna4, nk_angulars_symmetric_workspace_i4_cdna4));
    run_kernel_case("nk_euclideans_packed_i4_cdna4", test_euclideans_packed<i4x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_i4_cdna4, nk_dots_pack_i4_cdna4,
                    with_workspace(nk_euclideans_packed_i4_cdna4, nk_euclideans_packed_workspace_i4_cdna4));
    run_kernel_case("nk_euclideans_symmetric_i4_cdna4", test_euclideans_symmetric<i4x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_i4_cdna4, nk_euclideans_symmetric_workspace_i4_cdna4));
    run_kernel_case("nk_angulars_packed_u4_cdna4", test_angulars_packed<u4x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_u4_cdna4, nk_dots_pack_u4_cdna4,
                    with_workspace(nk_angulars_packed_u4_cdna4, nk_angulars_packed_workspace_u4_cdna4));
    run_kernel_case("nk_angulars_symmetric_u4_cdna4", test_angulars_symmetric<u4x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_angulars_symmetric_u4_cdna4, nk_angulars_symmetric_workspace_u4_cdna4));
    run_kernel_case("nk_euclideans_packed_u4_cdna4", test_euclideans_packed<u4x2_t, rocm_backend_t>, cdna4,
                    nk_dots_pack_size_u4_cdna4, nk_dots_pack_u4_cdna4,
                    with_workspace(nk_euclideans_packed_u4_cdna4, nk_euclideans_packed_workspace_u4_cdna4));
    run_kernel_case("nk_euclideans_symmetric_u4_cdna4", test_euclideans_symmetric<u4x2_t, rocm_backend_t>, cdna4,
                    with_workspace(nk_euclideans_symmetric_u4_cdna4, nk_euclideans_symmetric_workspace_u4_cdna4));
    run_kernel_case("nk_attention_packed_bf16_cdna4",
                    test_attention_packed<bf16_t, rocm_backend_t, attention_weights_t::bits_8_k>, cdna4,
                    nk_attention_pack_size_bf16_cdna4, nk_attention_pack_bf16_cdna4,
                    with_workspace(nk_attention_packed_bf16_cdna4, nk_attention_packed_workspace_bf16_cdna4));
    run_kernel_case("nk_attention_packed_e4m3_cdna4",
                    test_attention_packed<e4m3_t, rocm_backend_t, attention_weights_t::bits_11_k>, cdna4,
                    nk_attention_pack_size_e4m3_cdna4, nk_attention_pack_e4m3_cdna4,
                    with_workspace(nk_attention_packed_e4m3_cdna4, nk_attention_packed_workspace_e4m3_cdna4));
    run_kernel_case("nk_attention_packed_nvfp4_cdna4", test_attention_packed<nvfp4_t, rocm_backend_t>, cdna4,
                    nk_attention_pack_size_nvfp4_cdna4, nk_attention_pack_nvfp4_cdna4,
                    with_workspace(nk_attention_packed_nvfp4_cdna4, nk_attention_packed_workspace_nvfp4_cdna4));
    run_kernel_case("nk_attention_append_bf16_cdna4", test_attention_append<bf16_t, rocm_backend_t>, cdna4,
                    nk_attention_pack_size_bf16_cdna4, nk_attention_packed_shape_bf16_cdna4,
                    nk_attention_pack_bf16_cdna4, nk_attention_append_bf16_cdna4);
    run_kernel_case("nk_attention_append_e4m3_cdna4", test_attention_append<e4m3_t, rocm_backend_t>, cdna4,
                    nk_attention_pack_size_e4m3_cdna4, nk_attention_packed_shape_e4m3_cdna4,
                    nk_attention_pack_e4m3_cdna4, nk_attention_append_e4m3_cdna4);
    run_kernel_case("nk_attention_append_i8_cdna4", test_attention_append<i8_t, rocm_backend_t>, cdna4,
                    nk_attention_pack_size_i8_cdna4, nk_attention_packed_shape_i8_cdna4, nk_attention_pack_i8_cdna4,
                    nk_attention_append_i8_cdna4);
    run_kernel_case("nk_attention_append_nvfp4_cdna4", test_attention_append<nvfp4_t, rocm_backend_t>, cdna4,
                    nk_attention_pack_size_nvfp4_cdna4, nk_attention_packed_shape_nvfp4_cdna4,
                    nk_attention_pack_nvfp4_cdna4, nk_attention_append_nvfp4_cdna4);
    run_kernel_case("nk_attention_packed_i8_cdna4",
                    test_attention_packed<i8_t, rocm_backend_t, attention_weights_t::bits_8_k>, cdna4,
                    nk_attention_pack_size_i8_cdna4, nk_attention_pack_i8_cdna4,
                    with_workspace(nk_attention_packed_i8_cdna4, nk_attention_packed_workspace_i8_cdna4));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_cdna4", test_attention_packed_gradients<bf16_t, rocm_backend_t>, cdna4,
        nk_attention_pack_size_bf16_cdna4, nk_attention_pack_bf16_cdna4,
        with_workspace(nk_attention_packed_gradients_bf16_cdna4, nk_attention_packed_gradients_workspace_bf16_cdna4));
#endif // NUMKONG_TARGET_CDNA4

#if NUMKONG_TARGET_CDNA5
    auto const cdna5 = nk_cap_cdna5_k;
    run_kernel_case("nk_dots_packed_bf16_cdna5", test_dots_packed<bf16_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_bf16_cdna5, nk_dots_packed_shape_bf16_cdna5, nk_dots_pack_bf16_cdna5,
                    with_workspace(nk_dots_packed_bf16_cdna5, nk_dots_packed_workspace_bf16_cdna5),
                    nk_dots_pack_transposed_bf16_cdna5, nk_angulars_packed_bf16_cdna5);
    run_kernel_case("test_dots_launch_contract<bf16_t, rocm_backend_t>(nk_dots_packed_bf16_cdna5)",
                    test_dots_launch_contract<bf16_t, rocm_backend_t>, cdna5, nk_dots_pack_size_bf16_cdna5,
                    nk_dots_pack_bf16_cdna5, nk_dots_packed_bf16_cdna5, nk_dots_symmetric_bf16_cdna5);
    run_kernel_case("nk_dots_symmetric_bf16_cdna5", test_dots_symmetric<bf16_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_bf16_cdna5, nk_dots_symmetric_workspace_bf16_cdna5));
    run_kernel_case("nk_dots_packed_f16_cdna5", test_dots_packed<f16_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_f16_cdna5, nk_dots_packed_shape_f16_cdna5, nk_dots_pack_f16_cdna5,
                    with_workspace(nk_dots_packed_f16_cdna5, nk_dots_packed_workspace_f16_cdna5),
                    nk_dots_pack_transposed_f16_cdna5, nk_angulars_packed_f16_cdna5);
    run_kernel_case("test_dots_launch_contract<f16_t, rocm_backend_t>(nk_dots_packed_f16_cdna5)",
                    test_dots_launch_contract<f16_t, rocm_backend_t>, cdna5, nk_dots_pack_size_f16_cdna5,
                    nk_dots_pack_f16_cdna5, nk_dots_packed_f16_cdna5, nk_dots_symmetric_f16_cdna5);
    run_kernel_case("nk_dots_symmetric_f16_cdna5", test_dots_symmetric<f16_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_f16_cdna5, nk_dots_symmetric_workspace_f16_cdna5));
    run_kernel_case("nk_dots_packed_e5m2_cdna5", test_dots_packed<e5m2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e5m2_cdna5, nk_dots_packed_shape_e5m2_cdna5, nk_dots_pack_e5m2_cdna5,
                    with_workspace(nk_dots_packed_e5m2_cdna5, nk_dots_packed_workspace_e5m2_cdna5));
    run_kernel_case("test_dots_launch_contract<e5m2_t, rocm_backend_t>(nk_dots_packed_e5m2_cdna5)",
                    test_dots_launch_contract<e5m2_t, rocm_backend_t>, cdna5, nk_dots_pack_size_e5m2_cdna5,
                    nk_dots_pack_e5m2_cdna5, nk_dots_packed_e5m2_cdna5, nk_dots_symmetric_e5m2_cdna5);
    run_kernel_case("nk_dots_symmetric_e5m2_cdna5", test_dots_symmetric<e5m2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_e5m2_cdna5, nk_dots_symmetric_workspace_e5m2_cdna5));
    run_kernel_case("nk_dots_packed_e4m3_cdna5", test_dots_packed<e4m3_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e4m3_cdna5, nk_dots_packed_shape_e4m3_cdna5, nk_dots_pack_e4m3_cdna5,
                    with_workspace(nk_dots_packed_e4m3_cdna5, nk_dots_packed_workspace_e4m3_cdna5));
    run_kernel_case("test_dots_launch_contract<e4m3_t, rocm_backend_t>(nk_dots_packed_e4m3_cdna5)",
                    test_dots_launch_contract<e4m3_t, rocm_backend_t>, cdna5, nk_dots_pack_size_e4m3_cdna5,
                    nk_dots_pack_e4m3_cdna5, nk_dots_packed_e4m3_cdna5, nk_dots_symmetric_e4m3_cdna5);
    run_kernel_case("nk_dots_symmetric_e4m3_cdna5", test_dots_symmetric<e4m3_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_e4m3_cdna5, nk_dots_symmetric_workspace_e4m3_cdna5));
    run_kernel_case("nk_dots_packed_e3m2_cdna5", test_dots_packed<e3m2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e3m2_cdna5, nk_dots_packed_shape_e3m2_cdna5, nk_dots_pack_e3m2_cdna5,
                    with_workspace(nk_dots_packed_e3m2_cdna5, nk_dots_packed_workspace_e3m2_cdna5));
    run_kernel_case("test_dots_launch_contract<e3m2_t, rocm_backend_t>(nk_dots_packed_e3m2_cdna5)",
                    test_dots_launch_contract<e3m2_t, rocm_backend_t>, cdna5, nk_dots_pack_size_e3m2_cdna5,
                    nk_dots_pack_e3m2_cdna5, nk_dots_packed_e3m2_cdna5, nk_dots_symmetric_e3m2_cdna5);
    run_kernel_case("nk_dots_symmetric_e3m2_cdna5", test_dots_symmetric<e3m2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_e3m2_cdna5, nk_dots_symmetric_workspace_e3m2_cdna5));
    run_kernel_case("nk_dots_packed_e2m3_cdna5", test_dots_packed<e2m3_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e2m3_cdna5, nk_dots_packed_shape_e2m3_cdna5, nk_dots_pack_e2m3_cdna5,
                    with_workspace(nk_dots_packed_e2m3_cdna5, nk_dots_packed_workspace_e2m3_cdna5));
    run_kernel_case("test_dots_launch_contract<e2m3_t, rocm_backend_t>(nk_dots_packed_e2m3_cdna5)",
                    test_dots_launch_contract<e2m3_t, rocm_backend_t>, cdna5, nk_dots_pack_size_e2m3_cdna5,
                    nk_dots_pack_e2m3_cdna5, nk_dots_packed_e2m3_cdna5, nk_dots_symmetric_e2m3_cdna5);
    run_kernel_case("nk_dots_symmetric_e2m3_cdna5", test_dots_symmetric<e2m3_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_e2m3_cdna5, nk_dots_symmetric_workspace_e2m3_cdna5));
    run_kernel_case("nk_dots_packed_e2m1_cdna5", test_dots_packed<e2m1x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e2m1_cdna5, nk_dots_packed_shape_e2m1_cdna5, nk_dots_pack_e2m1_cdna5,
                    with_workspace(nk_dots_packed_e2m1_cdna5, nk_dots_packed_workspace_e2m1_cdna5));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, rocm_backend_t>(nk_dots_packed_e2m1_cdna5)",
                    test_dots_launch_contract<e2m1x2_t, rocm_backend_t>, cdna5, nk_dots_pack_size_e2m1_cdna5,
                    nk_dots_pack_e2m1_cdna5, nk_dots_packed_e2m1_cdna5, nk_dots_symmetric_e2m1_cdna5);
    run_kernel_case("nk_dots_symmetric_e2m1_cdna5", test_dots_symmetric<e2m1x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_e2m1_cdna5, nk_dots_symmetric_workspace_e2m1_cdna5));
    run_kernel_case("nk_dots_packed_i8_cdna5", test_dots_packed<i8_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_i8_cdna5, nk_dots_packed_shape_i8_cdna5, nk_dots_pack_i8_cdna5,
                    with_workspace(nk_dots_packed_i8_cdna5, nk_dots_packed_workspace_i8_cdna5));
    run_kernel_case("test_dots_launch_contract<i8_t, rocm_backend_t>(nk_dots_packed_i8_cdna5)",
                    test_dots_launch_contract<i8_t, rocm_backend_t>, cdna5, nk_dots_pack_size_i8_cdna5,
                    nk_dots_pack_i8_cdna5, nk_dots_packed_i8_cdna5, nk_dots_symmetric_i8_cdna5);
    run_kernel_case("nk_dots_symmetric_i8_cdna5", test_dots_symmetric<i8_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_i8_cdna5, nk_dots_symmetric_workspace_i8_cdna5));
    run_kernel_case("nk_dots_packed_u8_cdna5", test_dots_packed<u8_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_u8_cdna5, nk_dots_packed_shape_u8_cdna5, nk_dots_pack_u8_cdna5,
                    with_workspace(nk_dots_packed_u8_cdna5, nk_dots_packed_workspace_u8_cdna5));
    run_kernel_case("test_dots_launch_contract<u8_t, rocm_backend_t>(nk_dots_packed_u8_cdna5)",
                    test_dots_launch_contract<u8_t, rocm_backend_t>, cdna5, nk_dots_pack_size_u8_cdna5,
                    nk_dots_pack_u8_cdna5, nk_dots_packed_u8_cdna5, nk_dots_symmetric_u8_cdna5);
    run_kernel_case("nk_dots_symmetric_u8_cdna5", test_dots_symmetric<u8_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_u8_cdna5, nk_dots_symmetric_workspace_u8_cdna5));
    run_kernel_case("nk_dots_packed_i4_cdna5", test_dots_packed<i4x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_i4_cdna5, nk_dots_packed_shape_i4_cdna5, nk_dots_pack_i4_cdna5,
                    with_workspace(nk_dots_packed_i4_cdna5, nk_dots_packed_workspace_i4_cdna5));
    run_kernel_case("test_dots_launch_contract<i4x2_t, rocm_backend_t>(nk_dots_packed_i4_cdna5)",
                    test_dots_launch_contract<i4x2_t, rocm_backend_t>, cdna5, nk_dots_pack_size_i4_cdna5,
                    nk_dots_pack_i4_cdna5, nk_dots_packed_i4_cdna5, nk_dots_symmetric_i4_cdna5);
    run_kernel_case("nk_dots_symmetric_i4_cdna5", test_dots_symmetric<i4x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_i4_cdna5, nk_dots_symmetric_workspace_i4_cdna5));
    run_kernel_case("nk_dots_packed_u4_cdna5", test_dots_packed<u4x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_u4_cdna5, nk_dots_packed_shape_u4_cdna5, nk_dots_pack_u4_cdna5,
                    with_workspace(nk_dots_packed_u4_cdna5, nk_dots_packed_workspace_u4_cdna5));
    run_kernel_case("test_dots_launch_contract<u4x2_t, rocm_backend_t>(nk_dots_packed_u4_cdna5)",
                    test_dots_launch_contract<u4x2_t, rocm_backend_t>, cdna5, nk_dots_pack_size_u4_cdna5,
                    nk_dots_pack_u4_cdna5, nk_dots_packed_u4_cdna5, nk_dots_symmetric_u4_cdna5);
    run_kernel_case("nk_dots_symmetric_u4_cdna5", test_dots_symmetric<u4x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_dots_symmetric_u4_cdna5, nk_dots_symmetric_workspace_u4_cdna5));
    run_kernel_case("nk_angulars_packed_bf16_cdna5", test_angulars_packed<bf16_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_bf16_cdna5, nk_dots_pack_bf16_cdna5,
                    with_workspace(nk_angulars_packed_bf16_cdna5, nk_angulars_packed_workspace_bf16_cdna5));
    run_kernel_case("nk_angulars_symmetric_bf16_cdna5", test_angulars_symmetric<bf16_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_bf16_cdna5, nk_angulars_symmetric_workspace_bf16_cdna5));
    run_kernel_case("nk_euclideans_packed_bf16_cdna5", test_euclideans_packed<bf16_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_bf16_cdna5, nk_dots_pack_bf16_cdna5,
                    with_workspace(nk_euclideans_packed_bf16_cdna5, nk_euclideans_packed_workspace_bf16_cdna5));
    run_kernel_case("nk_euclideans_symmetric_bf16_cdna5", test_euclideans_symmetric<bf16_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_bf16_cdna5, nk_euclideans_symmetric_workspace_bf16_cdna5));
    run_kernel_case("nk_angulars_packed_f16_cdna5", test_angulars_packed<f16_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_f16_cdna5, nk_dots_pack_f16_cdna5,
                    with_workspace(nk_angulars_packed_f16_cdna5, nk_angulars_packed_workspace_f16_cdna5));
    run_kernel_case("nk_angulars_symmetric_f16_cdna5", test_angulars_symmetric<f16_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_f16_cdna5, nk_angulars_symmetric_workspace_f16_cdna5));
    run_kernel_case("nk_euclideans_packed_f16_cdna5", test_euclideans_packed<f16_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_f16_cdna5, nk_dots_pack_f16_cdna5,
                    with_workspace(nk_euclideans_packed_f16_cdna5, nk_euclideans_packed_workspace_f16_cdna5));
    run_kernel_case("nk_euclideans_symmetric_f16_cdna5", test_euclideans_symmetric<f16_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_f16_cdna5, nk_euclideans_symmetric_workspace_f16_cdna5));
    run_kernel_case("nk_angulars_packed_e5m2_cdna5", test_angulars_packed<e5m2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e5m2_cdna5, nk_dots_pack_e5m2_cdna5,
                    with_workspace(nk_angulars_packed_e5m2_cdna5, nk_angulars_packed_workspace_e5m2_cdna5));
    run_kernel_case("nk_angulars_symmetric_e5m2_cdna5", test_angulars_symmetric<e5m2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_e5m2_cdna5, nk_angulars_symmetric_workspace_e5m2_cdna5));
    run_kernel_case("nk_euclideans_packed_e5m2_cdna5", test_euclideans_packed<e5m2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e5m2_cdna5, nk_dots_pack_e5m2_cdna5,
                    with_workspace(nk_euclideans_packed_e5m2_cdna5, nk_euclideans_packed_workspace_e5m2_cdna5));
    run_kernel_case("nk_euclideans_symmetric_e5m2_cdna5", test_euclideans_symmetric<e5m2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_e5m2_cdna5, nk_euclideans_symmetric_workspace_e5m2_cdna5));
    run_kernel_case("nk_angulars_packed_e4m3_cdna5", test_angulars_packed<e4m3_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e4m3_cdna5, nk_dots_pack_e4m3_cdna5,
                    with_workspace(nk_angulars_packed_e4m3_cdna5, nk_angulars_packed_workspace_e4m3_cdna5));
    run_kernel_case("nk_angulars_symmetric_e4m3_cdna5", test_angulars_symmetric<e4m3_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_e4m3_cdna5, nk_angulars_symmetric_workspace_e4m3_cdna5));
    run_kernel_case("nk_euclideans_packed_e4m3_cdna5", test_euclideans_packed<e4m3_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e4m3_cdna5, nk_dots_pack_e4m3_cdna5,
                    with_workspace(nk_euclideans_packed_e4m3_cdna5, nk_euclideans_packed_workspace_e4m3_cdna5));
    run_kernel_case("nk_euclideans_symmetric_e4m3_cdna5", test_euclideans_symmetric<e4m3_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_e4m3_cdna5, nk_euclideans_symmetric_workspace_e4m3_cdna5));
    run_kernel_case("nk_angulars_packed_e3m2_cdna5", test_angulars_packed<e3m2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e3m2_cdna5, nk_dots_pack_e3m2_cdna5,
                    with_workspace(nk_angulars_packed_e3m2_cdna5, nk_angulars_packed_workspace_e3m2_cdna5));
    run_kernel_case("nk_angulars_symmetric_e3m2_cdna5", test_angulars_symmetric<e3m2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_e3m2_cdna5, nk_angulars_symmetric_workspace_e3m2_cdna5));
    run_kernel_case("nk_euclideans_packed_e3m2_cdna5", test_euclideans_packed<e3m2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e3m2_cdna5, nk_dots_pack_e3m2_cdna5,
                    with_workspace(nk_euclideans_packed_e3m2_cdna5, nk_euclideans_packed_workspace_e3m2_cdna5));
    run_kernel_case("nk_euclideans_symmetric_e3m2_cdna5", test_euclideans_symmetric<e3m2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_e3m2_cdna5, nk_euclideans_symmetric_workspace_e3m2_cdna5));
    run_kernel_case("nk_angulars_packed_e2m3_cdna5", test_angulars_packed<e2m3_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e2m3_cdna5, nk_dots_pack_e2m3_cdna5,
                    with_workspace(nk_angulars_packed_e2m3_cdna5, nk_angulars_packed_workspace_e2m3_cdna5));
    run_kernel_case("nk_angulars_symmetric_e2m3_cdna5", test_angulars_symmetric<e2m3_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_e2m3_cdna5, nk_angulars_symmetric_workspace_e2m3_cdna5));
    run_kernel_case("nk_euclideans_packed_e2m3_cdna5", test_euclideans_packed<e2m3_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e2m3_cdna5, nk_dots_pack_e2m3_cdna5,
                    with_workspace(nk_euclideans_packed_e2m3_cdna5, nk_euclideans_packed_workspace_e2m3_cdna5));
    run_kernel_case("nk_euclideans_symmetric_e2m3_cdna5", test_euclideans_symmetric<e2m3_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_e2m3_cdna5, nk_euclideans_symmetric_workspace_e2m3_cdna5));
    run_kernel_case("nk_angulars_packed_e2m1_cdna5", test_angulars_packed<e2m1x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e2m1_cdna5, nk_dots_pack_e2m1_cdna5,
                    with_workspace(nk_angulars_packed_e2m1_cdna5, nk_angulars_packed_workspace_e2m1_cdna5));
    run_kernel_case("nk_angulars_symmetric_e2m1_cdna5", test_angulars_symmetric<e2m1x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_e2m1_cdna5, nk_angulars_symmetric_workspace_e2m1_cdna5));
    run_kernel_case("nk_euclideans_packed_e2m1_cdna5", test_euclideans_packed<e2m1x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_e2m1_cdna5, nk_dots_pack_e2m1_cdna5,
                    with_workspace(nk_euclideans_packed_e2m1_cdna5, nk_euclideans_packed_workspace_e2m1_cdna5));
    run_kernel_case("nk_euclideans_symmetric_e2m1_cdna5", test_euclideans_symmetric<e2m1x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_e2m1_cdna5, nk_euclideans_symmetric_workspace_e2m1_cdna5));
    run_kernel_case("nk_angulars_packed_i8_cdna5", test_angulars_packed<i8_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_i8_cdna5, nk_dots_pack_i8_cdna5,
                    with_workspace(nk_angulars_packed_i8_cdna5, nk_angulars_packed_workspace_i8_cdna5));
    run_kernel_case("nk_angulars_symmetric_i8_cdna5", test_angulars_symmetric<i8_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_i8_cdna5, nk_angulars_symmetric_workspace_i8_cdna5));
    run_kernel_case("nk_euclideans_packed_i8_cdna5", test_euclideans_packed<i8_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_i8_cdna5, nk_dots_pack_i8_cdna5,
                    with_workspace(nk_euclideans_packed_i8_cdna5, nk_euclideans_packed_workspace_i8_cdna5));
    run_kernel_case("nk_euclideans_symmetric_i8_cdna5", test_euclideans_symmetric<i8_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_i8_cdna5, nk_euclideans_symmetric_workspace_i8_cdna5));
    run_kernel_case("nk_angulars_packed_u8_cdna5", test_angulars_packed<u8_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_u8_cdna5, nk_dots_pack_u8_cdna5,
                    with_workspace(nk_angulars_packed_u8_cdna5, nk_angulars_packed_workspace_u8_cdna5));
    run_kernel_case("nk_angulars_symmetric_u8_cdna5", test_angulars_symmetric<u8_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_u8_cdna5, nk_angulars_symmetric_workspace_u8_cdna5));
    run_kernel_case("nk_euclideans_packed_u8_cdna5", test_euclideans_packed<u8_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_u8_cdna5, nk_dots_pack_u8_cdna5,
                    with_workspace(nk_euclideans_packed_u8_cdna5, nk_euclideans_packed_workspace_u8_cdna5));
    run_kernel_case("nk_euclideans_symmetric_u8_cdna5", test_euclideans_symmetric<u8_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_u8_cdna5, nk_euclideans_symmetric_workspace_u8_cdna5));
    run_kernel_case("nk_angulars_packed_i4_cdna5", test_angulars_packed<i4x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_i4_cdna5, nk_dots_pack_i4_cdna5,
                    with_workspace(nk_angulars_packed_i4_cdna5, nk_angulars_packed_workspace_i4_cdna5));
    run_kernel_case("nk_angulars_symmetric_i4_cdna5", test_angulars_symmetric<i4x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_i4_cdna5, nk_angulars_symmetric_workspace_i4_cdna5));
    run_kernel_case("nk_euclideans_packed_i4_cdna5", test_euclideans_packed<i4x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_i4_cdna5, nk_dots_pack_i4_cdna5,
                    with_workspace(nk_euclideans_packed_i4_cdna5, nk_euclideans_packed_workspace_i4_cdna5));
    run_kernel_case("nk_euclideans_symmetric_i4_cdna5", test_euclideans_symmetric<i4x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_i4_cdna5, nk_euclideans_symmetric_workspace_i4_cdna5));
    run_kernel_case("nk_angulars_packed_u4_cdna5", test_angulars_packed<u4x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_u4_cdna5, nk_dots_pack_u4_cdna5,
                    with_workspace(nk_angulars_packed_u4_cdna5, nk_angulars_packed_workspace_u4_cdna5));
    run_kernel_case("nk_angulars_symmetric_u4_cdna5", test_angulars_symmetric<u4x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_angulars_symmetric_u4_cdna5, nk_angulars_symmetric_workspace_u4_cdna5));
    run_kernel_case("nk_euclideans_packed_u4_cdna5", test_euclideans_packed<u4x2_t, rocm_backend_t>, cdna5,
                    nk_dots_pack_size_u4_cdna5, nk_dots_pack_u4_cdna5,
                    with_workspace(nk_euclideans_packed_u4_cdna5, nk_euclideans_packed_workspace_u4_cdna5));
    run_kernel_case("nk_euclideans_symmetric_u4_cdna5", test_euclideans_symmetric<u4x2_t, rocm_backend_t>, cdna5,
                    with_workspace(nk_euclideans_symmetric_u4_cdna5, nk_euclideans_symmetric_workspace_u4_cdna5));
    run_kernel_case("nk_attention_packed_bf16_cdna5",
                    test_attention_packed<bf16_t, rocm_backend_t, attention_weights_t::bits_8_k>, cdna5,
                    nk_attention_pack_size_bf16_cdna5, nk_attention_pack_bf16_cdna5,
                    with_workspace(nk_attention_packed_bf16_cdna5, nk_attention_packed_workspace_bf16_cdna5));
    run_kernel_case("nk_attention_packed_e4m3_cdna5",
                    test_attention_packed<e4m3_t, rocm_backend_t, attention_weights_t::bits_11_k>, cdna5,
                    nk_attention_pack_size_e4m3_cdna5, nk_attention_pack_e4m3_cdna5,
                    with_workspace(nk_attention_packed_e4m3_cdna5, nk_attention_packed_workspace_e4m3_cdna5));
    run_kernel_case("nk_attention_packed_nvfp4_cdna5", test_attention_packed<nvfp4_t, rocm_backend_t>, cdna5,
                    nk_attention_pack_size_nvfp4_cdna5, nk_attention_pack_nvfp4_cdna5,
                    with_workspace(nk_attention_packed_nvfp4_cdna5, nk_attention_packed_workspace_nvfp4_cdna5));
    run_kernel_case("nk_attention_append_bf16_cdna5", test_attention_append<bf16_t, rocm_backend_t>, cdna5,
                    nk_attention_pack_size_bf16_cdna5, nk_attention_packed_shape_bf16_cdna5,
                    nk_attention_pack_bf16_cdna5, nk_attention_append_bf16_cdna5);
    run_kernel_case("nk_attention_append_e4m3_cdna5", test_attention_append<e4m3_t, rocm_backend_t>, cdna5,
                    nk_attention_pack_size_e4m3_cdna5, nk_attention_packed_shape_e4m3_cdna5,
                    nk_attention_pack_e4m3_cdna5, nk_attention_append_e4m3_cdna5);
    run_kernel_case("nk_attention_append_i8_cdna5", test_attention_append<i8_t, rocm_backend_t>, cdna5,
                    nk_attention_pack_size_i8_cdna5, nk_attention_packed_shape_i8_cdna5, nk_attention_pack_i8_cdna5,
                    nk_attention_append_i8_cdna5);
    run_kernel_case("nk_attention_append_nvfp4_cdna5", test_attention_append<nvfp4_t, rocm_backend_t>, cdna5,
                    nk_attention_pack_size_nvfp4_cdna5, nk_attention_packed_shape_nvfp4_cdna5,
                    nk_attention_pack_nvfp4_cdna5, nk_attention_append_nvfp4_cdna5);
    run_kernel_case("nk_attention_packed_i8_cdna5",
                    test_attention_packed<i8_t, rocm_backend_t, attention_weights_t::bits_8_k>, cdna5,
                    nk_attention_pack_size_i8_cdna5, nk_attention_pack_i8_cdna5,
                    with_workspace(nk_attention_packed_i8_cdna5, nk_attention_packed_workspace_i8_cdna5));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_cdna5", test_attention_packed_gradients<bf16_t, rocm_backend_t>, cdna5,
        nk_attention_pack_size_bf16_cdna5, nk_attention_pack_bf16_cdna5,
        with_workspace(nk_attention_packed_gradients_bf16_cdna5, nk_attention_packed_gradients_workspace_bf16_cdna5));
#endif // NUMKONG_TARGET_CDNA5

    run_cross_dispatch_cases<rocm_backend_t>();
}

#else  // !NUMKONG_ARCH_ROCM_
void run_cross_rocm_cases() {}
#endif // NUMKONG_ARCH_ROCM_

} // namespace ashvardanian::numkong::test
