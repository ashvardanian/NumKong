/**
 *  @file test/cast_cuda.cu
 *  @author Ash Vardanian
 *  @date April 15, 2026
 *  @brief FP6 and FP8 conversions against CUDA intrinsics over every input encoding.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_cuda.hpp"   // `cuda_device_scope_t`
#include "backend_device.hpp" // `cuda_backend_t`

#if NUMKONG_ARCH_CUDA_
#include "cast.hpp" // `cast_t`, `test_cast_pairs`

#include <cuda_bf16.h> // `__nv_bfloat16_raw`
#include <cuda_fp16.h> // `__half_raw`
#include <cuda_fp6.h>  // `__nv_fp6_interpretation_t`
#include <cuda_fp8.h>  // `__nv_fp8_interpretation_t`

#endif // NUMKONG_ARCH_CUDA_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_

/** CUDA's OCP FP8 encoding, saturating E4M3 and overflowing E5M2 to infinity, as NumKong does. */
struct cuda_to_fp8_t {
    __nv_fp8_interpretation_t interpretation;

    __device__ __nv_saturation_t saturation() const noexcept {
        return interpretation == __NV_E4M3 ? __NV_SATFINITE : __NV_NOSAT;
    }
    __device__ void operator()(float value, unsigned char *code) const noexcept {
        *code = __nv_cvt_float_to_fp8(value, saturation(), interpretation);
    }
    __device__ void operator()(__half_raw value, unsigned char *code) const noexcept {
        *code = __nv_cvt_halfraw_to_fp8(value, saturation(), interpretation);
    }
    __device__ void operator()(__nv_bfloat16_raw value, unsigned char *code) const noexcept {
        *code = __nv_cvt_bfloat16raw_to_fp8(value, saturation(), interpretation);
    }
};

/** CUDA's OCP FP6 encoding, rounding to nearest. */
struct cuda_to_fp6_t {
    __nv_fp6_interpretation_t interpretation;

    __device__ void operator()(float value, unsigned char *code) const noexcept {
        *code = __nv_cvt_float_to_fp6(value, interpretation, cudaRoundNearest);
    }
    __device__ void operator()(__half_raw value, unsigned char *code) const noexcept {
        *code = __nv_cvt_halfraw_to_fp6(value, interpretation, cudaRoundNearest);
    }
    __device__ void operator()(__nv_bfloat16_raw value, unsigned char *code) const noexcept {
        *code = __nv_cvt_bfloat16raw_to_fp6(value, interpretation, cudaRoundNearest);
    }
};

/** An F16 value as itself, exactly in F32, or rounded into BF16, into @p destination. */
__device__ inline void store_widened_(__half_raw value, __half_raw *destination) { *destination = value; }
__device__ inline void store_widened_(__half_raw value, float *destination) {
    *destination = __half2float(__half(value));
}
__device__ inline void store_widened_(__half_raw value, __nv_bfloat16_raw *destination) {
    *destination = __float2bfloat16(__half2float(__half(value)));
}

/** CUDA's decoding of an OCP FP8 code into F16, as CUDA decodes into nothing wider. */
struct cuda_from_fp8_t {
    __nv_fp8_interpretation_t interpretation;

    template <typename destination_type_>
    __device__ void operator()(unsigned char code, destination_type_ *destination) const noexcept {
        store_widened_(__nv_cvt_fp8_to_halfraw(code, interpretation), destination);
    }
};

/** CUDA's decoding of an OCP FP6 code into F16, as CUDA decodes into nothing wider. */
struct cuda_from_fp6_t {
    __nv_fp6_interpretation_t interpretation;

    template <typename destination_type_>
    __device__ void operator()(unsigned char code, destination_type_ *destination) const noexcept {
        store_widened_(__nv_cvt_fp6_to_halfraw(code, interpretation), destination);
    }
};

template <typename source_type_, typename destination_type_, typename convert_type_>
__global__ void convert_kernel_(source_type_ const *source, destination_type_ *destination, std::size_t count,
                                convert_type_ convert) {
    std::size_t const index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) convert(source[index], destination + index);
}

/** Converts @p count values of @p host_source through @p convert in unified memory into
 *  @p host_destination. */
static constexpr auto convert_on_cuda_ = []<typename source_type_, typename destination_type_, typename convert_type_>(
                                             source_type_ const *host_source, destination_type_ *host_destination,
                                             std::size_t count, convert_type_ convert) -> bool {
    auto const [allocator, allocator_status] = nk::cuda_unified_allocator<std::byte>::make(
        nk::cuda_stream_t::from_raw(nk_cap_cuda_k, nullptr));
    if (nk::failed(allocator_status)) return false;
    using bytes_t = nk::vector<std::byte, nk::cuda_unified_allocator<std::byte>>;
    auto [device_source, source_status] = bytes_t::uninitialized(count * sizeof(source_type_), allocator);
    auto [device_destination, destination_status] = bytes_t::uninitialized(count * sizeof(destination_type_),
                                                                           allocator);
    if (nk::failed(source_status) || nk::failed(destination_status)) return false;
    std::memcpy(device_source.raw_values_data(), host_source, count * sizeof(source_type_));
    constexpr unsigned threads = 256;
    convert_kernel_<<<static_cast<unsigned>(nk::divide_round_up(count, threads)), threads>>>(
        reinterpret_cast<source_type_ const *>(device_source.raw_values_data()),
        reinterpret_cast<destination_type_ *>(device_destination.raw_values_data()), count, convert);
    if (!expect_device_success(cudaGetLastError())) return false;
    if (nk_stream_synchronize_cuda(nullptr) != nk_success_k) return false;
    std::memcpy(host_destination, device_destination.raw_values_data(), count * sizeof(destination_type_));
    return true;
};

/** Every FP8 and FP6 encoding of F32, F16 and BF16 values through @p kernel against CUDA's. */
static error_stats_t test_cast_to_small_cuda(cast_t kernel) {
    error_stats_t stats(comparison_family_t::exact_k);
    for (cuda_to_fp8_t const convert : {cuda_to_fp8_t {__NV_E4M3}, cuda_to_fp8_t {__NV_E5M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __NV_E4M3 ? nk_e4m3_k : nk_e5m2_k;
        stats.expect_true(sweep_narrowing_<f32_t, float>("fp32 → fp8", dtype, 0xFF, kernel, convert_on_cuda_, convert),
                          "fp32 → fp8 (exhaustive 2^32)");
        stats.expect_true(
            sweep_narrowing_<f16_t, __half_raw>("fp16 → fp8", dtype, 0xFF, kernel, convert_on_cuda_, convert),
            "fp16 → fp8 (exhaustive 2^16)");
        stats.expect_true(
            sweep_narrowing_<bf16_t, __nv_bfloat16_raw>("bf16 → fp8", dtype, 0xFF, kernel, convert_on_cuda_, convert),
            "bf16 → fp8 (exhaustive 2^16)");
    }
    for (cuda_to_fp6_t const convert : {cuda_to_fp6_t {__NV_E2M3}, cuda_to_fp6_t {__NV_E3M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __NV_E2M3 ? nk_e2m3_k : nk_e3m2_k;
        stats.expect_true(sweep_narrowing_<f32_t, float>("fp32 → fp6", dtype, 0x3F, kernel, convert_on_cuda_, convert),
                          "fp32 → fp6 (exhaustive 2^32)");
        stats.expect_true(
            sweep_narrowing_<f16_t, __half_raw>("fp16 → fp6", dtype, 0x3F, kernel, convert_on_cuda_, convert),
            "fp16 → fp6 (exhaustive 2^16)");
        stats.expect_true(
            sweep_narrowing_<bf16_t, __nv_bfloat16_raw>("bf16 → fp6", dtype, 0x3F, kernel, convert_on_cuda_, convert),
            "bf16 → fp6 (exhaustive 2^16)");
    }
    return stats;
}

/** Every FP8 and FP6 decoding into F32, F16 and BF16 through @p kernel against CUDA's. */
static error_stats_t test_cast_from_small_cuda(cast_t kernel) {
    error_stats_t stats(comparison_family_t::exact_k);
    for (cuda_from_fp8_t const convert : {cuda_from_fp8_t {__NV_E4M3}, cuda_from_fp8_t {__NV_E5M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __NV_E4M3 ? nk_e4m3_k : nk_e5m2_k;
        stats.expect_true(sweep_widening_<f32_t, float>("fp8 → fp32", dtype, 256, kernel, convert_on_cuda_, convert),
                          "fp8 → fp32 (exhaustive 2^8)");
        stats.expect_true(
            sweep_widening_<f16_t, __half_raw>("fp8 → fp16", dtype, 256, kernel, convert_on_cuda_, convert),
            "fp8 → fp16 (exhaustive 2^8)");
        stats.expect_true(
            sweep_widening_<bf16_t, __nv_bfloat16_raw>("fp8 → bf16", dtype, 256, kernel, convert_on_cuda_, convert),
            "fp8 → bf16 (exhaustive 2^8)");
    }
    for (cuda_from_fp6_t const convert : {cuda_from_fp6_t {__NV_E2M3}, cuda_from_fp6_t {__NV_E3M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __NV_E2M3 ? nk_e2m3_k : nk_e3m2_k;
        stats.expect_true(sweep_widening_<f32_t, float>("fp6 → fp32", dtype, 64, kernel, convert_on_cuda_, convert),
                          "fp6 → fp32 (exhaustive 2^6)");
        stats.expect_true(
            sweep_widening_<f16_t, __half_raw>("fp6 → fp16", dtype, 64, kernel, convert_on_cuda_, convert),
            "fp6 → fp16 (exhaustive 2^6)");
        stats.expect_true(
            sweep_widening_<bf16_t, __nv_bfloat16_raw>("fp6 → bf16", dtype, 64, kernel, convert_on_cuda_, convert),
            "fp6 → bf16 (exhaustive 2^6)");
    }
    return stats;
}

static void run_cast_cuda_conformance_cases() {
    cuda_device_scope_t device(test_run.settings.device_ordinal);
    if (!expect_device_success(device.status)) return;

    auto const cuda = nk_cap_cuda_k;
    run_kernel_case("test_cast_to_small_cuda(nk_cast_serial)", test_cast_to_small_cuda, cuda, nk_cast_serial);
    run_kernel_case("test_cast_to_small_cuda(cpu_best<nk_cast_best>)", test_cast_to_small_cuda, cuda,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast_from_small_cuda(nk_cast_serial)", test_cast_from_small_cuda, cuda, nk_cast_serial);
    run_kernel_case("test_cast_from_small_cuda(cpu_best<nk_cast_best>)", test_cast_from_small_cuda, cuda,
                    cpu_best<nk_cast_best>);
}

void run_cast_cuda_cases() {
    run_cast_cuda_conformance_cases();
#if NUMKONG_TARGET_CUDA
    auto const cuda = nk_cap_cuda_k;
    run_kernel_case("test_cast_pairs<cuda_backend_t>(nk_cast_cuda)", test_cast_pairs<cuda_backend_t>, cuda,
                    nk_cast_cuda);
    run_kernel_case("test_cast_block_scaled<cuda_backend_t>(nk_cast_cuda)", test_cast_block_scaled<cuda_backend_t>,
                    cuda, nk_cast_cuda);
#endif // NUMKONG_TARGET_CUDA
#if NUMKONG_TARGET_AMPERE
    auto const ampere = nk_cap_ampere_k;
    run_kernel_case("test_cast_pairs<cuda_backend_t>(nk_cast_ampere)", test_cast_pairs<cuda_backend_t>, ampere,
                    nk_cast_ampere);
#endif // NUMKONG_TARGET_AMPERE
#if NUMKONG_TARGET_ADA
    auto const ada = nk_cap_ada_k;
    run_kernel_case("test_cast_pairs<cuda_backend_t>(nk_cast_ada)", test_cast_pairs<cuda_backend_t>, ada, nk_cast_ada);
#endif // NUMKONG_TARGET_ADA
}

#else // !NUMKONG_ARCH_CUDA_
void run_cast_cuda_cases() {}

#endif // NUMKONG_ARCH_CUDA_

} // namespace ashvardanian::numkong::test
