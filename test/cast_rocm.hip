/**
 *  @file test/cast_rocm.hip
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Conversion tests on ROCm, the CPU's FP6 and FP8 ones against HIP intrinsics.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_device.hpp" // `rocm_backend_t`

#if NUMKONG_ARCH_ROCM_
#include "cast.hpp" // `cast_t`

#include <hip/hip_bf16.h> // `__hip_bfloat16_raw`, `__float2bfloat16`
#include <hip/hip_fp16.h> // `__half_raw`, `__half2float`
#include <hip/hip_fp6.h>  // `__hip_cvt_float_to_fp6`, `__hip_cvt_fp6_to_halfraw`
#include <hip/hip_fp8.h>  // `__hip_cvt_float_to_fp8`, `__hip_cvt_fp8_to_halfraw`
#endif                    // NUMKONG_ARCH_ROCM_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_ROCM_

/** HIP's OCP FP8 encoding, saturating E4M3 and overflowing E5M2 to infinity, as NumKong does. */
struct hip_to_fp8_t {
    __hip_fp8_interpretation_t interpretation;

    __device__ __hip_saturation_t saturation() const noexcept {
        return interpretation == __HIP_E4M3 ? __HIP_SATFINITE : __HIP_NOSAT;
    }
    __device__ void operator()(float value, unsigned char *code) const noexcept {
        *code = __hip_cvt_float_to_fp8(value, saturation(), interpretation);
    }
    __device__ void operator()(__half_raw value, unsigned char *code) const noexcept {
        *code = __hip_cvt_halfraw_to_fp8(value, saturation(), interpretation);
    }
    __device__ void operator()(__hip_bfloat16_raw value, unsigned char *code) const noexcept {
        *code = __hip_cvt_bfloat16raw_to_fp8(value, saturation(), interpretation);
    }
};

/** HIP's OCP FP6 encoding, rounding to nearest. */
struct hip_to_fp6_t {
    __hip_fp6_interpretation_t interpretation;

    __device__ void operator()(float value, unsigned char *code) const noexcept {
        *code = __hip_cvt_float_to_fp6(value, interpretation, hipRoundNearest);
    }
    __device__ void operator()(__half_raw value, unsigned char *code) const noexcept {
        *code = __hip_cvt_halfraw_to_fp6(value, interpretation, hipRoundNearest);
    }
    __device__ void operator()(__hip_bfloat16_raw value, unsigned char *code) const noexcept {
        *code = __hip_cvt_bfloat16raw_to_fp6(value, interpretation, hipRoundNearest);
    }
};

/** An F16 value as itself, exactly in F32, or rounded into BF16, into @p destination. */
__device__ inline void store_widened_(__half_raw value, __half_raw *destination) { *destination = value; }
__device__ inline void store_widened_(__half_raw value, float *destination) {
    *destination = __half2float(__half(value));
}
__device__ inline void store_widened_(__half_raw value, __hip_bfloat16_raw *destination) {
    *destination = __float2bfloat16(__half2float(__half(value)));
}

/** HIP's decoding of an OCP FP8 code into F16, as HIP decodes into nothing wider. */
struct hip_from_fp8_t {
    __hip_fp8_interpretation_t interpretation;

    template <typename destination_type_>
    __device__ void operator()(unsigned char code, destination_type_ *destination) const noexcept {
        store_widened_(__hip_cvt_fp8_to_halfraw(code, interpretation), destination);
    }
};

/** HIP's decoding of an OCP FP6 code into F16, as HIP decodes into nothing wider. */
struct hip_from_fp6_t {
    __hip_fp6_interpretation_t interpretation;

    template <typename destination_type_>
    __device__ void operator()(unsigned char code, destination_type_ *destination) const noexcept {
        store_widened_(__hip_cvt_fp6_to_halfraw(code, interpretation), destination);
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
static constexpr auto convert_on_rocm_ = []<typename source_type_, typename destination_type_, typename convert_type_>(
                                             source_type_ const *host_source, destination_type_ *host_destination,
                                             std::size_t count, convert_type_ convert) -> bool {
    auto const [allocator, allocator_status] = nk::hip_unified_allocator<std::byte>::make(
        nk::hip_stream_t::from_raw(nk_cap_rocm_k, nullptr));
    if (nk::failed(allocator_status)) return false;
    using bytes_t = nk::vector<std::byte, nk::hip_unified_allocator<std::byte>>;
    auto [device_source, source_status] = bytes_t::uninitialized(count * sizeof(source_type_), allocator);
    auto [device_destination, destination_status] = bytes_t::uninitialized(count * sizeof(destination_type_),
                                                                           allocator);
    if (nk::failed(source_status) || nk::failed(destination_status)) return false;
    std::memcpy(device_source.raw_values_data(), host_source, count * sizeof(source_type_));
    constexpr unsigned threads = 256;
    convert_kernel_<<<static_cast<unsigned>(nk::divide_round_up(count, threads)), threads>>>(
        reinterpret_cast<source_type_ const *>(device_source.raw_values_data()),
        reinterpret_cast<destination_type_ *>(device_destination.raw_values_data()), count, convert);
    if (hipGetLastError() != hipSuccess || nk_stream_synchronize_rocm(nullptr) != nk_success_k) return false;
    std::memcpy(host_destination, device_destination.raw_values_data(), count * sizeof(destination_type_));
    return true;
};

/** Every FP8 and FP6 encoding of F32, F16 and BF16 values through @p kernel against HIP's. */
static error_stats_t test_cast_to_small_rocm(cast_t kernel) {
    error_stats_t stats(comparison_family_t::exact_k);
    for (hip_to_fp8_t const convert : {hip_to_fp8_t {__HIP_E4M3}, hip_to_fp8_t {__HIP_E5M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __HIP_E4M3 ? nk_e4m3_k : nk_e5m2_k;
        stats.expect_true(sweep_narrowing_<f32_t, float>("fp32 → fp8", dtype, 0xFF, kernel, convert_on_rocm_, convert),
                          "fp32 → fp8 (exhaustive 2^32)");
        stats.expect_true(
            sweep_narrowing_<f16_t, __half_raw>("fp16 → fp8", dtype, 0xFF, kernel, convert_on_rocm_, convert),
            "fp16 → fp8 (exhaustive 2^16)");
        stats.expect_true(
            sweep_narrowing_<bf16_t, __hip_bfloat16_raw>("bf16 → fp8", dtype, 0xFF, kernel, convert_on_rocm_, convert),
            "bf16 → fp8 (exhaustive 2^16)");
    }
    for (hip_to_fp6_t const convert : {hip_to_fp6_t {__HIP_E2M3}, hip_to_fp6_t {__HIP_E3M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __HIP_E2M3 ? nk_e2m3_k : nk_e3m2_k;
        stats.expect_true(sweep_narrowing_<f32_t, float>("fp32 → fp6", dtype, 0x3F, kernel, convert_on_rocm_, convert),
                          "fp32 → fp6 (exhaustive 2^32)");
        stats.expect_true(
            sweep_narrowing_<f16_t, __half_raw>("fp16 → fp6", dtype, 0x3F, kernel, convert_on_rocm_, convert),
            "fp16 → fp6 (exhaustive 2^16)");
        stats.expect_true(
            sweep_narrowing_<bf16_t, __hip_bfloat16_raw>("bf16 → fp6", dtype, 0x3F, kernel, convert_on_rocm_, convert),
            "bf16 → fp6 (exhaustive 2^16)");
    }
    return stats;
}

/** Every FP8 and FP6 decoding into F32, F16 and BF16 through @p kernel against HIP's. */
static error_stats_t test_cast_from_small_rocm(cast_t kernel) {
    error_stats_t stats(comparison_family_t::exact_k);
    for (hip_from_fp8_t const convert : {hip_from_fp8_t {__HIP_E4M3}, hip_from_fp8_t {__HIP_E5M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __HIP_E4M3 ? nk_e4m3_k : nk_e5m2_k;
        stats.expect_true(sweep_widening_<f32_t, float>("fp8 → fp32", dtype, 256, kernel, convert_on_rocm_, convert),
                          "fp8 → fp32 (exhaustive 2^8)");
        stats.expect_true(
            sweep_widening_<f16_t, __half_raw>("fp8 → fp16", dtype, 256, kernel, convert_on_rocm_, convert),
            "fp8 → fp16 (exhaustive 2^8)");
        stats.expect_true(
            sweep_widening_<bf16_t, __hip_bfloat16_raw>("fp8 → bf16", dtype, 256, kernel, convert_on_rocm_, convert),
            "fp8 → bf16 (exhaustive 2^8)");
    }
    for (hip_from_fp6_t const convert : {hip_from_fp6_t {__HIP_E2M3}, hip_from_fp6_t {__HIP_E3M2}}) {
        nk_dtype_t const dtype = convert.interpretation == __HIP_E2M3 ? nk_e2m3_k : nk_e3m2_k;
        stats.expect_true(sweep_widening_<f32_t, float>("fp6 → fp32", dtype, 64, kernel, convert_on_rocm_, convert),
                          "fp6 → fp32 (exhaustive 2^6)");
        stats.expect_true(
            sweep_widening_<f16_t, __half_raw>("fp6 → fp16", dtype, 64, kernel, convert_on_rocm_, convert),
            "fp6 → fp16 (exhaustive 2^6)");
        stats.expect_true(
            sweep_widening_<bf16_t, __hip_bfloat16_raw>("fp6 → bf16", dtype, 64, kernel, convert_on_rocm_, convert),
            "fp6 → bf16 (exhaustive 2^6)");
    }
    return stats;
}

void run_cast_rocm_cases() {
    // CDNA4 converts OCP FP8 and FP6, where CDNA3 has only the FNUZ formats
    auto const cdna4 = nk_cap_cdna4_k;
    run_kernel_case("test_cast_to_small_rocm(nk_cast_serial)", test_cast_to_small_rocm, cdna4, nk_cast_serial);
    run_kernel_case("test_cast_to_small_rocm(cpu_best<nk_cast_best>)", test_cast_to_small_rocm, cdna4,
                    cpu_best<nk_cast_best>);
    run_kernel_case("test_cast_from_small_rocm(nk_cast_serial)", test_cast_from_small_rocm, cdna4, nk_cast_serial);
    run_kernel_case("test_cast_from_small_rocm(cpu_best<nk_cast_best>)", test_cast_from_small_rocm, cdna4,
                    cpu_best<nk_cast_best>);

    auto const rocm = nk_cap_rocm_k;
    run_kernel_case("test_cast_pairs<rocm_backend_t>(nk_cast_rocm)", test_cast_pairs<rocm_backend_t>, rocm,
                    nk_cast_rocm);
    run_kernel_case("test_cast_block_scaled<rocm_backend_t>(nk_cast_rocm)", test_cast_block_scaled<rocm_backend_t>,
                    rocm, nk_cast_rocm);
}

#else  // !NUMKONG_ARCH_ROCM_
void run_cast_rocm_cases() {}
#endif // NUMKONG_ARCH_ROCM_

} // namespace ashvardanian::numkong::test
