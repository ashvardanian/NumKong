/**
 *  @file test/reduce_cuda.cu
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Reduction tests on CUDA.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_device.hpp" // `cuda_backend_t`

#if NUMKONG_ARCH_CUDA_
#include "reduce.hpp" // `test_reduce_moments`
#endif // NUMKONG_ARCH_CUDA_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_
void run_reduce_cuda_cases() {
#if NUMKONG_TARGET_CUDA
    auto const cuda = nk_cap_cuda_k;
    run_kernel_case("nk_reduce_moments_f32_cuda", test_reduce_moments<f32_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_f32_cuda);
    run_kernel_case("nk_reduce_moments_f64_cuda", test_reduce_moments<f64_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_f64_cuda);
    run_kernel_case("nk_reduce_moments_i8_cuda", test_reduce_moments<i8_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_i8_cuda);
    run_kernel_case("nk_reduce_moments_u8_cuda", test_reduce_moments<u8_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_u8_cuda);
    run_kernel_case("nk_reduce_moments_i16_cuda", test_reduce_moments<i16_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_i16_cuda);
    run_kernel_case("nk_reduce_moments_u16_cuda", test_reduce_moments<u16_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_u16_cuda);
    run_kernel_case("nk_reduce_moments_i32_cuda", test_reduce_moments<i32_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_i32_cuda);
    run_kernel_case("nk_reduce_moments_u32_cuda", test_reduce_moments<u32_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_u32_cuda);
    run_kernel_case("nk_reduce_moments_i64_cuda", test_reduce_moments<i64_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_i64_cuda);
    run_kernel_case("nk_reduce_moments_u64_cuda", test_reduce_moments<u64_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_u64_cuda);
    run_kernel_case("nk_reduce_moments_f16_cuda", test_reduce_moments<f16_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_f16_cuda);
    run_kernel_case("nk_reduce_moments_bf16_cuda", test_reduce_moments<bf16_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_bf16_cuda);
    run_kernel_case("nk_reduce_moments_e4m3_cuda", test_reduce_moments<e4m3_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_e4m3_cuda);
    run_kernel_case("nk_reduce_moments_e5m2_cuda", test_reduce_moments<e5m2_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_e5m2_cuda);
    run_kernel_case("nk_reduce_moments_e2m3_cuda", test_reduce_moments<e2m3_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_e2m3_cuda);
    run_kernel_case("nk_reduce_moments_e3m2_cuda", test_reduce_moments<e3m2_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_e3m2_cuda);
    run_kernel_case("nk_reduce_moments_e2m1_cuda", test_reduce_moments<e2m1x2_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_e2m1_cuda);
    run_kernel_case("nk_reduce_moments_i4_cuda", test_reduce_moments<i4x2_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_i4_cuda);
    run_kernel_case("nk_reduce_moments_u4_cuda", test_reduce_moments<u4x2_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_u4_cuda);
    run_kernel_case("nk_reduce_moments_u1_cuda", test_reduce_moments<u1x8_t, cuda_backend_t>, cuda,
                    nk_reduce_moments_u1_cuda);
    run_kernel_case("nk_reduce_minmax_f32_cuda", test_reduce_minmax<f32_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_f32_cuda);
    run_kernel_case("nk_reduce_minmax_f64_cuda", test_reduce_minmax<f64_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_f64_cuda);
    run_kernel_case("nk_reduce_minmax_i8_cuda", test_reduce_minmax<i8_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_i8_cuda);
    run_kernel_case("nk_reduce_minmax_u8_cuda", test_reduce_minmax<u8_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_u8_cuda);
    run_kernel_case("nk_reduce_minmax_i16_cuda", test_reduce_minmax<i16_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_i16_cuda);
    run_kernel_case("nk_reduce_minmax_u16_cuda", test_reduce_minmax<u16_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_u16_cuda);
    run_kernel_case("nk_reduce_minmax_i32_cuda", test_reduce_minmax<i32_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_i32_cuda);
    run_kernel_case("nk_reduce_minmax_u32_cuda", test_reduce_minmax<u32_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_u32_cuda);
    run_kernel_case("nk_reduce_minmax_i64_cuda", test_reduce_minmax<i64_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_i64_cuda);
    run_kernel_case("nk_reduce_minmax_u64_cuda", test_reduce_minmax<u64_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_u64_cuda);
    run_kernel_case("nk_reduce_minmax_f16_cuda", test_reduce_minmax<f16_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_f16_cuda);
    run_kernel_case("nk_reduce_minmax_bf16_cuda", test_reduce_minmax<bf16_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_bf16_cuda);
    run_kernel_case("nk_reduce_minmax_e4m3_cuda", test_reduce_minmax<e4m3_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_e4m3_cuda);
    run_kernel_case("nk_reduce_minmax_e5m2_cuda", test_reduce_minmax<e5m2_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_e5m2_cuda);
    run_kernel_case("nk_reduce_minmax_e2m3_cuda", test_reduce_minmax<e2m3_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_e2m3_cuda);
    run_kernel_case("nk_reduce_minmax_e3m2_cuda", test_reduce_minmax<e3m2_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_e3m2_cuda);
    run_kernel_case("nk_reduce_minmax_i4_cuda", test_reduce_minmax<i4x2_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_i4_cuda);
    run_kernel_case("nk_reduce_minmax_u4_cuda", test_reduce_minmax<u4x2_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_u4_cuda);
    run_kernel_case("nk_reduce_minmax_u1_cuda", test_reduce_minmax<u1x8_t, cuda_backend_t>, cuda,
                    nk_reduce_minmax_u1_cuda);
#endif // NUMKONG_TARGET_CUDA
}

#else  // !NUMKONG_ARCH_CUDA_
void run_reduce_cuda_cases() {}
#endif // NUMKONG_ARCH_CUDA_

} // namespace ashvardanian::numkong::test
