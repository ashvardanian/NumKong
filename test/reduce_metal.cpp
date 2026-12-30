/**
 *  @file test/reduce_metal.cpp
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Reduction tests on Metal.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_device.hpp" // `metal_backend_t`

#if NUMKONG_ARCH_METAL_
#include "reduce.hpp" // `test_reduce_moments`
#endif                // NUMKONG_ARCH_METAL_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_METAL_
void run_reduce_metal_cases() {
#if NUMKONG_TARGET_METAL
    auto const metal = nk_cap_metal_k;
    run_kernel_case("nk_reduce_moments_f16_metal", test_reduce_moments<f16_t, metal_backend_t>, metal,
                    nk_reduce_moments_f16_metal);
    run_kernel_case("nk_reduce_moments_bf16_metal", test_reduce_moments<bf16_t, metal_backend_t>, metal,
                    nk_reduce_moments_bf16_metal);
    run_kernel_case("nk_reduce_moments_e4m3_metal", test_reduce_moments<e4m3_t, metal_backend_t>, metal,
                    nk_reduce_moments_e4m3_metal);
    run_kernel_case("nk_reduce_moments_e5m2_metal", test_reduce_moments<e5m2_t, metal_backend_t>, metal,
                    nk_reduce_moments_e5m2_metal);
    run_kernel_case("nk_reduce_moments_e2m3_metal", test_reduce_moments<e2m3_t, metal_backend_t>, metal,
                    nk_reduce_moments_e2m3_metal);
    run_kernel_case("nk_reduce_moments_e3m2_metal", test_reduce_moments<e3m2_t, metal_backend_t>, metal,
                    nk_reduce_moments_e3m2_metal);
    run_kernel_case("nk_reduce_moments_e2m1_metal", test_reduce_moments<e2m1x2_t, metal_backend_t>, metal,
                    nk_reduce_moments_e2m1_metal);
    run_kernel_case("nk_reduce_moments_i8_metal", test_reduce_moments<i8_t, metal_backend_t>, metal,
                    nk_reduce_moments_i8_metal);
    run_kernel_case("nk_reduce_moments_u8_metal", test_reduce_moments<u8_t, metal_backend_t>, metal,
                    nk_reduce_moments_u8_metal);
    run_kernel_case("nk_reduce_moments_i16_metal", test_reduce_moments<i16_t, metal_backend_t>, metal,
                    nk_reduce_moments_i16_metal);
    run_kernel_case("nk_reduce_moments_u16_metal", test_reduce_moments<u16_t, metal_backend_t>, metal,
                    nk_reduce_moments_u16_metal);
    run_kernel_case("nk_reduce_moments_i32_metal", test_reduce_moments<i32_t, metal_backend_t>, metal,
                    nk_reduce_moments_i32_metal);
    run_kernel_case("nk_reduce_moments_u32_metal", test_reduce_moments<u32_t, metal_backend_t>, metal,
                    nk_reduce_moments_u32_metal);
    run_kernel_case("nk_reduce_moments_i64_metal", test_reduce_moments<i64_t, metal_backend_t>, metal,
                    nk_reduce_moments_i64_metal);
    run_kernel_case("nk_reduce_moments_u64_metal", test_reduce_moments<u64_t, metal_backend_t>, metal,
                    nk_reduce_moments_u64_metal);
    run_kernel_case("nk_reduce_moments_i4_metal", test_reduce_moments<i4x2_t, metal_backend_t>, metal,
                    nk_reduce_moments_i4_metal);
    run_kernel_case("nk_reduce_moments_u4_metal", test_reduce_moments<u4x2_t, metal_backend_t>, metal,
                    nk_reduce_moments_u4_metal);
    run_kernel_case("nk_reduce_moments_u1_metal", test_reduce_moments<u1x8_t, metal_backend_t>, metal,
                    nk_reduce_moments_u1_metal);
    run_kernel_case("nk_reduce_minmax_f32_metal", test_reduce_minmax<f32_t, metal_backend_t>, metal,
                    nk_reduce_minmax_f32_metal);
    run_kernel_case("nk_reduce_minmax_f16_metal", test_reduce_minmax<f16_t, metal_backend_t>, metal,
                    nk_reduce_minmax_f16_metal);
    run_kernel_case("nk_reduce_minmax_bf16_metal", test_reduce_minmax<bf16_t, metal_backend_t>, metal,
                    nk_reduce_minmax_bf16_metal);
    run_kernel_case("nk_reduce_minmax_e4m3_metal", test_reduce_minmax<e4m3_t, metal_backend_t>, metal,
                    nk_reduce_minmax_e4m3_metal);
    run_kernel_case("nk_reduce_minmax_e5m2_metal", test_reduce_minmax<e5m2_t, metal_backend_t>, metal,
                    nk_reduce_minmax_e5m2_metal);
    run_kernel_case("nk_reduce_minmax_e2m3_metal", test_reduce_minmax<e2m3_t, metal_backend_t>, metal,
                    nk_reduce_minmax_e2m3_metal);
    run_kernel_case("nk_reduce_minmax_e3m2_metal", test_reduce_minmax<e3m2_t, metal_backend_t>, metal,
                    nk_reduce_minmax_e3m2_metal);
    run_kernel_case("nk_reduce_minmax_i8_metal", test_reduce_minmax<i8_t, metal_backend_t>, metal,
                    nk_reduce_minmax_i8_metal);
    run_kernel_case("nk_reduce_minmax_u8_metal", test_reduce_minmax<u8_t, metal_backend_t>, metal,
                    nk_reduce_minmax_u8_metal);
    run_kernel_case("nk_reduce_minmax_i16_metal", test_reduce_minmax<i16_t, metal_backend_t>, metal,
                    nk_reduce_minmax_i16_metal);
    run_kernel_case("nk_reduce_minmax_u16_metal", test_reduce_minmax<u16_t, metal_backend_t>, metal,
                    nk_reduce_minmax_u16_metal);
    run_kernel_case("nk_reduce_minmax_i32_metal", test_reduce_minmax<i32_t, metal_backend_t>, metal,
                    nk_reduce_minmax_i32_metal);
    run_kernel_case("nk_reduce_minmax_u32_metal", test_reduce_minmax<u32_t, metal_backend_t>, metal,
                    nk_reduce_minmax_u32_metal);
    run_kernel_case("nk_reduce_minmax_i64_metal", test_reduce_minmax<i64_t, metal_backend_t>, metal,
                    nk_reduce_minmax_i64_metal);
    run_kernel_case("nk_reduce_minmax_u64_metal", test_reduce_minmax<u64_t, metal_backend_t>, metal,
                    nk_reduce_minmax_u64_metal);
    run_kernel_case("nk_reduce_minmax_i4_metal", test_reduce_minmax<i4x2_t, metal_backend_t>, metal,
                    nk_reduce_minmax_i4_metal);
    run_kernel_case("nk_reduce_minmax_u4_metal", test_reduce_minmax<u4x2_t, metal_backend_t>, metal,
                    nk_reduce_minmax_u4_metal);
    run_kernel_case("nk_reduce_minmax_u1_metal", test_reduce_minmax<u1x8_t, metal_backend_t>, metal,
                    nk_reduce_minmax_u1_metal);
#endif // NUMKONG_TARGET_METAL
}

#else  // !NUMKONG_ARCH_METAL_
void run_reduce_metal_cases() {}
#endif // NUMKONG_ARCH_METAL_

} // namespace ashvardanian::numkong::test
