/**
 *  @file test/each_metal.cpp
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Elementwise operation tests on Metal.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_device.hpp" // `metal_backend_t`

#if NUMKONG_ARCH_METAL_
#include "each.hpp" // `test_rmsnorm`
#endif // NUMKONG_ARCH_METAL_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_METAL_
void run_each_metal_cases() {
#if NUMKONG_TARGET_METAL
    auto const metal = nk_cap_metal_k;
    run_kernel_case("nk_each_add_f32_metal", test_add<f32_t, metal_backend_t>, metal, nk_each_add_f32_metal);
    run_kernel_case("nk_each_add_f16_metal", test_add<f16_t, metal_backend_t>, metal, nk_each_add_f16_metal);
    run_kernel_case("nk_each_add_bf16_metal", test_add<bf16_t, metal_backend_t>, metal, nk_each_add_bf16_metal);
    run_kernel_case("nk_each_add_e4m3_metal", test_add<e4m3_t, metal_backend_t>, metal, nk_each_add_e4m3_metal);
    run_kernel_case("nk_each_add_e5m2_metal", test_add<e5m2_t, metal_backend_t>, metal, nk_each_add_e5m2_metal);
    run_kernel_case("nk_each_add_e2m3_metal", test_add<e2m3_t, metal_backend_t>, metal, nk_each_add_e2m3_metal);
    run_kernel_case("nk_each_add_e3m2_metal", test_add<e3m2_t, metal_backend_t>, metal, nk_each_add_e3m2_metal);
    run_kernel_case("nk_each_add_i8_metal", test_add<i8_t, metal_backend_t>, metal, nk_each_add_i8_metal);
    run_kernel_case("nk_each_add_u8_metal", test_add<u8_t, metal_backend_t>, metal, nk_each_add_u8_metal);
    run_kernel_case("nk_each_add_i16_metal", test_add<i16_t, metal_backend_t>, metal, nk_each_add_i16_metal);
    run_kernel_case("nk_each_add_u16_metal", test_add<u16_t, metal_backend_t>, metal, nk_each_add_u16_metal);
    run_kernel_case("nk_each_add_i32_metal", test_add<i32_t, metal_backend_t>, metal, nk_each_add_i32_metal);
    run_kernel_case("nk_each_add_u32_metal", test_add<u32_t, metal_backend_t>, metal, nk_each_add_u32_metal);
    run_kernel_case("nk_each_add_i64_metal", test_add<i64_t, metal_backend_t>, metal, nk_each_add_i64_metal);
    run_kernel_case("nk_each_add_u64_metal", test_add<u64_t, metal_backend_t>, metal, nk_each_add_u64_metal);
    run_kernel_case("nk_each_add_f32c_metal", test_add<f32c_t, metal_backend_t>, metal, nk_each_add_f32c_metal);
    run_kernel_case("nk_each_scale_f32_metal", test_scale<f32_t, metal_backend_t>, metal, nk_each_scale_f32_metal);
    run_kernel_case("nk_each_scale_f16_metal", test_scale<f16_t, metal_backend_t>, metal, nk_each_scale_f16_metal);
    run_kernel_case("nk_each_scale_bf16_metal", test_scale<bf16_t, metal_backend_t>, metal, nk_each_scale_bf16_metal);
    run_kernel_case("nk_each_scale_e4m3_metal", test_scale<e4m3_t, metal_backend_t>, metal, nk_each_scale_e4m3_metal);
    run_kernel_case("nk_each_scale_e5m2_metal", test_scale<e5m2_t, metal_backend_t>, metal, nk_each_scale_e5m2_metal);
    run_kernel_case("nk_each_scale_e2m3_metal", test_scale<e2m3_t, metal_backend_t>, metal, nk_each_scale_e2m3_metal);
    run_kernel_case("nk_each_scale_e3m2_metal", test_scale<e3m2_t, metal_backend_t>, metal, nk_each_scale_e3m2_metal);
    run_kernel_case("nk_each_scale_i8_metal", test_scale<i8_t, metal_backend_t>, metal, nk_each_scale_i8_metal);
    run_kernel_case("nk_each_scale_u8_metal", test_scale<u8_t, metal_backend_t>, metal, nk_each_scale_u8_metal);
    run_kernel_case("nk_each_scale_i16_metal", test_scale<i16_t, metal_backend_t>, metal, nk_each_scale_i16_metal);
    run_kernel_case("nk_each_scale_u16_metal", test_scale<u16_t, metal_backend_t>, metal, nk_each_scale_u16_metal);
    run_kernel_case("nk_each_scale_f32c_metal", test_scale<f32c_t, metal_backend_t>, metal, nk_each_scale_f32c_metal);
    run_kernel_case("nk_each_blend_f32_metal", test_blend<f32_t, metal_backend_t>, metal, nk_each_blend_f32_metal);
    run_kernel_case("nk_each_blend_f16_metal", test_blend<f16_t, metal_backend_t>, metal, nk_each_blend_f16_metal);
    run_kernel_case("nk_each_blend_bf16_metal", test_blend<bf16_t, metal_backend_t>, metal, nk_each_blend_bf16_metal);
    run_kernel_case("nk_each_blend_e4m3_metal", test_blend<e4m3_t, metal_backend_t>, metal, nk_each_blend_e4m3_metal);
    run_kernel_case("nk_each_blend_e5m2_metal", test_blend<e5m2_t, metal_backend_t>, metal, nk_each_blend_e5m2_metal);
    run_kernel_case("nk_each_blend_e2m3_metal", test_blend<e2m3_t, metal_backend_t>, metal, nk_each_blend_e2m3_metal);
    run_kernel_case("nk_each_blend_e3m2_metal", test_blend<e3m2_t, metal_backend_t>, metal, nk_each_blend_e3m2_metal);
    run_kernel_case("nk_each_blend_i8_metal", test_blend<i8_t, metal_backend_t>, metal, nk_each_blend_i8_metal);
    run_kernel_case("nk_each_blend_u8_metal", test_blend<u8_t, metal_backend_t>, metal, nk_each_blend_u8_metal);
    run_kernel_case("nk_each_blend_i16_metal", test_blend<i16_t, metal_backend_t>, metal, nk_each_blend_i16_metal);
    run_kernel_case("nk_each_blend_u16_metal", test_blend<u16_t, metal_backend_t>, metal, nk_each_blend_u16_metal);
    run_kernel_case("nk_each_blend_f32c_metal", test_blend<f32c_t, metal_backend_t>, metal, nk_each_blend_f32c_metal);
    run_kernel_case("nk_each_fma_f32_metal", test_fma<f32_t, metal_backend_t>, metal, nk_each_fma_f32_metal);
    run_kernel_case("nk_each_fma_f16_metal", test_fma<f16_t, metal_backend_t>, metal, nk_each_fma_f16_metal);
    run_kernel_case("nk_each_fma_bf16_metal", test_fma<bf16_t, metal_backend_t>, metal, nk_each_fma_bf16_metal);
    run_kernel_case("nk_each_fma_e4m3_metal", test_fma<e4m3_t, metal_backend_t>, metal, nk_each_fma_e4m3_metal);
    run_kernel_case("nk_each_fma_e5m2_metal", test_fma<e5m2_t, metal_backend_t>, metal, nk_each_fma_e5m2_metal);
    run_kernel_case("nk_each_fma_e2m3_metal", test_fma<e2m3_t, metal_backend_t>, metal, nk_each_fma_e2m3_metal);
    run_kernel_case("nk_each_fma_e3m2_metal", test_fma<e3m2_t, metal_backend_t>, metal, nk_each_fma_e3m2_metal);
    run_kernel_case("nk_each_fma_i8_metal", test_fma<i8_t, metal_backend_t>, metal, nk_each_fma_i8_metal);
    run_kernel_case("nk_each_fma_u8_metal", test_fma<u8_t, metal_backend_t>, metal, nk_each_fma_u8_metal);
    run_kernel_case("nk_each_fma_i16_metal", test_fma<i16_t, metal_backend_t>, metal, nk_each_fma_i16_metal);
    run_kernel_case("nk_each_fma_u16_metal", test_fma<u16_t, metal_backend_t>, metal, nk_each_fma_u16_metal);
    run_kernel_case("nk_each_fma_f32c_metal", test_fma<f32c_t, metal_backend_t>, metal, nk_each_fma_f32c_metal);
    run_kernel_case("nk_each_swiglu_f32_metal", test_swiglu<f32_t, metal_backend_t>, metal, nk_each_swiglu_f32_metal,
                    swiglu_f32_extremes);
    run_kernel_case("nk_each_swiglu_f16_metal", test_swiglu<f16_t, metal_backend_t>, metal, nk_each_swiglu_f16_metal);
    run_kernel_case("nk_each_swiglu_bf16_metal", test_swiglu<bf16_t, metal_backend_t>, metal,
                    nk_each_swiglu_bf16_metal);
    run_kernel_case("nk_each_swiglu_e4m3_metal", test_swiglu<e4m3_t, metal_backend_t>, metal,
                    nk_each_swiglu_e4m3_metal);
    run_kernel_case("nk_each_rmsnorm_f16_metal", test_rmsnorm<f16_t, metal_backend_t>, metal,
                    nk_each_rmsnorm_f16_metal);
    run_kernel_case("nk_each_rmsnorm_bf16_metal", test_rmsnorm<bf16_t, metal_backend_t>, metal,
                    nk_each_rmsnorm_bf16_metal);
    run_kernel_case("nk_each_rmsnorm_e4m3_metal", test_rmsnorm<e4m3_t, metal_backend_t>, metal,
                    nk_each_rmsnorm_e4m3_metal);
    run_kernel_case("nk_each_rmscast_bf16_metal", test_rmsnorm<bf16_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_bf16_metal);
    run_kernel_case("nk_each_rmscast_f16_metal", test_rmsnorm<f16_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_f16_metal);
    run_kernel_case("nk_each_rmscast_e4m3_metal", test_rmsnorm<e4m3_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_e4m3_metal);
    run_kernel_case("nk_each_rmscast_e5m2_metal", test_rmsnorm<e5m2_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_e5m2_metal);
    run_kernel_case("nk_each_rmscast_e2m3_metal", test_rmsnorm<e2m3_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_e2m3_metal);
    run_kernel_case("nk_each_rmscast_e3m2_metal", test_rmsnorm<e3m2_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_e3m2_metal);
    run_kernel_case("nk_each_rmscast_i8_metal", test_rmsnorm<i8_t, metal_backend_t, i32_t>, metal,
                    nk_each_rmscast_i8_metal);
    run_kernel_case("nk_each_rmscast_u8_metal", test_rmsnorm<u8_t, metal_backend_t, u32_t>, metal,
                    nk_each_rmscast_u8_metal);
    run_kernel_case("nk_each_rmscast_nvfp4_metal", test_rmsnorm<nvfp4_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_nvfp4_metal);
    run_kernel_case("nk_each_rmscast_mxfp4_metal", test_rmsnorm<mxfp4_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_mxfp4_metal);
    run_kernel_case("nk_each_rmscast_mxfp6e2m3_metal", test_rmsnorm<mxfp6e2m3_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_mxfp6e2m3_metal);
    run_kernel_case("nk_each_rmscast_mxfp6e3m2_metal", test_rmsnorm<mxfp6e3m2_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_mxfp6e3m2_metal);
    run_kernel_case("nk_each_rmscast_mxfp8e4m3_metal", test_rmsnorm<mxfp8e4m3_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_mxfp8e4m3_metal);
    run_kernel_case("nk_each_rmscast_mxfp8e5m2_metal", test_rmsnorm<mxfp8e5m2_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_mxfp8e5m2_metal);
    run_kernel_case("nk_each_rmscast_mxint8_metal", test_rmsnorm<mxint8_t, metal_backend_t, f32_t>, metal,
                    nk_each_rmscast_mxint8_metal);
#endif // NUMKONG_TARGET_METAL
}

#else  // !NUMKONG_ARCH_METAL_
void run_each_metal_cases() {}
#endif // NUMKONG_ARCH_METAL_

} // namespace ashvardanian::numkong::test
