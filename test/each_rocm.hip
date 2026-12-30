/**
 *  @file test/each_rocm.hip
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Elementwise operation tests on ROCm.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_device.hpp" // `rocm_backend_t`

#if NUMKONG_ARCH_ROCM_
#include "each.hpp" // `test_rmsnorm`
#endif // NUMKONG_ARCH_ROCM_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_ROCM_
void run_each_rocm_cases() {
    auto const rocm = nk_cap_rocm_k;
    run_kernel_case("nk_each_swiglu_f32_rocm", test_swiglu<f32_t, rocm_backend_t>, rocm, nk_each_swiglu_f32_rocm,
                    swiglu_f32_extremes);
    run_kernel_case("nk_each_swiglu_f16_rocm", test_swiglu<f16_t, rocm_backend_t>, rocm, nk_each_swiglu_f16_rocm);
    run_kernel_case("nk_each_swiglu_bf16_rocm", test_swiglu<bf16_t, rocm_backend_t>, rocm, nk_each_swiglu_bf16_rocm);
    run_kernel_case("nk_each_swiglu_e4m3_rocm", test_swiglu<e4m3_t, rocm_backend_t>, rocm, nk_each_swiglu_e4m3_rocm);
    run_kernel_case("nk_each_add_f32_rocm", test_add<f32_t, rocm_backend_t>, rocm, nk_each_add_f32_rocm);
    run_kernel_case("nk_each_add_f16_rocm", test_add<f16_t, rocm_backend_t>, rocm, nk_each_add_f16_rocm);
    run_kernel_case("nk_each_add_bf16_rocm", test_add<bf16_t, rocm_backend_t>, rocm, nk_each_add_bf16_rocm);
    run_kernel_case("nk_each_add_f64_rocm", test_add<f64_t, rocm_backend_t>, rocm, nk_each_add_f64_rocm);
    run_kernel_case("nk_each_add_e4m3_rocm", test_add<e4m3_t, rocm_backend_t>, rocm, nk_each_add_e4m3_rocm);
    run_kernel_case("nk_each_add_e5m2_rocm", test_add<e5m2_t, rocm_backend_t>, rocm, nk_each_add_e5m2_rocm);
    run_kernel_case("nk_each_add_e2m3_rocm", test_add<e2m3_t, rocm_backend_t>, rocm, nk_each_add_e2m3_rocm);
    run_kernel_case("nk_each_add_e3m2_rocm", test_add<e3m2_t, rocm_backend_t>, rocm, nk_each_add_e3m2_rocm);
    run_kernel_case("nk_each_add_i8_rocm", test_add<i8_t, rocm_backend_t>, rocm, nk_each_add_i8_rocm);
    run_kernel_case("nk_each_add_u8_rocm", test_add<u8_t, rocm_backend_t>, rocm, nk_each_add_u8_rocm);
    run_kernel_case("nk_each_add_i16_rocm", test_add<i16_t, rocm_backend_t>, rocm, nk_each_add_i16_rocm);
    run_kernel_case("nk_each_add_u16_rocm", test_add<u16_t, rocm_backend_t>, rocm, nk_each_add_u16_rocm);
    run_kernel_case("nk_each_add_i32_rocm", test_add<i32_t, rocm_backend_t>, rocm, nk_each_add_i32_rocm);
    run_kernel_case("nk_each_add_u32_rocm", test_add<u32_t, rocm_backend_t>, rocm, nk_each_add_u32_rocm);
    run_kernel_case("nk_each_add_i64_rocm", test_add<i64_t, rocm_backend_t>, rocm, nk_each_add_i64_rocm);
    run_kernel_case("nk_each_add_u64_rocm", test_add<u64_t, rocm_backend_t>, rocm, nk_each_add_u64_rocm);
    run_kernel_case("nk_each_add_f32c_rocm", test_add<f32c_t, rocm_backend_t>, rocm, nk_each_add_f32c_rocm);
    run_kernel_case("nk_each_add_f64c_rocm", test_add<f64c_t, rocm_backend_t>, rocm, nk_each_add_f64c_rocm);
    run_kernel_case("nk_each_scale_f64_rocm", test_scale<f64_t, rocm_backend_t>, rocm, nk_each_scale_f64_rocm);
    run_kernel_case("nk_each_scale_f32_rocm", test_scale<f32_t, rocm_backend_t>, rocm, nk_each_scale_f32_rocm);
    run_kernel_case("nk_each_scale_f16_rocm", test_scale<f16_t, rocm_backend_t>, rocm, nk_each_scale_f16_rocm);
    run_kernel_case("nk_each_scale_bf16_rocm", test_scale<bf16_t, rocm_backend_t>, rocm, nk_each_scale_bf16_rocm);
    run_kernel_case("nk_each_scale_e4m3_rocm", test_scale<e4m3_t, rocm_backend_t>, rocm, nk_each_scale_e4m3_rocm);
    run_kernel_case("nk_each_scale_e5m2_rocm", test_scale<e5m2_t, rocm_backend_t>, rocm, nk_each_scale_e5m2_rocm);
    run_kernel_case("nk_each_scale_e2m3_rocm", test_scale<e2m3_t, rocm_backend_t>, rocm, nk_each_scale_e2m3_rocm);
    run_kernel_case("nk_each_scale_e3m2_rocm", test_scale<e3m2_t, rocm_backend_t>, rocm, nk_each_scale_e3m2_rocm);
    run_kernel_case("nk_each_scale_i8_rocm", test_scale<i8_t, rocm_backend_t>, rocm, nk_each_scale_i8_rocm);
    run_kernel_case("nk_each_scale_u8_rocm", test_scale<u8_t, rocm_backend_t>, rocm, nk_each_scale_u8_rocm);
    run_kernel_case("nk_each_scale_i16_rocm", test_scale<i16_t, rocm_backend_t>, rocm, nk_each_scale_i16_rocm);
    run_kernel_case("nk_each_scale_u16_rocm", test_scale<u16_t, rocm_backend_t>, rocm, nk_each_scale_u16_rocm);
    run_kernel_case("nk_each_scale_i32_rocm", test_scale<i32_t, rocm_backend_t>, rocm, nk_each_scale_i32_rocm);
    run_kernel_case("nk_each_scale_u32_rocm", test_scale<u32_t, rocm_backend_t>, rocm, nk_each_scale_u32_rocm);
    run_kernel_case("nk_each_scale_i64_rocm", test_scale<i64_t, rocm_backend_t>, rocm, nk_each_scale_i64_rocm);
    run_kernel_case("nk_each_scale_u64_rocm", test_scale<u64_t, rocm_backend_t>, rocm, nk_each_scale_u64_rocm);
    run_kernel_case("nk_each_scale_f32c_rocm", test_scale<f32c_t, rocm_backend_t>, rocm, nk_each_scale_f32c_rocm);
    run_kernel_case("nk_each_scale_f64c_rocm", test_scale<f64c_t, rocm_backend_t>, rocm, nk_each_scale_f64c_rocm);
    run_kernel_case("nk_each_blend_f64_rocm", test_blend<f64_t, rocm_backend_t>, rocm, nk_each_blend_f64_rocm);
    run_kernel_case("nk_each_blend_f32_rocm", test_blend<f32_t, rocm_backend_t>, rocm, nk_each_blend_f32_rocm);
    run_kernel_case("nk_each_blend_f16_rocm", test_blend<f16_t, rocm_backend_t>, rocm, nk_each_blend_f16_rocm);
    run_kernel_case("nk_each_blend_bf16_rocm", test_blend<bf16_t, rocm_backend_t>, rocm, nk_each_blend_bf16_rocm);
    run_kernel_case("nk_each_blend_e4m3_rocm", test_blend<e4m3_t, rocm_backend_t>, rocm, nk_each_blend_e4m3_rocm);
    run_kernel_case("nk_each_blend_e5m2_rocm", test_blend<e5m2_t, rocm_backend_t>, rocm, nk_each_blend_e5m2_rocm);
    run_kernel_case("nk_each_blend_e2m3_rocm", test_blend<e2m3_t, rocm_backend_t>, rocm, nk_each_blend_e2m3_rocm);
    run_kernel_case("nk_each_blend_e3m2_rocm", test_blend<e3m2_t, rocm_backend_t>, rocm, nk_each_blend_e3m2_rocm);
    run_kernel_case("nk_each_blend_i8_rocm", test_blend<i8_t, rocm_backend_t>, rocm, nk_each_blend_i8_rocm);
    run_kernel_case("nk_each_blend_u8_rocm", test_blend<u8_t, rocm_backend_t>, rocm, nk_each_blend_u8_rocm);
    run_kernel_case("nk_each_blend_i16_rocm", test_blend<i16_t, rocm_backend_t>, rocm, nk_each_blend_i16_rocm);
    run_kernel_case("nk_each_blend_u16_rocm", test_blend<u16_t, rocm_backend_t>, rocm, nk_each_blend_u16_rocm);
    run_kernel_case("nk_each_blend_i32_rocm", test_blend<i32_t, rocm_backend_t>, rocm, nk_each_blend_i32_rocm);
    run_kernel_case("nk_each_blend_u32_rocm", test_blend<u32_t, rocm_backend_t>, rocm, nk_each_blend_u32_rocm);
    run_kernel_case("nk_each_blend_i64_rocm", test_blend<i64_t, rocm_backend_t>, rocm, nk_each_blend_i64_rocm);
    run_kernel_case("nk_each_blend_u64_rocm", test_blend<u64_t, rocm_backend_t>, rocm, nk_each_blend_u64_rocm);
    run_kernel_case("nk_each_blend_f32c_rocm", test_blend<f32c_t, rocm_backend_t>, rocm, nk_each_blend_f32c_rocm);
    run_kernel_case("nk_each_blend_f64c_rocm", test_blend<f64c_t, rocm_backend_t>, rocm, nk_each_blend_f64c_rocm);
    run_kernel_case("nk_each_fma_f64_rocm", test_fma<f64_t, rocm_backend_t>, rocm, nk_each_fma_f64_rocm);
    run_kernel_case("nk_each_fma_f32_rocm", test_fma<f32_t, rocm_backend_t>, rocm, nk_each_fma_f32_rocm);
    run_kernel_case("nk_each_fma_f16_rocm", test_fma<f16_t, rocm_backend_t>, rocm, nk_each_fma_f16_rocm);
    run_kernel_case("nk_each_fma_bf16_rocm", test_fma<bf16_t, rocm_backend_t>, rocm, nk_each_fma_bf16_rocm);
    run_kernel_case("nk_each_fma_e4m3_rocm", test_fma<e4m3_t, rocm_backend_t>, rocm, nk_each_fma_e4m3_rocm);
    run_kernel_case("nk_each_fma_e5m2_rocm", test_fma<e5m2_t, rocm_backend_t>, rocm, nk_each_fma_e5m2_rocm);
    run_kernel_case("nk_each_fma_e2m3_rocm", test_fma<e2m3_t, rocm_backend_t>, rocm, nk_each_fma_e2m3_rocm);
    run_kernel_case("nk_each_fma_e3m2_rocm", test_fma<e3m2_t, rocm_backend_t>, rocm, nk_each_fma_e3m2_rocm);
    run_kernel_case("nk_each_fma_i8_rocm", test_fma<i8_t, rocm_backend_t>, rocm, nk_each_fma_i8_rocm);
    run_kernel_case("nk_each_fma_u8_rocm", test_fma<u8_t, rocm_backend_t>, rocm, nk_each_fma_u8_rocm);
    run_kernel_case("nk_each_fma_i16_rocm", test_fma<i16_t, rocm_backend_t>, rocm, nk_each_fma_i16_rocm);
    run_kernel_case("nk_each_fma_u16_rocm", test_fma<u16_t, rocm_backend_t>, rocm, nk_each_fma_u16_rocm);
    run_kernel_case("nk_each_fma_i32_rocm", test_fma<i32_t, rocm_backend_t>, rocm, nk_each_fma_i32_rocm);
    run_kernel_case("nk_each_fma_u32_rocm", test_fma<u32_t, rocm_backend_t>, rocm, nk_each_fma_u32_rocm);
    run_kernel_case("nk_each_fma_i64_rocm", test_fma<i64_t, rocm_backend_t>, rocm, nk_each_fma_i64_rocm);
    run_kernel_case("nk_each_fma_u64_rocm", test_fma<u64_t, rocm_backend_t>, rocm, nk_each_fma_u64_rocm);
    run_kernel_case("nk_each_fma_f32c_rocm", test_fma<f32c_t, rocm_backend_t>, rocm, nk_each_fma_f32c_rocm);
    run_kernel_case("nk_each_fma_f64c_rocm", test_fma<f64c_t, rocm_backend_t>, rocm, nk_each_fma_f64c_rocm);
    run_kernel_case("nk_each_rmsnorm_f32_rocm", test_rmsnorm<f32_t, rocm_backend_t>, rocm, nk_each_rmsnorm_f32_rocm);
    run_kernel_case("nk_each_rmsnorm_f16_rocm", test_rmsnorm<f16_t, rocm_backend_t>, rocm, nk_each_rmsnorm_f16_rocm);
    run_kernel_case("nk_each_rmsnorm_bf16_rocm", test_rmsnorm<bf16_t, rocm_backend_t>, rocm, nk_each_rmsnorm_bf16_rocm);
    run_kernel_case("nk_each_rmsnorm_e4m3_rocm", test_rmsnorm<e4m3_t, rocm_backend_t>, rocm, nk_each_rmsnorm_e4m3_rocm);
    run_kernel_case("nk_each_rmscast_bf16_rocm", test_rmsnorm<bf16_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_bf16_rocm);
    run_kernel_case("nk_each_rmscast_f16_rocm", test_rmsnorm<f16_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_f16_rocm);
    run_kernel_case("nk_each_rmscast_e4m3_rocm", test_rmsnorm<e4m3_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_e4m3_rocm);
    run_kernel_case("nk_each_rmscast_e5m2_rocm", test_rmsnorm<e5m2_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_e5m2_rocm);
    run_kernel_case("nk_each_rmscast_e2m3_rocm", test_rmsnorm<e2m3_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_e2m3_rocm);
    run_kernel_case("nk_each_rmscast_e3m2_rocm", test_rmsnorm<e3m2_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_e3m2_rocm);
    run_kernel_case("nk_each_rmscast_f32_rocm", test_rmsnorm<f32_t, rocm_backend_t, f64_t>, rocm,
                    nk_each_rmscast_f32_rocm);
    run_kernel_case("nk_each_rmscast_i8_rocm", test_rmsnorm<i8_t, rocm_backend_t, i32_t>, rocm,
                    nk_each_rmscast_i8_rocm);
    run_kernel_case("nk_each_rmscast_u8_rocm", test_rmsnorm<u8_t, rocm_backend_t, u32_t>, rocm,
                    nk_each_rmscast_u8_rocm);
    run_kernel_case("nk_each_rmscast_nvfp4_rocm", test_rmsnorm<nvfp4_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_nvfp4_rocm);
    run_kernel_case("nk_each_rmscast_mxfp4_rocm", test_rmsnorm<mxfp4_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_mxfp4_rocm);
    run_kernel_case("nk_each_rmscast_mxfp6e2m3_rocm", test_rmsnorm<mxfp6e2m3_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_mxfp6e2m3_rocm);
    run_kernel_case("nk_each_rmscast_mxfp6e3m2_rocm", test_rmsnorm<mxfp6e3m2_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_mxfp6e3m2_rocm);
    run_kernel_case("nk_each_rmscast_mxfp8e4m3_rocm", test_rmsnorm<mxfp8e4m3_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_mxfp8e4m3_rocm);
    run_kernel_case("nk_each_rmscast_mxfp8e5m2_rocm", test_rmsnorm<mxfp8e5m2_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_mxfp8e5m2_rocm);
    run_kernel_case("nk_each_rmscast_mxint8_rocm", test_rmsnorm<mxint8_t, rocm_backend_t, f32_t>, rocm,
                    nk_each_rmscast_mxint8_rocm);
}

#else  // !NUMKONG_ARCH_ROCM_
void run_each_rocm_cases() {}
#endif // NUMKONG_ARCH_ROCM_

} // namespace ashvardanian::numkong::test
