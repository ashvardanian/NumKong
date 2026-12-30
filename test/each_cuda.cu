/**
 *  @file test/each_cuda.cu
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Elementwise operation tests on CUDA.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_device.hpp" // `cuda_backend_t`

#if NUMKONG_ARCH_CUDA_
#include "each.hpp" // `test_scale`
#endif // NUMKONG_ARCH_CUDA_

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_
void run_each_cuda_cases() {
#if NUMKONG_TARGET_CUDA
    auto const cuda = nk_cap_cuda_k;
    run_kernel_case("nk_each_swiglu_f32_cuda", test_swiglu<f32_t, cuda_backend_t>, cuda, nk_each_swiglu_f32_cuda,
                    swiglu_f32_extremes);
    run_kernel_case("nk_each_swiglu_f16_cuda", test_swiglu<f16_t, cuda_backend_t>, cuda, nk_each_swiglu_f16_cuda);
    run_kernel_case("nk_each_swiglu_bf16_cuda", test_swiglu<bf16_t, cuda_backend_t>, cuda, nk_each_swiglu_bf16_cuda);
    run_kernel_case("nk_each_swiglu_e4m3_cuda", test_swiglu<e4m3_t, cuda_backend_t>, cuda, nk_each_swiglu_e4m3_cuda);
    run_kernel_case("nk_each_add_f32_cuda", test_add<f32_t, cuda_backend_t>, cuda, nk_each_add_f32_cuda);
    run_kernel_case("nk_each_add_f16_cuda", test_add<f16_t, cuda_backend_t>, cuda, nk_each_add_f16_cuda);
    run_kernel_case("nk_each_add_bf16_cuda", test_add<bf16_t, cuda_backend_t>, cuda, nk_each_add_bf16_cuda);
    run_kernel_case("nk_each_add_f64_cuda", test_add<f64_t, cuda_backend_t>, cuda, nk_each_add_f64_cuda);
    run_kernel_case("nk_each_add_e4m3_cuda", test_add<e4m3_t, cuda_backend_t>, cuda, nk_each_add_e4m3_cuda);
    run_kernel_case("nk_each_add_e5m2_cuda", test_add<e5m2_t, cuda_backend_t>, cuda, nk_each_add_e5m2_cuda);
    run_kernel_case("nk_each_add_e2m3_cuda", test_add<e2m3_t, cuda_backend_t>, cuda, nk_each_add_e2m3_cuda);
    run_kernel_case("nk_each_add_e3m2_cuda", test_add<e3m2_t, cuda_backend_t>, cuda, nk_each_add_e3m2_cuda);
    run_kernel_case("nk_each_add_i8_cuda", test_add<i8_t, cuda_backend_t>, cuda, nk_each_add_i8_cuda);
    run_kernel_case("nk_each_add_u8_cuda", test_add<u8_t, cuda_backend_t>, cuda, nk_each_add_u8_cuda);
    run_kernel_case("nk_each_add_i16_cuda", test_add<i16_t, cuda_backend_t>, cuda, nk_each_add_i16_cuda);
    run_kernel_case("nk_each_add_u16_cuda", test_add<u16_t, cuda_backend_t>, cuda, nk_each_add_u16_cuda);
    run_kernel_case("nk_each_add_i32_cuda", test_add<i32_t, cuda_backend_t>, cuda, nk_each_add_i32_cuda);
    run_kernel_case("nk_each_add_u32_cuda", test_add<u32_t, cuda_backend_t>, cuda, nk_each_add_u32_cuda);
    run_kernel_case("nk_each_add_i64_cuda", test_add<i64_t, cuda_backend_t>, cuda, nk_each_add_i64_cuda);
    run_kernel_case("nk_each_add_u64_cuda", test_add<u64_t, cuda_backend_t>, cuda, nk_each_add_u64_cuda);
    run_kernel_case("nk_each_add_f32c_cuda", test_add<f32c_t, cuda_backend_t>, cuda, nk_each_add_f32c_cuda);
    run_kernel_case("nk_each_add_f64c_cuda", test_add<f64c_t, cuda_backend_t>, cuda, nk_each_add_f64c_cuda);
    run_kernel_case("nk_each_scale_f64_cuda", test_scale<f64_t, cuda_backend_t>, cuda, nk_each_scale_f64_cuda);
    run_kernel_case("nk_each_scale_f32_cuda", test_scale<f32_t, cuda_backend_t>, cuda, nk_each_scale_f32_cuda);
    run_kernel_case("nk_each_scale_f16_cuda", test_scale<f16_t, cuda_backend_t>, cuda, nk_each_scale_f16_cuda);
    run_kernel_case("nk_each_scale_bf16_cuda", test_scale<bf16_t, cuda_backend_t>, cuda, nk_each_scale_bf16_cuda);
    run_kernel_case("nk_each_scale_e4m3_cuda", test_scale<e4m3_t, cuda_backend_t>, cuda, nk_each_scale_e4m3_cuda);
    run_kernel_case("nk_each_scale_e5m2_cuda", test_scale<e5m2_t, cuda_backend_t>, cuda, nk_each_scale_e5m2_cuda);
    run_kernel_case("nk_each_scale_e2m3_cuda", test_scale<e2m3_t, cuda_backend_t>, cuda, nk_each_scale_e2m3_cuda);
    run_kernel_case("nk_each_scale_e3m2_cuda", test_scale<e3m2_t, cuda_backend_t>, cuda, nk_each_scale_e3m2_cuda);
    run_kernel_case("nk_each_scale_i8_cuda", test_scale<i8_t, cuda_backend_t>, cuda, nk_each_scale_i8_cuda);
    run_kernel_case("nk_each_scale_u8_cuda", test_scale<u8_t, cuda_backend_t>, cuda, nk_each_scale_u8_cuda);
    run_kernel_case("nk_each_scale_i16_cuda", test_scale<i16_t, cuda_backend_t>, cuda, nk_each_scale_i16_cuda);
    run_kernel_case("nk_each_scale_u16_cuda", test_scale<u16_t, cuda_backend_t>, cuda, nk_each_scale_u16_cuda);
    run_kernel_case("nk_each_scale_i32_cuda", test_scale<i32_t, cuda_backend_t>, cuda, nk_each_scale_i32_cuda);
    run_kernel_case("nk_each_scale_u32_cuda", test_scale<u32_t, cuda_backend_t>, cuda, nk_each_scale_u32_cuda);
    run_kernel_case("nk_each_scale_i64_cuda", test_scale<i64_t, cuda_backend_t>, cuda, nk_each_scale_i64_cuda);
    run_kernel_case("nk_each_scale_u64_cuda", test_scale<u64_t, cuda_backend_t>, cuda, nk_each_scale_u64_cuda);
    run_kernel_case("nk_each_scale_f32c_cuda", test_scale<f32c_t, cuda_backend_t>, cuda, nk_each_scale_f32c_cuda);
    run_kernel_case("nk_each_scale_f64c_cuda", test_scale<f64c_t, cuda_backend_t>, cuda, nk_each_scale_f64c_cuda);
    run_kernel_case("nk_each_blend_f64_cuda", test_blend<f64_t, cuda_backend_t>, cuda, nk_each_blend_f64_cuda);
    run_kernel_case("nk_each_blend_f32_cuda", test_blend<f32_t, cuda_backend_t>, cuda, nk_each_blend_f32_cuda);
    run_kernel_case("nk_each_blend_f16_cuda", test_blend<f16_t, cuda_backend_t>, cuda, nk_each_blend_f16_cuda);
    run_kernel_case("nk_each_blend_bf16_cuda", test_blend<bf16_t, cuda_backend_t>, cuda, nk_each_blend_bf16_cuda);
    run_kernel_case("nk_each_blend_e4m3_cuda", test_blend<e4m3_t, cuda_backend_t>, cuda, nk_each_blend_e4m3_cuda);
    run_kernel_case("nk_each_blend_e5m2_cuda", test_blend<e5m2_t, cuda_backend_t>, cuda, nk_each_blend_e5m2_cuda);
    run_kernel_case("nk_each_blend_e2m3_cuda", test_blend<e2m3_t, cuda_backend_t>, cuda, nk_each_blend_e2m3_cuda);
    run_kernel_case("nk_each_blend_e3m2_cuda", test_blend<e3m2_t, cuda_backend_t>, cuda, nk_each_blend_e3m2_cuda);
    run_kernel_case("nk_each_blend_i8_cuda", test_blend<i8_t, cuda_backend_t>, cuda, nk_each_blend_i8_cuda);
    run_kernel_case("nk_each_blend_u8_cuda", test_blend<u8_t, cuda_backend_t>, cuda, nk_each_blend_u8_cuda);
    run_kernel_case("nk_each_blend_i16_cuda", test_blend<i16_t, cuda_backend_t>, cuda, nk_each_blend_i16_cuda);
    run_kernel_case("nk_each_blend_u16_cuda", test_blend<u16_t, cuda_backend_t>, cuda, nk_each_blend_u16_cuda);
    run_kernel_case("nk_each_blend_i32_cuda", test_blend<i32_t, cuda_backend_t>, cuda, nk_each_blend_i32_cuda);
    run_kernel_case("nk_each_blend_u32_cuda", test_blend<u32_t, cuda_backend_t>, cuda, nk_each_blend_u32_cuda);
    run_kernel_case("nk_each_blend_i64_cuda", test_blend<i64_t, cuda_backend_t>, cuda, nk_each_blend_i64_cuda);
    run_kernel_case("nk_each_blend_u64_cuda", test_blend<u64_t, cuda_backend_t>, cuda, nk_each_blend_u64_cuda);
    run_kernel_case("nk_each_blend_f32c_cuda", test_blend<f32c_t, cuda_backend_t>, cuda, nk_each_blend_f32c_cuda);
    run_kernel_case("nk_each_blend_f64c_cuda", test_blend<f64c_t, cuda_backend_t>, cuda, nk_each_blend_f64c_cuda);
    run_kernel_case("nk_each_fma_f64_cuda", test_fma<f64_t, cuda_backend_t>, cuda, nk_each_fma_f64_cuda);
    run_kernel_case("nk_each_fma_f32_cuda", test_fma<f32_t, cuda_backend_t>, cuda, nk_each_fma_f32_cuda);
    run_kernel_case("nk_each_fma_f16_cuda", test_fma<f16_t, cuda_backend_t>, cuda, nk_each_fma_f16_cuda);
    run_kernel_case("nk_each_fma_bf16_cuda", test_fma<bf16_t, cuda_backend_t>, cuda, nk_each_fma_bf16_cuda);
    run_kernel_case("nk_each_fma_e4m3_cuda", test_fma<e4m3_t, cuda_backend_t>, cuda, nk_each_fma_e4m3_cuda);
    run_kernel_case("nk_each_fma_e5m2_cuda", test_fma<e5m2_t, cuda_backend_t>, cuda, nk_each_fma_e5m2_cuda);
    run_kernel_case("nk_each_fma_e2m3_cuda", test_fma<e2m3_t, cuda_backend_t>, cuda, nk_each_fma_e2m3_cuda);
    run_kernel_case("nk_each_fma_e3m2_cuda", test_fma<e3m2_t, cuda_backend_t>, cuda, nk_each_fma_e3m2_cuda);
    run_kernel_case("nk_each_fma_i8_cuda", test_fma<i8_t, cuda_backend_t>, cuda, nk_each_fma_i8_cuda);
    run_kernel_case("nk_each_fma_u8_cuda", test_fma<u8_t, cuda_backend_t>, cuda, nk_each_fma_u8_cuda);
    run_kernel_case("nk_each_fma_i16_cuda", test_fma<i16_t, cuda_backend_t>, cuda, nk_each_fma_i16_cuda);
    run_kernel_case("nk_each_fma_u16_cuda", test_fma<u16_t, cuda_backend_t>, cuda, nk_each_fma_u16_cuda);
    run_kernel_case("nk_each_fma_i32_cuda", test_fma<i32_t, cuda_backend_t>, cuda, nk_each_fma_i32_cuda);
    run_kernel_case("nk_each_fma_u32_cuda", test_fma<u32_t, cuda_backend_t>, cuda, nk_each_fma_u32_cuda);
    run_kernel_case("nk_each_fma_i64_cuda", test_fma<i64_t, cuda_backend_t>, cuda, nk_each_fma_i64_cuda);
    run_kernel_case("nk_each_fma_u64_cuda", test_fma<u64_t, cuda_backend_t>, cuda, nk_each_fma_u64_cuda);
    run_kernel_case("nk_each_fma_f32c_cuda", test_fma<f32c_t, cuda_backend_t>, cuda, nk_each_fma_f32c_cuda);
    run_kernel_case("nk_each_fma_f64c_cuda", test_fma<f64c_t, cuda_backend_t>, cuda, nk_each_fma_f64c_cuda);
    run_kernel_case("nk_each_rmsnorm_f32_cuda", test_rmsnorm<f32_t, cuda_backend_t>, cuda, nk_each_rmsnorm_f32_cuda);
    run_kernel_case("nk_each_rmsnorm_f16_cuda", test_rmsnorm<f16_t, cuda_backend_t>, cuda, nk_each_rmsnorm_f16_cuda);
    run_kernel_case("nk_each_rmsnorm_bf16_cuda", test_rmsnorm<bf16_t, cuda_backend_t>, cuda, nk_each_rmsnorm_bf16_cuda);
    run_kernel_case("nk_each_rmsnorm_e4m3_cuda", test_rmsnorm<e4m3_t, cuda_backend_t>, cuda, nk_each_rmsnorm_e4m3_cuda);
    run_kernel_case("nk_each_rmscast_bf16_cuda", test_rmsnorm<bf16_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_bf16_cuda);
    run_kernel_case("nk_each_rmscast_f16_cuda", test_rmsnorm<f16_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_f16_cuda);
    run_kernel_case("nk_each_rmscast_e4m3_cuda", test_rmsnorm<e4m3_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_e4m3_cuda);
    run_kernel_case("nk_each_rmscast_e5m2_cuda", test_rmsnorm<e5m2_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_e5m2_cuda);
    run_kernel_case("nk_each_rmscast_e2m3_cuda", test_rmsnorm<e2m3_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_e2m3_cuda);
    run_kernel_case("nk_each_rmscast_e3m2_cuda", test_rmsnorm<e3m2_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_e3m2_cuda);
    run_kernel_case("nk_each_rmscast_f32_cuda", test_rmsnorm<f32_t, cuda_backend_t, f64_t>, cuda,
                    nk_each_rmscast_f32_cuda);
    run_kernel_case("nk_each_rmscast_i8_cuda", test_rmsnorm<i8_t, cuda_backend_t, i32_t>, cuda,
                    nk_each_rmscast_i8_cuda);
    run_kernel_case("nk_each_rmscast_u8_cuda", test_rmsnorm<u8_t, cuda_backend_t, u32_t>, cuda,
                    nk_each_rmscast_u8_cuda);
    run_kernel_case("nk_each_rmscast_nvfp4_cuda", test_rmsnorm<nvfp4_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_nvfp4_cuda);
    run_kernel_case("nk_each_rmscast_mxfp4_cuda", test_rmsnorm<mxfp4_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_mxfp4_cuda);
    run_kernel_case("nk_each_rmscast_mxfp6e2m3_cuda", test_rmsnorm<mxfp6e2m3_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_mxfp6e2m3_cuda);
    run_kernel_case("nk_each_rmscast_mxfp6e3m2_cuda", test_rmsnorm<mxfp6e3m2_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_mxfp6e3m2_cuda);
    run_kernel_case("nk_each_rmscast_mxfp8e4m3_cuda", test_rmsnorm<mxfp8e4m3_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_mxfp8e4m3_cuda);
    run_kernel_case("nk_each_rmscast_mxfp8e5m2_cuda", test_rmsnorm<mxfp8e5m2_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_mxfp8e5m2_cuda);
    run_kernel_case("nk_each_rmscast_mxint8_cuda", test_rmsnorm<mxint8_t, cuda_backend_t, f32_t>, cuda,
                    nk_each_rmscast_mxint8_cuda);
#endif // NUMKONG_TARGET_CUDA
#if NUMKONG_TARGET_AMPERE
    auto const ampere = nk_cap_ampere_k;
    run_kernel_case("nk_each_add_bf16_ampere", test_add<bf16_t, cuda_backend_t>, ampere, nk_each_add_bf16_ampere);
    run_kernel_case("nk_each_scale_bf16_ampere", test_scale<bf16_t, cuda_backend_t>, ampere, nk_each_scale_bf16_ampere);
    run_kernel_case("nk_each_blend_bf16_ampere", test_blend<bf16_t, cuda_backend_t>, ampere, nk_each_blend_bf16_ampere);
    run_kernel_case("nk_each_fma_bf16_ampere", test_fma<bf16_t, cuda_backend_t>, ampere, nk_each_fma_bf16_ampere);
    run_kernel_case("nk_each_swiglu_bf16_ampere", test_swiglu<bf16_t, cuda_backend_t>, ampere,
                    nk_each_swiglu_bf16_ampere);
    run_kernel_case("nk_each_rmsnorm_bf16_ampere", test_rmsnorm<bf16_t, cuda_backend_t>, ampere,
                    nk_each_rmsnorm_bf16_ampere);
    run_kernel_case("nk_each_rmscast_bf16_ampere", test_rmsnorm<bf16_t, cuda_backend_t, f32_t>, ampere,
                    nk_each_rmscast_bf16_ampere);
#endif // NUMKONG_TARGET_AMPERE
#if NUMKONG_TARGET_ADA
    auto const ada = nk_cap_ada_k;
    run_kernel_case("nk_each_add_e4m3_ada", test_add<e4m3_t, cuda_backend_t>, ada, nk_each_add_e4m3_ada);
    run_kernel_case("nk_each_scale_e4m3_ada", test_scale<e4m3_t, cuda_backend_t>, ada, nk_each_scale_e4m3_ada);
    run_kernel_case("nk_each_blend_e4m3_ada", test_blend<e4m3_t, cuda_backend_t>, ada, nk_each_blend_e4m3_ada);
    run_kernel_case("nk_each_fma_e4m3_ada", test_fma<e4m3_t, cuda_backend_t>, ada, nk_each_fma_e4m3_ada);
    run_kernel_case("nk_each_add_e5m2_ada", test_add<e5m2_t, cuda_backend_t>, ada, nk_each_add_e5m2_ada);
    run_kernel_case("nk_each_scale_e5m2_ada", test_scale<e5m2_t, cuda_backend_t>, ada, nk_each_scale_e5m2_ada);
    run_kernel_case("nk_each_blend_e5m2_ada", test_blend<e5m2_t, cuda_backend_t>, ada, nk_each_blend_e5m2_ada);
    run_kernel_case("nk_each_fma_e5m2_ada", test_fma<e5m2_t, cuda_backend_t>, ada, nk_each_fma_e5m2_ada);
    run_kernel_case("nk_each_swiglu_e4m3_ada", test_swiglu<e4m3_t, cuda_backend_t>, ada, nk_each_swiglu_e4m3_ada);
    run_kernel_case("nk_each_rmsnorm_e4m3_ada", test_rmsnorm<e4m3_t, cuda_backend_t>, ada, nk_each_rmsnorm_e4m3_ada);
    run_kernel_case("nk_each_rmscast_e4m3_ada", test_rmsnorm<e4m3_t, cuda_backend_t, f32_t>, ada,
                    nk_each_rmscast_e4m3_ada);
    run_kernel_case("nk_each_rmscast_e5m2_ada", test_rmsnorm<e5m2_t, cuda_backend_t, f32_t>, ada,
                    nk_each_rmscast_e5m2_ada);
#endif // NUMKONG_TARGET_ADA
}

#else  // !NUMKONG_ARCH_CUDA_
void run_each_cuda_cases() {}
#endif // NUMKONG_ARCH_CUDA_

} // namespace ashvardanian::numkong::test
