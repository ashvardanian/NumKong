/**
 *  @file test/cross_loongarch64.cpp
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief Batch operation tests - LoongArch LASX ISA family.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"
#include "cross.hpp"

namespace ashvardanian::numkong::test {

void run_cross_loongarch64_cases() {
#if NUMKONG_TARGET_LOONGSONASX
    auto const loongsonasx = nk_cap_loongsonasx_k;
    run_kernel_case("nk_dots_packed_f64_loongsonasx", test_dots_packed<f64_t>, loongsonasx,
                    nk_dots_pack_size_f64_loongsonasx, nk_dots_pack_f64_loongsonasx,
                    with_workspace(nk_dots_packed_f64_loongsonasx, nk_dots_packed_workspace_f64_loongsonasx));
    run_kernel_case("nk_dots_pack_f64_loongsonasx", test_dots_pack_layout<f64_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_f64_loongsonasx, nk_dots_packed_shape_f64_loongsonasx,
                    nk_dots_pack_f64_loongsonasx);
    run_kernel_case("nk_dots_packed_f32_loongsonasx", test_dots_packed<f32_t>, loongsonasx,
                    nk_dots_pack_size_f32_loongsonasx, nk_dots_pack_f32_loongsonasx,
                    with_workspace(nk_dots_packed_f32_loongsonasx, nk_dots_packed_workspace_f32_loongsonasx),
                    nk_dots_pack_transposed_f32_loongsonasx, nk_dots_packed_shape_f32_loongsonasx,
                    nk_angulars_packed_f32_loongsonasx);
    run_kernel_case("nk_dots_pack_f32_loongsonasx", test_dots_pack_layout<f32_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_f32_loongsonasx, nk_dots_packed_shape_f32_loongsonasx,
                    nk_dots_pack_f32_loongsonasx);
    run_kernel_case("nk_dots_packed_bf16_loongsonasx", test_dots_packed<bf16_t>, loongsonasx,
                    nk_dots_pack_size_bf16_loongsonasx, nk_dots_pack_bf16_loongsonasx,
                    with_workspace(nk_dots_packed_bf16_loongsonasx, nk_dots_packed_workspace_bf16_loongsonasx),
                    nk_dots_pack_transposed_bf16_loongsonasx, nk_dots_packed_shape_bf16_loongsonasx,
                    nk_angulars_packed_bf16_loongsonasx);
    run_kernel_case("nk_dots_pack_bf16_loongsonasx", test_dots_pack_layout<bf16_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_bf16_loongsonasx, nk_dots_packed_shape_bf16_loongsonasx,
                    nk_dots_pack_bf16_loongsonasx);
    run_kernel_case("nk_dots_packed_f16_loongsonasx", test_dots_packed<f16_t>, loongsonasx,
                    nk_dots_pack_size_f16_loongsonasx, nk_dots_pack_f16_loongsonasx,
                    with_workspace(nk_dots_packed_f16_loongsonasx, nk_dots_packed_workspace_f16_loongsonasx),
                    nk_dots_pack_transposed_f16_loongsonasx, nk_dots_packed_shape_f16_loongsonasx,
                    nk_angulars_packed_f16_loongsonasx);
    run_kernel_case("nk_dots_pack_f16_loongsonasx", test_dots_pack_layout<f16_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_f16_loongsonasx, nk_dots_packed_shape_f16_loongsonasx,
                    nk_dots_pack_f16_loongsonasx);
    run_kernel_case("nk_dots_packed_i8_loongsonasx", test_dots_packed<i8_t>, loongsonasx,
                    nk_dots_pack_size_i8_loongsonasx, nk_dots_pack_i8_loongsonasx,
                    with_workspace(nk_dots_packed_i8_loongsonasx, nk_dots_packed_workspace_i8_loongsonasx));
    run_kernel_case("nk_dots_pack_i8_loongsonasx", test_dots_pack_layout<i8_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_i8_loongsonasx, nk_dots_packed_shape_i8_loongsonasx, nk_dots_pack_i8_loongsonasx);
    run_kernel_case("nk_dots_packed_u8_loongsonasx", test_dots_packed<u8_t>, loongsonasx,
                    nk_dots_pack_size_u8_loongsonasx, nk_dots_pack_u8_loongsonasx,
                    with_workspace(nk_dots_packed_u8_loongsonasx, nk_dots_packed_workspace_u8_loongsonasx));
    run_kernel_case("nk_dots_packed_e2m1_loongsonasx", test_dots_packed<e2m1x2_t>, loongsonasx,
                    nk_dots_pack_size_e2m1_loongsonasx, nk_dots_pack_e2m1_loongsonasx,
                    with_workspace(nk_dots_packed_e2m1_loongsonasx, nk_dots_packed_workspace_e2m1_loongsonasx));
    run_kernel_case("nk_dots_packed_e2m3_loongsonasx", test_dots_packed<e2m3_t>, loongsonasx,
                    nk_dots_pack_size_e2m3_loongsonasx, nk_dots_pack_e2m3_loongsonasx,
                    with_workspace(nk_dots_packed_e2m3_loongsonasx, nk_dots_packed_workspace_e2m3_loongsonasx));
    run_kernel_case("nk_dots_packed_e3m2_loongsonasx", test_dots_packed<e3m2_t>, loongsonasx,
                    nk_dots_pack_size_e3m2_loongsonasx, nk_dots_pack_e3m2_loongsonasx,
                    with_workspace(nk_dots_packed_e3m2_loongsonasx, nk_dots_packed_workspace_e3m2_loongsonasx));
    run_kernel_case("nk_dots_packed_e4m3_loongsonasx", test_dots_packed<e4m3_t>, loongsonasx,
                    nk_dots_pack_size_e4m3_loongsonasx, nk_dots_pack_e4m3_loongsonasx,
                    with_workspace(nk_dots_packed_e4m3_loongsonasx, nk_dots_packed_workspace_e4m3_loongsonasx));
    run_kernel_case("nk_dots_packed_e5m2_loongsonasx", test_dots_packed<e5m2_t>, loongsonasx,
                    nk_dots_pack_size_e5m2_loongsonasx, nk_dots_pack_e5m2_loongsonasx,
                    with_workspace(nk_dots_packed_e5m2_loongsonasx, nk_dots_packed_workspace_e5m2_loongsonasx));
    run_kernel_case(
        "nk_dots_packed_mxfp6e2m3_loongsonasx", test_dots_packed<mxfp6e2m3_t>, loongsonasx,
        nk_dots_pack_size_mxfp6e2m3_loongsonasx, nk_dots_pack_mxfp6e2m3_loongsonasx,
        with_workspace(nk_dots_packed_mxfp6e2m3_loongsonasx, nk_dots_packed_workspace_mxfp6e2m3_loongsonasx));
    run_kernel_case(
        "nk_dots_packed_mxfp6e3m2_loongsonasx", test_dots_packed<mxfp6e3m2_t>, loongsonasx,
        nk_dots_pack_size_mxfp6e3m2_loongsonasx, nk_dots_pack_mxfp6e3m2_loongsonasx,
        with_workspace(nk_dots_packed_mxfp6e3m2_loongsonasx, nk_dots_packed_workspace_mxfp6e3m2_loongsonasx));
    run_kernel_case(
        "nk_dots_packed_mxfp8e4m3_loongsonasx", test_dots_packed<mxfp8e4m3_t>, loongsonasx,
        nk_dots_pack_size_mxfp8e4m3_loongsonasx, nk_dots_pack_mxfp8e4m3_loongsonasx,
        with_workspace(nk_dots_packed_mxfp8e4m3_loongsonasx, nk_dots_packed_workspace_mxfp8e4m3_loongsonasx));
    run_kernel_case(
        "nk_dots_packed_mxfp8e5m2_loongsonasx", test_dots_packed<mxfp8e5m2_t>, loongsonasx,
        nk_dots_pack_size_mxfp8e5m2_loongsonasx, nk_dots_pack_mxfp8e5m2_loongsonasx,
        with_workspace(nk_dots_packed_mxfp8e5m2_loongsonasx, nk_dots_packed_workspace_mxfp8e5m2_loongsonasx));
    run_kernel_case("nk_dots_pack_u8_loongsonasx", test_dots_pack_layout<u8_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_u8_loongsonasx, nk_dots_packed_shape_u8_loongsonasx, nk_dots_pack_u8_loongsonasx);
    run_kernel_case("nk_dots_pack_e2m1_loongsonasx", test_dots_pack_layout<e2m1x2_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_e2m1_loongsonasx, nk_dots_packed_shape_e2m1_loongsonasx,
                    nk_dots_pack_e2m1_loongsonasx);
    run_kernel_case("nk_dots_pack_e2m3_loongsonasx", test_dots_pack_layout<e2m3_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_e2m3_loongsonasx, nk_dots_packed_shape_e2m3_loongsonasx,
                    nk_dots_pack_e2m3_loongsonasx);
    run_kernel_case("nk_dots_pack_e3m2_loongsonasx", test_dots_pack_layout<e3m2_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_e3m2_loongsonasx, nk_dots_packed_shape_e3m2_loongsonasx,
                    nk_dots_pack_e3m2_loongsonasx);
    run_kernel_case("nk_dots_pack_e4m3_loongsonasx", test_dots_pack_layout<e4m3_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_e4m3_loongsonasx, nk_dots_packed_shape_e4m3_loongsonasx,
                    nk_dots_pack_e4m3_loongsonasx);
    run_kernel_case("nk_dots_pack_e5m2_loongsonasx", test_dots_pack_layout<e5m2_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_e5m2_loongsonasx, nk_dots_packed_shape_e5m2_loongsonasx,
                    nk_dots_pack_e5m2_loongsonasx);
    run_kernel_case("nk_dots_pack_mxfp6e2m3_loongsonasx", test_dots_pack_layout<mxfp6e2m3_t, host_backend_t>,
                    loongsonasx, nk_dots_pack_size_mxfp6e2m3_loongsonasx, nk_dots_packed_shape_mxfp6e2m3_loongsonasx,
                    nk_dots_pack_mxfp6e2m3_loongsonasx);
    run_kernel_case("nk_dots_pack_mxfp6e3m2_loongsonasx", test_dots_pack_layout<mxfp6e3m2_t, host_backend_t>,
                    loongsonasx, nk_dots_pack_size_mxfp6e3m2_loongsonasx, nk_dots_packed_shape_mxfp6e3m2_loongsonasx,
                    nk_dots_pack_mxfp6e3m2_loongsonasx);
    run_kernel_case("nk_dots_pack_mxfp8e4m3_loongsonasx", test_dots_pack_layout<mxfp8e4m3_t, host_backend_t>,
                    loongsonasx, nk_dots_pack_size_mxfp8e4m3_loongsonasx, nk_dots_packed_shape_mxfp8e4m3_loongsonasx,
                    nk_dots_pack_mxfp8e4m3_loongsonasx);
    run_kernel_case("nk_dots_pack_mxfp8e5m2_loongsonasx", test_dots_pack_layout<mxfp8e5m2_t, host_backend_t>,
                    loongsonasx, nk_dots_pack_size_mxfp8e5m2_loongsonasx, nk_dots_packed_shape_mxfp8e5m2_loongsonasx,
                    nk_dots_pack_mxfp8e5m2_loongsonasx);
    run_kernel_case("nk_dots_packed_u1_loongsonasx", test_dots_packed<u1x8_t>, loongsonasx,
                    nk_dots_pack_size_u1_loongsonasx, nk_dots_pack_u1_loongsonasx,
                    with_workspace(nk_dots_packed_u1_loongsonasx, nk_dots_packed_workspace_u1_loongsonasx));
    run_kernel_case("nk_dots_pack_u1_loongsonasx", test_dots_pack_layout<u1x8_t, host_backend_t>, loongsonasx,
                    nk_dots_pack_size_u1_loongsonasx, nk_dots_packed_shape_u1_loongsonasx, nk_dots_pack_u1_loongsonasx);

    run_kernel_case("nk_dots_symmetric_f64_loongsonasx", test_dots_symmetric<f64_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_f64_loongsonasx, nk_dots_symmetric_workspace_f64_loongsonasx));
    run_kernel_case("nk_dots_symmetric_f32_loongsonasx", test_dots_symmetric<f32_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_f32_loongsonasx, nk_dots_symmetric_workspace_f32_loongsonasx));
    run_kernel_case("nk_dots_symmetric_bf16_loongsonasx", test_dots_symmetric<bf16_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_bf16_loongsonasx, nk_dots_symmetric_workspace_bf16_loongsonasx));
    run_kernel_case("nk_dots_symmetric_f16_loongsonasx", test_dots_symmetric<f16_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_f16_loongsonasx, nk_dots_symmetric_workspace_f16_loongsonasx));
    run_kernel_case("nk_dots_symmetric_i8_loongsonasx", test_dots_symmetric<i8_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_i8_loongsonasx, nk_dots_symmetric_workspace_i8_loongsonasx));
    run_kernel_case("nk_dots_symmetric_u8_loongsonasx", test_dots_symmetric<u8_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_u8_loongsonasx, nk_dots_symmetric_workspace_u8_loongsonasx));
    run_kernel_case("nk_dots_symmetric_e2m1_loongsonasx", test_dots_symmetric<e2m1x2_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_e2m1_loongsonasx, nk_dots_symmetric_workspace_e2m1_loongsonasx));
    run_kernel_case("nk_dots_symmetric_e2m3_loongsonasx", test_dots_symmetric<e2m3_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_e2m3_loongsonasx, nk_dots_symmetric_workspace_e2m3_loongsonasx));
    run_kernel_case("nk_dots_symmetric_e3m2_loongsonasx", test_dots_symmetric<e3m2_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_e3m2_loongsonasx, nk_dots_symmetric_workspace_e3m2_loongsonasx));
    run_kernel_case("nk_dots_symmetric_e4m3_loongsonasx", test_dots_symmetric<e4m3_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_e4m3_loongsonasx, nk_dots_symmetric_workspace_e4m3_loongsonasx));
    run_kernel_case("nk_dots_symmetric_e5m2_loongsonasx", test_dots_symmetric<e5m2_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_e5m2_loongsonasx, nk_dots_symmetric_workspace_e5m2_loongsonasx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e2m3_loongsonasx", test_dots_symmetric<mxfp6e2m3_t>, loongsonasx,
        with_workspace(nk_dots_symmetric_mxfp6e2m3_loongsonasx, nk_dots_symmetric_workspace_mxfp6e2m3_loongsonasx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e3m2_loongsonasx", test_dots_symmetric<mxfp6e3m2_t>, loongsonasx,
        with_workspace(nk_dots_symmetric_mxfp6e3m2_loongsonasx, nk_dots_symmetric_workspace_mxfp6e3m2_loongsonasx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e4m3_loongsonasx", test_dots_symmetric<mxfp8e4m3_t>, loongsonasx,
        with_workspace(nk_dots_symmetric_mxfp8e4m3_loongsonasx, nk_dots_symmetric_workspace_mxfp8e4m3_loongsonasx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e5m2_loongsonasx", test_dots_symmetric<mxfp8e5m2_t>, loongsonasx,
        with_workspace(nk_dots_symmetric_mxfp8e5m2_loongsonasx, nk_dots_symmetric_workspace_mxfp8e5m2_loongsonasx));
    run_kernel_case("nk_dots_symmetric_u1_loongsonasx", test_dots_symmetric<u1x8_t>, loongsonasx,
                    with_workspace(nk_dots_symmetric_u1_loongsonasx, nk_dots_symmetric_workspace_u1_loongsonasx));

    run_kernel_case("nk_angulars_packed_f64_loongsonasx", test_angulars_packed<f64_t>, loongsonasx,
                    nk_dots_pack_size_f64_loongsonasx, nk_dots_pack_f64_loongsonasx,
                    with_workspace(nk_angulars_packed_f64_loongsonasx, nk_angulars_packed_workspace_f64_loongsonasx));
    run_kernel_case("nk_angulars_packed_f32_loongsonasx", test_angulars_packed<f32_t>, loongsonasx,
                    nk_dots_pack_size_f32_loongsonasx, nk_dots_pack_f32_loongsonasx,
                    with_workspace(nk_angulars_packed_f32_loongsonasx, nk_angulars_packed_workspace_f32_loongsonasx));
    run_kernel_case("nk_angulars_packed_bf16_loongsonasx", test_angulars_packed<bf16_t>, loongsonasx,
                    nk_dots_pack_size_bf16_loongsonasx, nk_dots_pack_bf16_loongsonasx,
                    with_workspace(nk_angulars_packed_bf16_loongsonasx, nk_angulars_packed_workspace_bf16_loongsonasx));
    run_kernel_case("nk_angulars_packed_f16_loongsonasx", test_angulars_packed<f16_t>, loongsonasx,
                    nk_dots_pack_size_f16_loongsonasx, nk_dots_pack_f16_loongsonasx,
                    with_workspace(nk_angulars_packed_f16_loongsonasx, nk_angulars_packed_workspace_f16_loongsonasx));
    run_kernel_case("nk_angulars_packed_i8_loongsonasx", test_angulars_packed<i8_t>, loongsonasx,
                    nk_dots_pack_size_i8_loongsonasx, nk_dots_pack_i8_loongsonasx,
                    with_workspace(nk_angulars_packed_i8_loongsonasx, nk_angulars_packed_workspace_i8_loongsonasx));
    run_kernel_case("nk_angulars_packed_u8_loongsonasx", test_angulars_packed<u8_t>, loongsonasx,
                    nk_dots_pack_size_u8_loongsonasx, nk_dots_pack_u8_loongsonasx,
                    with_workspace(nk_angulars_packed_u8_loongsonasx, nk_angulars_packed_workspace_u8_loongsonasx));
    run_kernel_case("nk_angulars_packed_e2m1_loongsonasx", test_angulars_packed<e2m1x2_t>, loongsonasx,
                    nk_dots_pack_size_e2m1_loongsonasx, nk_dots_pack_e2m1_loongsonasx,
                    with_workspace(nk_angulars_packed_e2m1_loongsonasx, nk_angulars_packed_workspace_e2m1_loongsonasx));
    run_kernel_case("nk_angulars_packed_e2m3_loongsonasx", test_angulars_packed<e2m3_t>, loongsonasx,
                    nk_dots_pack_size_e2m3_loongsonasx, nk_dots_pack_e2m3_loongsonasx,
                    with_workspace(nk_angulars_packed_e2m3_loongsonasx, nk_angulars_packed_workspace_e2m3_loongsonasx));
    run_kernel_case("nk_angulars_packed_e3m2_loongsonasx", test_angulars_packed<e3m2_t>, loongsonasx,
                    nk_dots_pack_size_e3m2_loongsonasx, nk_dots_pack_e3m2_loongsonasx,
                    with_workspace(nk_angulars_packed_e3m2_loongsonasx, nk_angulars_packed_workspace_e3m2_loongsonasx));
    run_kernel_case("nk_angulars_packed_e4m3_loongsonasx", test_angulars_packed<e4m3_t>, loongsonasx,
                    nk_dots_pack_size_e4m3_loongsonasx, nk_dots_pack_e4m3_loongsonasx,
                    with_workspace(nk_angulars_packed_e4m3_loongsonasx, nk_angulars_packed_workspace_e4m3_loongsonasx));
    run_kernel_case("nk_angulars_packed_e5m2_loongsonasx", test_angulars_packed<e5m2_t>, loongsonasx,
                    nk_dots_pack_size_e5m2_loongsonasx, nk_dots_pack_e5m2_loongsonasx,
                    with_workspace(nk_angulars_packed_e5m2_loongsonasx, nk_angulars_packed_workspace_e5m2_loongsonasx));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e2m3_loongsonasx", test_angulars_packed<mxfp6e2m3_t>, loongsonasx,
        nk_dots_pack_size_mxfp6e2m3_loongsonasx, nk_dots_pack_mxfp6e2m3_loongsonasx,
        with_workspace(nk_angulars_packed_mxfp6e2m3_loongsonasx, nk_angulars_packed_workspace_mxfp6e2m3_loongsonasx));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e3m2_loongsonasx", test_angulars_packed<mxfp6e3m2_t>, loongsonasx,
        nk_dots_pack_size_mxfp6e3m2_loongsonasx, nk_dots_pack_mxfp6e3m2_loongsonasx,
        with_workspace(nk_angulars_packed_mxfp6e3m2_loongsonasx, nk_angulars_packed_workspace_mxfp6e3m2_loongsonasx));
    run_kernel_case(
        "nk_angulars_packed_mxfp8e4m3_loongsonasx", test_angulars_packed<mxfp8e4m3_t>, loongsonasx,
        nk_dots_pack_size_mxfp8e4m3_loongsonasx, nk_dots_pack_mxfp8e4m3_loongsonasx,
        with_workspace(nk_angulars_packed_mxfp8e4m3_loongsonasx, nk_angulars_packed_workspace_mxfp8e4m3_loongsonasx));
    run_kernel_case(
        "nk_angulars_packed_mxfp8e5m2_loongsonasx", test_angulars_packed<mxfp8e5m2_t>, loongsonasx,
        nk_dots_pack_size_mxfp8e5m2_loongsonasx, nk_dots_pack_mxfp8e5m2_loongsonasx,
        with_workspace(nk_angulars_packed_mxfp8e5m2_loongsonasx, nk_angulars_packed_workspace_mxfp8e5m2_loongsonasx));

    run_kernel_case(
        "nk_angulars_symmetric_f64_loongsonasx", test_angulars_symmetric<f64_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_f64_loongsonasx, nk_angulars_symmetric_workspace_f64_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_f32_loongsonasx", test_angulars_symmetric<f32_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_f32_loongsonasx, nk_angulars_symmetric_workspace_f32_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_bf16_loongsonasx", test_angulars_symmetric<bf16_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_bf16_loongsonasx, nk_angulars_symmetric_workspace_bf16_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_f16_loongsonasx", test_angulars_symmetric<f16_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_f16_loongsonasx, nk_angulars_symmetric_workspace_f16_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_i8_loongsonasx", test_angulars_symmetric<i8_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_i8_loongsonasx, nk_angulars_symmetric_workspace_i8_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_u8_loongsonasx", test_angulars_symmetric<u8_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_u8_loongsonasx, nk_angulars_symmetric_workspace_u8_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_e2m1_loongsonasx", test_angulars_symmetric<e2m1x2_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_e2m1_loongsonasx, nk_angulars_symmetric_workspace_e2m1_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_e2m3_loongsonasx", test_angulars_symmetric<e2m3_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_e2m3_loongsonasx, nk_angulars_symmetric_workspace_e2m3_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_e3m2_loongsonasx", test_angulars_symmetric<e3m2_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_e3m2_loongsonasx, nk_angulars_symmetric_workspace_e3m2_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_e4m3_loongsonasx", test_angulars_symmetric<e4m3_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_e4m3_loongsonasx, nk_angulars_symmetric_workspace_e4m3_loongsonasx));
    run_kernel_case(
        "nk_angulars_symmetric_e5m2_loongsonasx", test_angulars_symmetric<e5m2_t>, loongsonasx,
        with_workspace(nk_angulars_symmetric_e5m2_loongsonasx, nk_angulars_symmetric_workspace_e5m2_loongsonasx));
    run_kernel_case("nk_angulars_symmetric_mxfp6e2m3_loongsonasx", test_angulars_symmetric<mxfp6e2m3_t>, loongsonasx,
                    with_workspace(nk_angulars_symmetric_mxfp6e2m3_loongsonasx,
                                   nk_angulars_symmetric_workspace_mxfp6e2m3_loongsonasx));
    run_kernel_case("nk_angulars_symmetric_mxfp6e3m2_loongsonasx", test_angulars_symmetric<mxfp6e3m2_t>, loongsonasx,
                    with_workspace(nk_angulars_symmetric_mxfp6e3m2_loongsonasx,
                                   nk_angulars_symmetric_workspace_mxfp6e3m2_loongsonasx));
    run_kernel_case("nk_angulars_symmetric_mxfp8e4m3_loongsonasx", test_angulars_symmetric<mxfp8e4m3_t>, loongsonasx,
                    with_workspace(nk_angulars_symmetric_mxfp8e4m3_loongsonasx,
                                   nk_angulars_symmetric_workspace_mxfp8e4m3_loongsonasx));
    run_kernel_case("nk_angulars_symmetric_mxfp8e5m2_loongsonasx", test_angulars_symmetric<mxfp8e5m2_t>, loongsonasx,
                    with_workspace(nk_angulars_symmetric_mxfp8e5m2_loongsonasx,
                                   nk_angulars_symmetric_workspace_mxfp8e5m2_loongsonasx));

    run_kernel_case(
        "nk_euclideans_packed_f64_loongsonasx", test_euclideans_packed<f64_t>, loongsonasx,
        nk_dots_pack_size_f64_loongsonasx, nk_dots_pack_f64_loongsonasx,
        with_workspace(nk_euclideans_packed_f64_loongsonasx, nk_euclideans_packed_workspace_f64_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_f32_loongsonasx", test_euclideans_packed<f32_t>, loongsonasx,
        nk_dots_pack_size_f32_loongsonasx, nk_dots_pack_f32_loongsonasx,
        with_workspace(nk_euclideans_packed_f32_loongsonasx, nk_euclideans_packed_workspace_f32_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_bf16_loongsonasx", test_euclideans_packed<bf16_t>, loongsonasx,
        nk_dots_pack_size_bf16_loongsonasx, nk_dots_pack_bf16_loongsonasx,
        with_workspace(nk_euclideans_packed_bf16_loongsonasx, nk_euclideans_packed_workspace_bf16_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_f16_loongsonasx", test_euclideans_packed<f16_t>, loongsonasx,
        nk_dots_pack_size_f16_loongsonasx, nk_dots_pack_f16_loongsonasx,
        with_workspace(nk_euclideans_packed_f16_loongsonasx, nk_euclideans_packed_workspace_f16_loongsonasx));
    run_kernel_case("nk_euclideans_packed_i8_loongsonasx", test_euclideans_packed<i8_t>, loongsonasx,
                    nk_dots_pack_size_i8_loongsonasx, nk_dots_pack_i8_loongsonasx,
                    with_workspace(nk_euclideans_packed_i8_loongsonasx, nk_euclideans_packed_workspace_i8_loongsonasx));
    run_kernel_case("nk_euclideans_packed_u8_loongsonasx", test_euclideans_packed<u8_t>, loongsonasx,
                    nk_dots_pack_size_u8_loongsonasx, nk_dots_pack_u8_loongsonasx,
                    with_workspace(nk_euclideans_packed_u8_loongsonasx, nk_euclideans_packed_workspace_u8_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_e2m1_loongsonasx", test_euclideans_packed<e2m1x2_t>, loongsonasx,
        nk_dots_pack_size_e2m1_loongsonasx, nk_dots_pack_e2m1_loongsonasx,
        with_workspace(nk_euclideans_packed_e2m1_loongsonasx, nk_euclideans_packed_workspace_e2m1_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_e2m3_loongsonasx", test_euclideans_packed<e2m3_t>, loongsonasx,
        nk_dots_pack_size_e2m3_loongsonasx, nk_dots_pack_e2m3_loongsonasx,
        with_workspace(nk_euclideans_packed_e2m3_loongsonasx, nk_euclideans_packed_workspace_e2m3_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_e3m2_loongsonasx", test_euclideans_packed<e3m2_t>, loongsonasx,
        nk_dots_pack_size_e3m2_loongsonasx, nk_dots_pack_e3m2_loongsonasx,
        with_workspace(nk_euclideans_packed_e3m2_loongsonasx, nk_euclideans_packed_workspace_e3m2_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_e4m3_loongsonasx", test_euclideans_packed<e4m3_t>, loongsonasx,
        nk_dots_pack_size_e4m3_loongsonasx, nk_dots_pack_e4m3_loongsonasx,
        with_workspace(nk_euclideans_packed_e4m3_loongsonasx, nk_euclideans_packed_workspace_e4m3_loongsonasx));
    run_kernel_case(
        "nk_euclideans_packed_e5m2_loongsonasx", test_euclideans_packed<e5m2_t>, loongsonasx,
        nk_dots_pack_size_e5m2_loongsonasx, nk_dots_pack_e5m2_loongsonasx,
        with_workspace(nk_euclideans_packed_e5m2_loongsonasx, nk_euclideans_packed_workspace_e5m2_loongsonasx));
    run_kernel_case("nk_euclideans_packed_mxfp6e2m3_loongsonasx", test_euclideans_packed<mxfp6e2m3_t>, loongsonasx,
                    nk_dots_pack_size_mxfp6e2m3_loongsonasx, nk_dots_pack_mxfp6e2m3_loongsonasx,
                    with_workspace(nk_euclideans_packed_mxfp6e2m3_loongsonasx,
                                   nk_euclideans_packed_workspace_mxfp6e2m3_loongsonasx));
    run_kernel_case("nk_euclideans_packed_mxfp6e3m2_loongsonasx", test_euclideans_packed<mxfp6e3m2_t>, loongsonasx,
                    nk_dots_pack_size_mxfp6e3m2_loongsonasx, nk_dots_pack_mxfp6e3m2_loongsonasx,
                    with_workspace(nk_euclideans_packed_mxfp6e3m2_loongsonasx,
                                   nk_euclideans_packed_workspace_mxfp6e3m2_loongsonasx));
    run_kernel_case("nk_euclideans_packed_mxfp8e4m3_loongsonasx", test_euclideans_packed<mxfp8e4m3_t>, loongsonasx,
                    nk_dots_pack_size_mxfp8e4m3_loongsonasx, nk_dots_pack_mxfp8e4m3_loongsonasx,
                    with_workspace(nk_euclideans_packed_mxfp8e4m3_loongsonasx,
                                   nk_euclideans_packed_workspace_mxfp8e4m3_loongsonasx));
    run_kernel_case("nk_euclideans_packed_mxfp8e5m2_loongsonasx", test_euclideans_packed<mxfp8e5m2_t>, loongsonasx,
                    nk_dots_pack_size_mxfp8e5m2_loongsonasx, nk_dots_pack_mxfp8e5m2_loongsonasx,
                    with_workspace(nk_euclideans_packed_mxfp8e5m2_loongsonasx,
                                   nk_euclideans_packed_workspace_mxfp8e5m2_loongsonasx));

    run_kernel_case(
        "nk_euclideans_symmetric_f64_loongsonasx", test_euclideans_symmetric<f64_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_f64_loongsonasx, nk_euclideans_symmetric_workspace_f64_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_f32_loongsonasx", test_euclideans_symmetric<f32_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_f32_loongsonasx, nk_euclideans_symmetric_workspace_f32_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_bf16_loongsonasx", test_euclideans_symmetric<bf16_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_bf16_loongsonasx, nk_euclideans_symmetric_workspace_bf16_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_f16_loongsonasx", test_euclideans_symmetric<f16_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_f16_loongsonasx, nk_euclideans_symmetric_workspace_f16_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_i8_loongsonasx", test_euclideans_symmetric<i8_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_i8_loongsonasx, nk_euclideans_symmetric_workspace_i8_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_u8_loongsonasx", test_euclideans_symmetric<u8_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_u8_loongsonasx, nk_euclideans_symmetric_workspace_u8_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m1_loongsonasx", test_euclideans_symmetric<e2m1x2_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_e2m1_loongsonasx, nk_euclideans_symmetric_workspace_e2m1_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m3_loongsonasx", test_euclideans_symmetric<e2m3_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_e2m3_loongsonasx, nk_euclideans_symmetric_workspace_e2m3_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_e3m2_loongsonasx", test_euclideans_symmetric<e3m2_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_e3m2_loongsonasx, nk_euclideans_symmetric_workspace_e3m2_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_e4m3_loongsonasx", test_euclideans_symmetric<e4m3_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_e4m3_loongsonasx, nk_euclideans_symmetric_workspace_e4m3_loongsonasx));
    run_kernel_case(
        "nk_euclideans_symmetric_e5m2_loongsonasx", test_euclideans_symmetric<e5m2_t>, loongsonasx,
        with_workspace(nk_euclideans_symmetric_e5m2_loongsonasx, nk_euclideans_symmetric_workspace_e5m2_loongsonasx));
    run_kernel_case("nk_euclideans_symmetric_mxfp6e2m3_loongsonasx", test_euclideans_symmetric<mxfp6e2m3_t>,
                    loongsonasx,
                    with_workspace(nk_euclideans_symmetric_mxfp6e2m3_loongsonasx,
                                   nk_euclideans_symmetric_workspace_mxfp6e2m3_loongsonasx));
    run_kernel_case("nk_euclideans_symmetric_mxfp6e3m2_loongsonasx", test_euclideans_symmetric<mxfp6e3m2_t>,
                    loongsonasx,
                    with_workspace(nk_euclideans_symmetric_mxfp6e3m2_loongsonasx,
                                   nk_euclideans_symmetric_workspace_mxfp6e3m2_loongsonasx));
    run_kernel_case("nk_euclideans_symmetric_mxfp8e4m3_loongsonasx", test_euclideans_symmetric<mxfp8e4m3_t>,
                    loongsonasx,
                    with_workspace(nk_euclideans_symmetric_mxfp8e4m3_loongsonasx,
                                   nk_euclideans_symmetric_workspace_mxfp8e4m3_loongsonasx));
    run_kernel_case("nk_euclideans_symmetric_mxfp8e5m2_loongsonasx", test_euclideans_symmetric<mxfp8e5m2_t>,
                    loongsonasx,
                    with_workspace(nk_euclideans_symmetric_mxfp8e5m2_loongsonasx,
                                   nk_euclideans_symmetric_workspace_mxfp8e5m2_loongsonasx));

    run_kernel_case("nk_hammings_packed_u1_loongsonasx", test_hammings_packed<u1x8_t>, loongsonasx,
                    nk_dots_pack_size_u1_loongsonasx, nk_dots_pack_u1_loongsonasx,
                    with_workspace(nk_hammings_packed_u1_loongsonasx, nk_hammings_packed_workspace_u1_loongsonasx));
    run_kernel_case(
        "nk_hammings_symmetric_u1_loongsonasx", test_hammings_symmetric<u1x8_t>, loongsonasx,
        with_workspace(nk_hammings_symmetric_u1_loongsonasx, nk_hammings_symmetric_workspace_u1_loongsonasx));
    run_kernel_case("nk_jaccards_packed_u1_loongsonasx", test_jaccards_packed<u1x8_t>, loongsonasx,
                    nk_dots_pack_size_u1_loongsonasx, nk_dots_pack_u1_loongsonasx,
                    with_workspace(nk_jaccards_packed_u1_loongsonasx, nk_jaccards_packed_workspace_u1_loongsonasx));
    run_kernel_case(
        "nk_jaccards_symmetric_u1_loongsonasx", test_jaccards_symmetric<u1x8_t>, loongsonasx,
        with_workspace(nk_jaccards_symmetric_u1_loongsonasx, nk_jaccards_symmetric_workspace_u1_loongsonasx));
#endif // NUMKONG_TARGET_LOONGSONASX
}

} // namespace ashvardanian::numkong::test
