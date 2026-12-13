/**
 *  @file test/cross_serial.cpp
 *  @author Ash Vardanian
 *  @date January 14, 2025
 *  @brief Batch operation tests - Serial fallback.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"
#include "cross.hpp"

namespace ashvardanian::numkong::test {

void run_cross_serial_cases() {
    auto const serial = nk_cap_serial_k;
    run_kernel_case("nk_dots_packed_f64_serial", test_dots_packed<f64_t>, serial, nk_dots_pack_size_f64_serial,
                    nk_dots_pack_f64_serial,
                    with_workspace(nk_dots_packed_f64_serial, nk_dots_packed_workspace_f64_serial));
    run_kernel_case("nk_dots_pack_f64_serial", test_dots_pack_layout<f64_t, host_backend_t>, serial,
                    nk_dots_pack_size_f64_serial, nk_dots_packed_shape_f64_serial, nk_dots_pack_f64_serial);
    run_kernel_case("nk_dots_packed_f32_serial", test_dots_packed<f32_t>, serial, nk_dots_pack_size_f32_serial,
                    nk_dots_pack_f32_serial,
                    with_workspace(nk_dots_packed_f32_serial, nk_dots_packed_workspace_f32_serial),
                    nk_dots_pack_transposed_f32_serial, nk_dots_packed_shape_f32_serial, nk_angulars_packed_f32_serial);
    run_kernel_case("nk_dots_pack_f32_serial", test_dots_pack_layout<f32_t, host_backend_t>, serial,
                    nk_dots_pack_size_f32_serial, nk_dots_packed_shape_f32_serial, nk_dots_pack_f32_serial);
    run_kernel_case(
        "nk_dots_packed_bf16_serial", test_dots_packed<bf16_t>, serial, nk_dots_pack_size_bf16_serial,
        nk_dots_pack_bf16_serial, with_workspace(nk_dots_packed_bf16_serial, nk_dots_packed_workspace_bf16_serial),
        nk_dots_pack_transposed_bf16_serial, nk_dots_packed_shape_bf16_serial, nk_angulars_packed_bf16_serial);
    run_kernel_case("nk_dots_pack_bf16_serial", test_dots_pack_layout<bf16_t, host_backend_t>, serial,
                    nk_dots_pack_size_bf16_serial, nk_dots_packed_shape_bf16_serial, nk_dots_pack_bf16_serial);
    run_kernel_case("nk_dots_packed_f16_serial", test_dots_packed<f16_t>, serial, nk_dots_pack_size_f16_serial,
                    nk_dots_pack_f16_serial,
                    with_workspace(nk_dots_packed_f16_serial, nk_dots_packed_workspace_f16_serial),
                    nk_dots_pack_transposed_f16_serial, nk_dots_packed_shape_f16_serial, nk_angulars_packed_f16_serial);
    run_kernel_case("nk_dots_pack_f16_serial", test_dots_pack_layout<f16_t, host_backend_t>, serial,
                    nk_dots_pack_size_f16_serial, nk_dots_packed_shape_f16_serial, nk_dots_pack_f16_serial);
    run_kernel_case("nk_dots_packed_gradients_bf16_serial", test_dots_packed_gradients<bf16_t>, serial,
                    nk_dots_packed_gradients_bf16_serial);
    run_kernel_case("nk_dots_packed_gradients_f16_serial", test_dots_packed_gradients<f16_t>, serial,
                    nk_dots_packed_gradients_f16_serial);
    run_kernel_case("nk_dots_packed_e5m2_serial", test_dots_packed<e5m2_t>, serial, nk_dots_pack_size_e5m2_serial,
                    nk_dots_pack_e5m2_serial,
                    with_workspace(nk_dots_packed_e5m2_serial, nk_dots_packed_workspace_e5m2_serial));
    run_kernel_case("nk_dots_pack_e5m2_serial", test_dots_pack_layout<e5m2_t, host_backend_t>, serial,
                    nk_dots_pack_size_e5m2_serial, nk_dots_packed_shape_e5m2_serial, nk_dots_pack_e5m2_serial);
    run_kernel_case("nk_dots_packed_e4m3_serial", test_dots_packed<e4m3_t>, serial, nk_dots_pack_size_e4m3_serial,
                    nk_dots_pack_e4m3_serial,
                    with_workspace(nk_dots_packed_e4m3_serial, nk_dots_packed_workspace_e4m3_serial));
    run_kernel_case("nk_dots_pack_e4m3_serial", test_dots_pack_layout<e4m3_t, host_backend_t>, serial,
                    nk_dots_pack_size_e4m3_serial, nk_dots_packed_shape_e4m3_serial, nk_dots_pack_e4m3_serial);
    run_kernel_case("nk_dots_packed_e3m2_serial", test_dots_packed<e3m2_t>, serial, nk_dots_pack_size_e3m2_serial,
                    nk_dots_pack_e3m2_serial,
                    with_workspace(nk_dots_packed_e3m2_serial, nk_dots_packed_workspace_e3m2_serial));
    run_kernel_case("nk_dots_pack_e3m2_serial", test_dots_pack_layout<e3m2_t, host_backend_t>, serial,
                    nk_dots_pack_size_e3m2_serial, nk_dots_packed_shape_e3m2_serial, nk_dots_pack_e3m2_serial);
    run_kernel_case("nk_dots_packed_e2m3_serial", test_dots_packed<e2m3_t>, serial, nk_dots_pack_size_e2m3_serial,
                    nk_dots_pack_e2m3_serial,
                    with_workspace(nk_dots_packed_e2m3_serial, nk_dots_packed_workspace_e2m3_serial));
    run_kernel_case("nk_dots_pack_e2m3_serial", test_dots_pack_layout<e2m3_t, host_backend_t>, serial,
                    nk_dots_pack_size_e2m3_serial, nk_dots_packed_shape_e2m3_serial, nk_dots_pack_e2m3_serial);
    run_kernel_case("nk_dots_packed_e2m1_serial", test_dots_packed<e2m1x2_t>, serial, nk_dots_pack_size_e2m1_serial,
                    nk_dots_pack_e2m1_serial,
                    with_workspace(nk_dots_packed_e2m1_serial, nk_dots_packed_workspace_e2m1_serial));
    run_kernel_case("nk_dots_pack_e2m1_serial", test_dots_pack_layout<e2m1x2_t, host_backend_t>, serial,
                    nk_dots_pack_size_e2m1_serial, nk_dots_packed_shape_e2m1_serial, nk_dots_pack_e2m1_serial);
    run_kernel_case("nk_dots_packed_mxfp6e2m3_serial", test_dots_packed<mxfp6e2m3_t>, serial,
                    nk_dots_pack_size_mxfp6e2m3_serial, nk_dots_pack_mxfp6e2m3_serial,
                    with_workspace(nk_dots_packed_mxfp6e2m3_serial, nk_dots_packed_workspace_mxfp6e2m3_serial));
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_serial", test_dots_symmetric<mxfp6e2m3_t>, serial,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_serial, nk_dots_symmetric_workspace_mxfp6e2m3_serial));
    run_kernel_case("nk_angulars_packed_mxfp6e2m3_serial", test_angulars_packed<mxfp6e2m3_t>, serial,
                    nk_dots_pack_size_mxfp6e2m3_serial, nk_dots_pack_mxfp6e2m3_serial,
                    with_workspace(nk_angulars_packed_mxfp6e2m3_serial, nk_angulars_packed_workspace_mxfp6e2m3_serial));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e2m3_serial", test_angulars_symmetric<mxfp6e2m3_t>, serial,
        with_workspace(nk_angulars_symmetric_mxfp6e2m3_serial, nk_angulars_symmetric_workspace_mxfp6e2m3_serial));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e2m3_serial", test_euclideans_packed<mxfp6e2m3_t>, serial,
        nk_dots_pack_size_mxfp6e2m3_serial, nk_dots_pack_mxfp6e2m3_serial,
        with_workspace(nk_euclideans_packed_mxfp6e2m3_serial, nk_euclideans_packed_workspace_mxfp6e2m3_serial));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e2m3_serial", test_euclideans_symmetric<mxfp6e2m3_t>, serial,
        with_workspace(nk_euclideans_symmetric_mxfp6e2m3_serial, nk_euclideans_symmetric_workspace_mxfp6e2m3_serial));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_serial", test_dots_packed<mxfp6e3m2_t>, serial,
                    nk_dots_pack_size_mxfp6e3m2_serial, nk_dots_pack_mxfp6e3m2_serial,
                    with_workspace(nk_dots_packed_mxfp6e3m2_serial, nk_dots_packed_workspace_mxfp6e3m2_serial));
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_serial", test_dots_symmetric<mxfp6e3m2_t>, serial,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_serial, nk_dots_symmetric_workspace_mxfp6e3m2_serial));
    run_kernel_case("nk_angulars_packed_mxfp6e3m2_serial", test_angulars_packed<mxfp6e3m2_t>, serial,
                    nk_dots_pack_size_mxfp6e3m2_serial, nk_dots_pack_mxfp6e3m2_serial,
                    with_workspace(nk_angulars_packed_mxfp6e3m2_serial, nk_angulars_packed_workspace_mxfp6e3m2_serial));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e3m2_serial", test_angulars_symmetric<mxfp6e3m2_t>, serial,
        with_workspace(nk_angulars_symmetric_mxfp6e3m2_serial, nk_angulars_symmetric_workspace_mxfp6e3m2_serial));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e3m2_serial", test_euclideans_packed<mxfp6e3m2_t>, serial,
        nk_dots_pack_size_mxfp6e3m2_serial, nk_dots_pack_mxfp6e3m2_serial,
        with_workspace(nk_euclideans_packed_mxfp6e3m2_serial, nk_euclideans_packed_workspace_mxfp6e3m2_serial));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e3m2_serial", test_euclideans_symmetric<mxfp6e3m2_t>, serial,
        with_workspace(nk_euclideans_symmetric_mxfp6e3m2_serial, nk_euclideans_symmetric_workspace_mxfp6e3m2_serial));
    run_kernel_case("nk_dots_packed_nvfp4_serial", test_dots_packed<nvfp4_t>, serial, nk_dots_pack_size_nvfp4_serial,
                    nk_dots_pack_nvfp4_serial,
                    with_workspace(nk_dots_packed_nvfp4_serial, nk_dots_packed_workspace_nvfp4_serial));
    run_kernel_case("nk_dots_symmetric_nvfp4_serial", test_dots_symmetric<nvfp4_t>, serial,
                    with_workspace(nk_dots_symmetric_nvfp4_serial, nk_dots_symmetric_workspace_nvfp4_serial));
    run_kernel_case("nk_angulars_packed_nvfp4_serial", test_angulars_packed<nvfp4_t>, serial,
                    nk_dots_pack_size_nvfp4_serial, nk_dots_pack_nvfp4_serial,
                    with_workspace(nk_angulars_packed_nvfp4_serial, nk_angulars_packed_workspace_nvfp4_serial));
    run_kernel_case("nk_angulars_symmetric_nvfp4_serial", test_angulars_symmetric<nvfp4_t>, serial,
                    with_workspace(nk_angulars_symmetric_nvfp4_serial, nk_angulars_symmetric_workspace_nvfp4_serial));
    run_kernel_case("nk_euclideans_packed_nvfp4_serial", test_euclideans_packed<nvfp4_t>, serial,
                    nk_dots_pack_size_nvfp4_serial, nk_dots_pack_nvfp4_serial,
                    with_workspace(nk_euclideans_packed_nvfp4_serial, nk_euclideans_packed_workspace_nvfp4_serial));
    run_kernel_case(
        "nk_euclideans_symmetric_nvfp4_serial", test_euclideans_symmetric<nvfp4_t>, serial,
        with_workspace(nk_euclideans_symmetric_nvfp4_serial, nk_euclideans_symmetric_workspace_nvfp4_serial));
    run_kernel_case("nk_dots_packed_mxfp4_serial", test_dots_packed<mxfp4_t>, serial, nk_dots_pack_size_mxfp4_serial,
                    nk_dots_pack_mxfp4_serial,
                    with_workspace(nk_dots_packed_mxfp4_serial, nk_dots_packed_workspace_mxfp4_serial));
    run_kernel_case("nk_dots_symmetric_mxfp4_serial", test_dots_symmetric<mxfp4_t>, serial,
                    with_workspace(nk_dots_symmetric_mxfp4_serial, nk_dots_symmetric_workspace_mxfp4_serial));
    run_kernel_case("nk_angulars_packed_mxfp4_serial", test_angulars_packed<mxfp4_t>, serial,
                    nk_dots_pack_size_mxfp4_serial, nk_dots_pack_mxfp4_serial,
                    with_workspace(nk_angulars_packed_mxfp4_serial, nk_angulars_packed_workspace_mxfp4_serial));
    run_kernel_case("nk_angulars_symmetric_mxfp4_serial", test_angulars_symmetric<mxfp4_t>, serial,
                    with_workspace(nk_angulars_symmetric_mxfp4_serial, nk_angulars_symmetric_workspace_mxfp4_serial));
    run_kernel_case("nk_euclideans_packed_mxfp4_serial", test_euclideans_packed<mxfp4_t>, serial,
                    nk_dots_pack_size_mxfp4_serial, nk_dots_pack_mxfp4_serial,
                    with_workspace(nk_euclideans_packed_mxfp4_serial, nk_euclideans_packed_workspace_mxfp4_serial));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp4_serial", test_euclideans_symmetric<mxfp4_t>, serial,
        with_workspace(nk_euclideans_symmetric_mxfp4_serial, nk_euclideans_symmetric_workspace_mxfp4_serial));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_serial", test_dots_packed<mxfp8e4m3_t>, serial,
                    nk_dots_pack_size_mxfp8e4m3_serial, nk_dots_pack_mxfp8e4m3_serial,
                    with_workspace(nk_dots_packed_mxfp8e4m3_serial, nk_dots_packed_workspace_mxfp8e4m3_serial));
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_serial", test_dots_symmetric<mxfp8e4m3_t>, serial,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_serial, nk_dots_symmetric_workspace_mxfp8e4m3_serial));
    run_kernel_case("nk_angulars_packed_mxfp8e4m3_serial", test_angulars_packed<mxfp8e4m3_t>, serial,
                    nk_dots_pack_size_mxfp8e4m3_serial, nk_dots_pack_mxfp8e4m3_serial,
                    with_workspace(nk_angulars_packed_mxfp8e4m3_serial, nk_angulars_packed_workspace_mxfp8e4m3_serial));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e4m3_serial", test_angulars_symmetric<mxfp8e4m3_t>, serial,
        with_workspace(nk_angulars_symmetric_mxfp8e4m3_serial, nk_angulars_symmetric_workspace_mxfp8e4m3_serial));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e4m3_serial", test_euclideans_packed<mxfp8e4m3_t>, serial,
        nk_dots_pack_size_mxfp8e4m3_serial, nk_dots_pack_mxfp8e4m3_serial,
        with_workspace(nk_euclideans_packed_mxfp8e4m3_serial, nk_euclideans_packed_workspace_mxfp8e4m3_serial));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e4m3_serial", test_euclideans_symmetric<mxfp8e4m3_t>, serial,
        with_workspace(nk_euclideans_symmetric_mxfp8e4m3_serial, nk_euclideans_symmetric_workspace_mxfp8e4m3_serial));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_serial", test_dots_packed<mxfp8e5m2_t>, serial,
                    nk_dots_pack_size_mxfp8e5m2_serial, nk_dots_pack_mxfp8e5m2_serial,
                    with_workspace(nk_dots_packed_mxfp8e5m2_serial, nk_dots_packed_workspace_mxfp8e5m2_serial));
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_serial", test_dots_symmetric<mxfp8e5m2_t>, serial,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_serial, nk_dots_symmetric_workspace_mxfp8e5m2_serial));
    run_kernel_case("nk_angulars_packed_mxfp8e5m2_serial", test_angulars_packed<mxfp8e5m2_t>, serial,
                    nk_dots_pack_size_mxfp8e5m2_serial, nk_dots_pack_mxfp8e5m2_serial,
                    with_workspace(nk_angulars_packed_mxfp8e5m2_serial, nk_angulars_packed_workspace_mxfp8e5m2_serial));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e5m2_serial", test_angulars_symmetric<mxfp8e5m2_t>, serial,
        with_workspace(nk_angulars_symmetric_mxfp8e5m2_serial, nk_angulars_symmetric_workspace_mxfp8e5m2_serial));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e5m2_serial", test_euclideans_packed<mxfp8e5m2_t>, serial,
        nk_dots_pack_size_mxfp8e5m2_serial, nk_dots_pack_mxfp8e5m2_serial,
        with_workspace(nk_euclideans_packed_mxfp8e5m2_serial, nk_euclideans_packed_workspace_mxfp8e5m2_serial));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e5m2_serial", test_euclideans_symmetric<mxfp8e5m2_t>, serial,
        with_workspace(nk_euclideans_symmetric_mxfp8e5m2_serial, nk_euclideans_symmetric_workspace_mxfp8e5m2_serial));
    run_kernel_case("nk_dots_packed_i8_serial", test_dots_packed<i8_t>, serial, nk_dots_pack_size_i8_serial,
                    nk_dots_pack_i8_serial,
                    with_workspace(nk_dots_packed_i8_serial, nk_dots_packed_workspace_i8_serial));
    run_kernel_case("nk_dots_pack_i8_serial", test_dots_pack_layout<i8_t, host_backend_t>, serial,
                    nk_dots_pack_size_i8_serial, nk_dots_packed_shape_i8_serial, nk_dots_pack_i8_serial);
    run_kernel_case("nk_dots_packed_i4_serial", test_dots_packed<i4x2_t>, serial, nk_dots_pack_size_i4_serial,
                    nk_dots_pack_i4_serial,
                    with_workspace(nk_dots_packed_i4_serial, nk_dots_packed_workspace_i4_serial));
    run_kernel_case("nk_dots_pack_i4_serial", test_dots_pack_layout<i4x2_t, host_backend_t>, serial,
                    nk_dots_pack_size_i4_serial, nk_dots_packed_shape_i4_serial, nk_dots_pack_i4_serial);
    run_kernel_case("nk_dots_packed_u8_serial", test_dots_packed<u8_t>, serial, nk_dots_pack_size_u8_serial,
                    nk_dots_pack_u8_serial,
                    with_workspace(nk_dots_packed_u8_serial, nk_dots_packed_workspace_u8_serial));
    run_kernel_case("nk_dots_pack_u8_serial", test_dots_pack_layout<u8_t, host_backend_t>, serial,
                    nk_dots_pack_size_u8_serial, nk_dots_packed_shape_u8_serial, nk_dots_pack_u8_serial);
    run_kernel_case("nk_dots_packed_u4_serial", test_dots_packed<u4x2_t>, serial, nk_dots_pack_size_u4_serial,
                    nk_dots_pack_u4_serial,
                    with_workspace(nk_dots_packed_u4_serial, nk_dots_packed_workspace_u4_serial));
    run_kernel_case("nk_dots_pack_u4_serial", test_dots_pack_layout<u4x2_t, host_backend_t>, serial,
                    nk_dots_pack_size_u4_serial, nk_dots_packed_shape_u4_serial, nk_dots_pack_u4_serial);
    run_kernel_case("nk_dots_packed_u1_serial", test_dots_packed<u1x8_t>, serial, nk_dots_pack_size_u1_serial,
                    nk_dots_pack_u1_serial,
                    with_workspace(nk_dots_packed_u1_serial, nk_dots_packed_workspace_u1_serial));
    run_kernel_case("nk_dots_pack_u1_serial", test_dots_pack_layout<u1x8_t, host_backend_t>, serial,
                    nk_dots_pack_size_u1_serial, nk_dots_packed_shape_u1_serial, nk_dots_pack_u1_serial);

    // Serial symmetric tests
    run_kernel_case("nk_dots_symmetric_f64_serial", test_dots_symmetric<f64_t>, serial,
                    with_workspace(nk_dots_symmetric_f64_serial, nk_dots_symmetric_workspace_f64_serial));
    run_kernel_case("nk_dots_symmetric_f32_serial", test_dots_symmetric<f32_t>, serial,
                    with_workspace(nk_dots_symmetric_f32_serial, nk_dots_symmetric_workspace_f32_serial));
    run_kernel_case("nk_dots_symmetric_bf16_serial", test_dots_symmetric<bf16_t>, serial,
                    with_workspace(nk_dots_symmetric_bf16_serial, nk_dots_symmetric_workspace_bf16_serial));
    run_kernel_case("nk_dots_symmetric_f16_serial", test_dots_symmetric<f16_t>, serial,
                    with_workspace(nk_dots_symmetric_f16_serial, nk_dots_symmetric_workspace_f16_serial));
    run_kernel_case("nk_dots_symmetric_e5m2_serial", test_dots_symmetric<e5m2_t>, serial,
                    with_workspace(nk_dots_symmetric_e5m2_serial, nk_dots_symmetric_workspace_e5m2_serial));
    run_kernel_case("nk_dots_symmetric_e4m3_serial", test_dots_symmetric<e4m3_t>, serial,
                    with_workspace(nk_dots_symmetric_e4m3_serial, nk_dots_symmetric_workspace_e4m3_serial));
    run_kernel_case("nk_dots_symmetric_e3m2_serial", test_dots_symmetric<e3m2_t>, serial,
                    with_workspace(nk_dots_symmetric_e3m2_serial, nk_dots_symmetric_workspace_e3m2_serial));
    run_kernel_case("nk_dots_symmetric_e2m3_serial", test_dots_symmetric<e2m3_t>, serial,
                    with_workspace(nk_dots_symmetric_e2m3_serial, nk_dots_symmetric_workspace_e2m3_serial));
    run_kernel_case("nk_dots_symmetric_e2m1_serial", test_dots_symmetric<e2m1x2_t>, serial,
                    with_workspace(nk_dots_symmetric_e2m1_serial, nk_dots_symmetric_workspace_e2m1_serial));
    run_kernel_case("nk_dots_symmetric_i8_serial", test_dots_symmetric<i8_t>, serial,
                    with_workspace(nk_dots_symmetric_i8_serial, nk_dots_symmetric_workspace_i8_serial));
    run_kernel_case("nk_dots_symmetric_i4_serial", test_dots_symmetric<i4x2_t>, serial,
                    with_workspace(nk_dots_symmetric_i4_serial, nk_dots_symmetric_workspace_i4_serial));
    run_kernel_case("nk_dots_symmetric_u8_serial", test_dots_symmetric<u8_t>, serial,
                    with_workspace(nk_dots_symmetric_u8_serial, nk_dots_symmetric_workspace_u8_serial));
    run_kernel_case("nk_dots_symmetric_u4_serial", test_dots_symmetric<u4x2_t>, serial,
                    with_workspace(nk_dots_symmetric_u4_serial, nk_dots_symmetric_workspace_u4_serial));
    run_kernel_case("nk_dots_symmetric_u1_serial", test_dots_symmetric<u1x8_t>, serial,
                    with_workspace(nk_dots_symmetric_u1_serial, nk_dots_symmetric_workspace_u1_serial));

    // Serial hammings tests
    run_kernel_case("nk_hammings_packed_u1_serial", test_hammings_packed<u1x8_t>, serial, nk_dots_pack_size_u1_serial,
                    nk_dots_pack_u1_serial,
                    with_workspace(nk_hammings_packed_u1_serial, nk_hammings_packed_workspace_u1_serial));
    run_kernel_case("nk_hammings_symmetric_u1_serial", test_hammings_symmetric<u1x8_t>, serial,
                    with_workspace(nk_hammings_symmetric_u1_serial, nk_hammings_symmetric_workspace_u1_serial));

    // Serial jaccards tests
    run_kernel_case("nk_jaccards_packed_u1_serial", test_jaccards_packed<u1x8_t>, serial, nk_dots_pack_size_u1_serial,
                    nk_dots_pack_u1_serial,
                    with_workspace(nk_jaccards_packed_u1_serial, nk_jaccards_packed_workspace_u1_serial));
    run_kernel_case("nk_jaccards_symmetric_u1_serial", test_jaccards_symmetric<u1x8_t>, serial,
                    with_workspace(nk_jaccards_symmetric_u1_serial, nk_jaccards_symmetric_workspace_u1_serial));

    // Serial angulars packed tests
    run_kernel_case("nk_angulars_packed_f64_serial", test_angulars_packed<f64_t>, serial, nk_dots_pack_size_f64_serial,
                    nk_dots_pack_f64_serial,
                    with_workspace(nk_angulars_packed_f64_serial, nk_angulars_packed_workspace_f64_serial));
    run_kernel_case("nk_angulars_packed_f32_serial", test_angulars_packed<f32_t>, serial, nk_dots_pack_size_f32_serial,
                    nk_dots_pack_f32_serial,
                    with_workspace(nk_angulars_packed_f32_serial, nk_angulars_packed_workspace_f32_serial));
    run_kernel_case("nk_angulars_packed_bf16_serial", test_angulars_packed<bf16_t>, serial,
                    nk_dots_pack_size_bf16_serial, nk_dots_pack_bf16_serial,
                    with_workspace(nk_angulars_packed_bf16_serial, nk_angulars_packed_workspace_bf16_serial));
    run_kernel_case("nk_angulars_packed_f16_serial", test_angulars_packed<f16_t>, serial, nk_dots_pack_size_f16_serial,
                    nk_dots_pack_f16_serial,
                    with_workspace(nk_angulars_packed_f16_serial, nk_angulars_packed_workspace_f16_serial));
    run_kernel_case("nk_angulars_packed_e4m3_serial", test_angulars_packed<e4m3_t>, serial,
                    nk_dots_pack_size_e4m3_serial, nk_dots_pack_e4m3_serial,
                    with_workspace(nk_angulars_packed_e4m3_serial, nk_angulars_packed_workspace_e4m3_serial));

    // Serial angulars symmetric tests
    run_kernel_case("nk_angulars_symmetric_f64_serial", test_angulars_symmetric<f64_t>, serial,
                    with_workspace(nk_angulars_symmetric_f64_serial, nk_angulars_symmetric_workspace_f64_serial));
    run_kernel_case("nk_angulars_symmetric_f32_serial", test_angulars_symmetric<f32_t>, serial,
                    with_workspace(nk_angulars_symmetric_f32_serial, nk_angulars_symmetric_workspace_f32_serial));
    run_kernel_case("nk_angulars_symmetric_bf16_serial", test_angulars_symmetric<bf16_t>, serial,
                    with_workspace(nk_angulars_symmetric_bf16_serial, nk_angulars_symmetric_workspace_bf16_serial));
    run_kernel_case("nk_angulars_symmetric_f16_serial", test_angulars_symmetric<f16_t>, serial,
                    with_workspace(nk_angulars_symmetric_f16_serial, nk_angulars_symmetric_workspace_f16_serial));
    run_kernel_case("nk_angulars_symmetric_e4m3_serial", test_angulars_symmetric<e4m3_t>, serial,
                    with_workspace(nk_angulars_symmetric_e4m3_serial, nk_angulars_symmetric_workspace_e4m3_serial));

    // Serial euclideans packed tests
    run_kernel_case("nk_euclideans_packed_f64_serial", test_euclideans_packed<f64_t>, serial,
                    nk_dots_pack_size_f64_serial, nk_dots_pack_f64_serial,
                    with_workspace(nk_euclideans_packed_f64_serial, nk_euclideans_packed_workspace_f64_serial));
    run_kernel_case("nk_euclideans_packed_f32_serial", test_euclideans_packed<f32_t>, serial,
                    nk_dots_pack_size_f32_serial, nk_dots_pack_f32_serial,
                    with_workspace(nk_euclideans_packed_f32_serial, nk_euclideans_packed_workspace_f32_serial));
    run_kernel_case("nk_euclideans_packed_bf16_serial", test_euclideans_packed<bf16_t>, serial,
                    nk_dots_pack_size_bf16_serial, nk_dots_pack_bf16_serial,
                    with_workspace(nk_euclideans_packed_bf16_serial, nk_euclideans_packed_workspace_bf16_serial));
    run_kernel_case("nk_euclideans_packed_f16_serial", test_euclideans_packed<f16_t>, serial,
                    nk_dots_pack_size_f16_serial, nk_dots_pack_f16_serial,
                    with_workspace(nk_euclideans_packed_f16_serial, nk_euclideans_packed_workspace_f16_serial));
    run_kernel_case("nk_euclideans_packed_e4m3_serial", test_euclideans_packed<e4m3_t>, serial,
                    nk_dots_pack_size_e4m3_serial, nk_dots_pack_e4m3_serial,
                    with_workspace(nk_euclideans_packed_e4m3_serial, nk_euclideans_packed_workspace_e4m3_serial));

    // Serial euclideans symmetric tests
    run_kernel_case("nk_euclideans_symmetric_f64_serial", test_euclideans_symmetric<f64_t>, serial,
                    with_workspace(nk_euclideans_symmetric_f64_serial, nk_euclideans_symmetric_workspace_f64_serial));
    run_kernel_case("nk_euclideans_symmetric_f32_serial", test_euclideans_symmetric<f32_t>, serial,
                    with_workspace(nk_euclideans_symmetric_f32_serial, nk_euclideans_symmetric_workspace_f32_serial));
    run_kernel_case("nk_euclideans_symmetric_bf16_serial", test_euclideans_symmetric<bf16_t>, serial,
                    with_workspace(nk_euclideans_symmetric_bf16_serial, nk_euclideans_symmetric_workspace_bf16_serial));
    run_kernel_case("nk_euclideans_symmetric_f16_serial", test_euclideans_symmetric<f16_t>, serial,
                    with_workspace(nk_euclideans_symmetric_f16_serial, nk_euclideans_symmetric_workspace_f16_serial));
    run_kernel_case("nk_euclideans_symmetric_e4m3_serial", test_euclideans_symmetric<e4m3_t>, serial,
                    with_workspace(nk_euclideans_symmetric_e4m3_serial, nk_euclideans_symmetric_workspace_e4m3_serial));

    run_kernel_case("nk_angulars_packed_e5m2_serial", test_angulars_packed<e5m2_t>, serial,
                    nk_dots_pack_size_e5m2_serial, nk_dots_pack_e5m2_serial,
                    with_workspace(nk_angulars_packed_e5m2_serial, nk_angulars_packed_workspace_e5m2_serial));
    run_kernel_case("nk_angulars_packed_e3m2_serial", test_angulars_packed<e3m2_t>, serial,
                    nk_dots_pack_size_e3m2_serial, nk_dots_pack_e3m2_serial,
                    with_workspace(nk_angulars_packed_e3m2_serial, nk_angulars_packed_workspace_e3m2_serial));
    run_kernel_case("nk_angulars_packed_e2m3_serial", test_angulars_packed<e2m3_t>, serial,
                    nk_dots_pack_size_e2m3_serial, nk_dots_pack_e2m3_serial,
                    with_workspace(nk_angulars_packed_e2m3_serial, nk_angulars_packed_workspace_e2m3_serial));
    run_kernel_case("nk_angulars_packed_e2m1_serial", test_angulars_packed<e2m1x2_t>, serial,
                    nk_dots_pack_size_e2m1_serial, nk_dots_pack_e2m1_serial,
                    with_workspace(nk_angulars_packed_e2m1_serial, nk_angulars_packed_workspace_e2m1_serial));
    run_kernel_case("nk_angulars_packed_i8_serial", test_angulars_packed<i8_t>, serial, nk_dots_pack_size_i8_serial,
                    nk_dots_pack_i8_serial,
                    with_workspace(nk_angulars_packed_i8_serial, nk_angulars_packed_workspace_i8_serial));
    run_kernel_case("nk_angulars_packed_i4_serial", test_angulars_packed<i4x2_t>, serial, nk_dots_pack_size_i4_serial,
                    nk_dots_pack_i4_serial,
                    with_workspace(nk_angulars_packed_i4_serial, nk_angulars_packed_workspace_i4_serial));
    run_kernel_case("nk_angulars_packed_u8_serial", test_angulars_packed<u8_t>, serial, nk_dots_pack_size_u8_serial,
                    nk_dots_pack_u8_serial,
                    with_workspace(nk_angulars_packed_u8_serial, nk_angulars_packed_workspace_u8_serial));
    run_kernel_case("nk_angulars_packed_u4_serial", test_angulars_packed<u4x2_t>, serial, nk_dots_pack_size_u4_serial,
                    nk_dots_pack_u4_serial,
                    with_workspace(nk_angulars_packed_u4_serial, nk_angulars_packed_workspace_u4_serial));

    run_kernel_case("nk_angulars_symmetric_e5m2_serial", test_angulars_symmetric<e5m2_t>, serial,
                    with_workspace(nk_angulars_symmetric_e5m2_serial, nk_angulars_symmetric_workspace_e5m2_serial));
    run_kernel_case("nk_angulars_symmetric_e3m2_serial", test_angulars_symmetric<e3m2_t>, serial,
                    with_workspace(nk_angulars_symmetric_e3m2_serial, nk_angulars_symmetric_workspace_e3m2_serial));
    run_kernel_case("nk_angulars_symmetric_e2m3_serial", test_angulars_symmetric<e2m3_t>, serial,
                    with_workspace(nk_angulars_symmetric_e2m3_serial, nk_angulars_symmetric_workspace_e2m3_serial));
    run_kernel_case("nk_angulars_symmetric_e2m1_serial", test_angulars_symmetric<e2m1x2_t>, serial,
                    with_workspace(nk_angulars_symmetric_e2m1_serial, nk_angulars_symmetric_workspace_e2m1_serial));
    run_kernel_case("nk_angulars_symmetric_i8_serial", test_angulars_symmetric<i8_t>, serial,
                    with_workspace(nk_angulars_symmetric_i8_serial, nk_angulars_symmetric_workspace_i8_serial));
    run_kernel_case("nk_angulars_symmetric_i4_serial", test_angulars_symmetric<i4x2_t>, serial,
                    with_workspace(nk_angulars_symmetric_i4_serial, nk_angulars_symmetric_workspace_i4_serial));
    run_kernel_case("nk_angulars_symmetric_u8_serial", test_angulars_symmetric<u8_t>, serial,
                    with_workspace(nk_angulars_symmetric_u8_serial, nk_angulars_symmetric_workspace_u8_serial));
    run_kernel_case("nk_angulars_symmetric_u4_serial", test_angulars_symmetric<u4x2_t>, serial,
                    with_workspace(nk_angulars_symmetric_u4_serial, nk_angulars_symmetric_workspace_u4_serial));

    run_kernel_case("nk_euclideans_packed_e5m2_serial", test_euclideans_packed<e5m2_t>, serial,
                    nk_dots_pack_size_e5m2_serial, nk_dots_pack_e5m2_serial,
                    with_workspace(nk_euclideans_packed_e5m2_serial, nk_euclideans_packed_workspace_e5m2_serial));
    run_kernel_case("nk_euclideans_packed_e3m2_serial", test_euclideans_packed<e3m2_t>, serial,
                    nk_dots_pack_size_e3m2_serial, nk_dots_pack_e3m2_serial,
                    with_workspace(nk_euclideans_packed_e3m2_serial, nk_euclideans_packed_workspace_e3m2_serial));
    run_kernel_case("nk_euclideans_packed_e2m3_serial", test_euclideans_packed<e2m3_t>, serial,
                    nk_dots_pack_size_e2m3_serial, nk_dots_pack_e2m3_serial,
                    with_workspace(nk_euclideans_packed_e2m3_serial, nk_euclideans_packed_workspace_e2m3_serial));
    run_kernel_case("nk_euclideans_packed_e2m1_serial", test_euclideans_packed<e2m1x2_t>, serial,
                    nk_dots_pack_size_e2m1_serial, nk_dots_pack_e2m1_serial,
                    with_workspace(nk_euclideans_packed_e2m1_serial, nk_euclideans_packed_workspace_e2m1_serial));
    run_kernel_case("nk_euclideans_packed_i8_serial", test_euclideans_packed<i8_t>, serial, nk_dots_pack_size_i8_serial,
                    nk_dots_pack_i8_serial,
                    with_workspace(nk_euclideans_packed_i8_serial, nk_euclideans_packed_workspace_i8_serial));
    run_kernel_case("nk_euclideans_packed_i4_serial", test_euclideans_packed<i4x2_t>, serial,
                    nk_dots_pack_size_i4_serial, nk_dots_pack_i4_serial,
                    with_workspace(nk_euclideans_packed_i4_serial, nk_euclideans_packed_workspace_i4_serial));
    run_kernel_case("nk_euclideans_packed_u8_serial", test_euclideans_packed<u8_t>, serial, nk_dots_pack_size_u8_serial,
                    nk_dots_pack_u8_serial,
                    with_workspace(nk_euclideans_packed_u8_serial, nk_euclideans_packed_workspace_u8_serial));
    run_kernel_case("nk_euclideans_packed_u4_serial", test_euclideans_packed<u4x2_t>, serial,
                    nk_dots_pack_size_u4_serial, nk_dots_pack_u4_serial,
                    with_workspace(nk_euclideans_packed_u4_serial, nk_euclideans_packed_workspace_u4_serial));

    run_kernel_case("nk_euclideans_symmetric_e5m2_serial", test_euclideans_symmetric<e5m2_t>, serial,
                    with_workspace(nk_euclideans_symmetric_e5m2_serial, nk_euclideans_symmetric_workspace_e5m2_serial));
    run_kernel_case("nk_euclideans_symmetric_e3m2_serial", test_euclideans_symmetric<e3m2_t>, serial,
                    with_workspace(nk_euclideans_symmetric_e3m2_serial, nk_euclideans_symmetric_workspace_e3m2_serial));
    run_kernel_case("nk_euclideans_symmetric_e2m3_serial", test_euclideans_symmetric<e2m3_t>, serial,
                    with_workspace(nk_euclideans_symmetric_e2m3_serial, nk_euclideans_symmetric_workspace_e2m3_serial));
    run_kernel_case("nk_euclideans_symmetric_e2m1_serial", test_euclideans_symmetric<e2m1x2_t>, serial,
                    with_workspace(nk_euclideans_symmetric_e2m1_serial, nk_euclideans_symmetric_workspace_e2m1_serial));
    run_kernel_case("nk_euclideans_symmetric_i8_serial", test_euclideans_symmetric<i8_t>, serial,
                    with_workspace(nk_euclideans_symmetric_i8_serial, nk_euclideans_symmetric_workspace_i8_serial));
    run_kernel_case("nk_euclideans_symmetric_i4_serial", test_euclideans_symmetric<i4x2_t>, serial,
                    with_workspace(nk_euclideans_symmetric_i4_serial, nk_euclideans_symmetric_workspace_i4_serial));
    run_kernel_case("nk_euclideans_symmetric_u8_serial", test_euclideans_symmetric<u8_t>, serial,
                    with_workspace(nk_euclideans_symmetric_u8_serial, nk_euclideans_symmetric_workspace_u8_serial));
    run_kernel_case("nk_euclideans_symmetric_u4_serial", test_euclideans_symmetric<u4x2_t>, serial,
                    with_workspace(nk_euclideans_symmetric_u4_serial, nk_euclideans_symmetric_workspace_u4_serial));

    run_kernel_case("nk_attention_append_bf16_serial", test_attention_append<bf16_t>, serial,
                    nk_attention_pack_size_bf16_serial, nk_attention_packed_shape_bf16_serial,
                    nk_attention_pack_bf16_serial, nk_attention_append_bf16_serial);
    run_kernel_case("nk_attention_append_f16_serial", test_attention_append<f16_t>, serial,
                    nk_attention_pack_size_f16_serial, nk_attention_packed_shape_f16_serial,
                    nk_attention_pack_f16_serial, nk_attention_append_f16_serial);
    run_kernel_case("nk_attention_append_e4m3_serial", test_attention_append<e4m3_t>, serial,
                    nk_attention_pack_size_e4m3_serial, nk_attention_packed_shape_e4m3_serial,
                    nk_attention_pack_e4m3_serial, nk_attention_append_e4m3_serial);
    run_kernel_case("nk_attention_append_i8_serial", test_attention_append<i8_t>, serial,
                    nk_attention_pack_size_i8_serial, nk_attention_packed_shape_i8_serial, nk_attention_pack_i8_serial,
                    nk_attention_append_i8_serial);
    run_kernel_case("nk_attention_append_nvfp4_serial", test_attention_append<nvfp4_t>, serial,
                    nk_attention_pack_size_nvfp4_serial, nk_attention_packed_shape_nvfp4_serial,
                    nk_attention_pack_nvfp4_serial, nk_attention_append_nvfp4_serial);
    run_kernel_case("nk_attention_append_mxfp4_serial", test_attention_append<mxfp4_t>, serial,
                    nk_attention_pack_size_mxfp4_serial, nk_attention_packed_shape_mxfp4_serial,
                    nk_attention_pack_mxfp4_serial, nk_attention_append_mxfp4_serial);
    run_kernel_case("nk_attention_append_mxfp6e2m3_serial", test_attention_append<mxfp6e2m3_t>, serial,
                    nk_attention_pack_size_mxfp6e2m3_serial, nk_attention_packed_shape_mxfp6e2m3_serial,
                    nk_attention_pack_mxfp6e2m3_serial, nk_attention_append_mxfp6e2m3_serial);
    run_kernel_case("nk_attention_append_mxfp6e3m2_serial", test_attention_append<mxfp6e3m2_t>, serial,
                    nk_attention_pack_size_mxfp6e3m2_serial, nk_attention_packed_shape_mxfp6e3m2_serial,
                    nk_attention_pack_mxfp6e3m2_serial, nk_attention_append_mxfp6e3m2_serial);
    run_kernel_case("nk_attention_append_mxfp8e4m3_serial", test_attention_append<mxfp8e4m3_t>, serial,
                    nk_attention_pack_size_mxfp8e4m3_serial, nk_attention_packed_shape_mxfp8e4m3_serial,
                    nk_attention_pack_mxfp8e4m3_serial, nk_attention_append_mxfp8e4m3_serial);
    run_kernel_case("nk_attention_append_mxfp8e5m2_serial", test_attention_append<mxfp8e5m2_t>, serial,
                    nk_attention_pack_size_mxfp8e5m2_serial, nk_attention_packed_shape_mxfp8e5m2_serial,
                    nk_attention_pack_mxfp8e5m2_serial, nk_attention_append_mxfp8e5m2_serial);
    run_kernel_case("nk_attention_packed_bf16_serial", test_attention_packed<bf16_t>, serial,
                    nk_attention_pack_size_bf16_serial, nk_attention_pack_bf16_serial,
                    with_workspace(nk_attention_packed_bf16_serial, nk_attention_packed_workspace_bf16_serial));
    run_kernel_case("nk_attention_packed_f16_serial", test_attention_packed<f16_t>, serial,
                    nk_attention_pack_size_f16_serial, nk_attention_pack_f16_serial,
                    with_workspace(nk_attention_packed_f16_serial, nk_attention_packed_workspace_f16_serial));
    run_kernel_case("nk_attention_packed_e4m3_serial", test_attention_packed<e4m3_t>, serial,
                    nk_attention_pack_size_e4m3_serial, nk_attention_pack_e4m3_serial,
                    with_workspace(nk_attention_packed_e4m3_serial, nk_attention_packed_workspace_e4m3_serial));
    run_kernel_case("nk_attention_packed_i8_serial", test_attention_packed<i8_t>, serial,
                    nk_attention_pack_size_i8_serial, nk_attention_pack_i8_serial,
                    with_workspace(nk_attention_packed_i8_serial, nk_attention_packed_workspace_i8_serial));
    run_kernel_case("nk_attention_packed_nvfp4_serial", test_attention_packed<nvfp4_t>, serial,
                    nk_attention_pack_size_nvfp4_serial, nk_attention_pack_nvfp4_serial,
                    with_workspace(nk_attention_packed_nvfp4_serial, nk_attention_packed_workspace_nvfp4_serial));
    run_kernel_case("nk_attention_packed_mxfp4_serial", test_attention_packed<mxfp4_t>, serial,
                    nk_attention_pack_size_mxfp4_serial, nk_attention_pack_mxfp4_serial,
                    with_workspace(nk_attention_packed_mxfp4_serial, nk_attention_packed_workspace_mxfp4_serial));
    run_kernel_case(
        "nk_attention_packed_mxfp6e2m3_serial", test_attention_packed<mxfp6e2m3_t>, serial,
        nk_attention_pack_size_mxfp6e2m3_serial, nk_attention_pack_mxfp6e2m3_serial,
        with_workspace(nk_attention_packed_mxfp6e2m3_serial, nk_attention_packed_workspace_mxfp6e2m3_serial));
    run_kernel_case(
        "nk_attention_packed_mxfp6e3m2_serial", test_attention_packed<mxfp6e3m2_t>, serial,
        nk_attention_pack_size_mxfp6e3m2_serial, nk_attention_pack_mxfp6e3m2_serial,
        with_workspace(nk_attention_packed_mxfp6e3m2_serial, nk_attention_packed_workspace_mxfp6e3m2_serial));
    run_kernel_case(
        "nk_attention_packed_mxfp8e4m3_serial", test_attention_packed<mxfp8e4m3_t>, serial,
        nk_attention_pack_size_mxfp8e4m3_serial, nk_attention_pack_mxfp8e4m3_serial,
        with_workspace(nk_attention_packed_mxfp8e4m3_serial, nk_attention_packed_workspace_mxfp8e4m3_serial));
    run_kernel_case(
        "nk_attention_packed_mxfp8e5m2_serial", test_attention_packed<mxfp8e5m2_t>, serial,
        nk_attention_pack_size_mxfp8e5m2_serial, nk_attention_pack_mxfp8e5m2_serial,
        with_workspace(nk_attention_packed_mxfp8e5m2_serial, nk_attention_packed_workspace_mxfp8e5m2_serial));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_serial", test_attention_packed_gradients<bf16_t>, serial,
        nk_attention_pack_size_bf16_serial, nk_attention_pack_bf16_serial,
        with_workspace(nk_attention_packed_gradients_bf16_serial, nk_attention_packed_gradients_workspace_bf16_serial));
    run_kernel_case("nk_attention_packed_gradients_nvfp4_serial", test_attention_packed_gradients<nvfp4_t>, serial,
                    nk_attention_pack_size_nvfp4_serial, nk_attention_pack_nvfp4_serial,
                    with_workspace(nk_attention_packed_gradients_nvfp4_serial,
                                   nk_attention_packed_gradients_workspace_nvfp4_serial));
    run_kernel_case("nk_attention_packed_gradients_mxfp4_serial", test_attention_packed_gradients<mxfp4_t>, serial,
                    nk_attention_pack_size_mxfp4_serial, nk_attention_pack_mxfp4_serial,
                    with_workspace(nk_attention_packed_gradients_mxfp4_serial,
                                   nk_attention_packed_gradients_workspace_mxfp4_serial));
    run_kernel_case("nk_attention_packed_gradients_mxfp6e2m3_serial", test_attention_packed_gradients<mxfp6e2m3_t>,
                    serial, nk_attention_pack_size_mxfp6e2m3_serial, nk_attention_pack_mxfp6e2m3_serial,
                    with_workspace(nk_attention_packed_gradients_mxfp6e2m3_serial,
                                   nk_attention_packed_gradients_workspace_mxfp6e2m3_serial));
    run_kernel_case("nk_attention_packed_gradients_mxfp6e3m2_serial", test_attention_packed_gradients<mxfp6e3m2_t>,
                    serial, nk_attention_pack_size_mxfp6e3m2_serial, nk_attention_pack_mxfp6e3m2_serial,
                    with_workspace(nk_attention_packed_gradients_mxfp6e3m2_serial,
                                   nk_attention_packed_gradients_workspace_mxfp6e3m2_serial));
    run_kernel_case("nk_attention_packed_gradients_mxfp8e4m3_serial", test_attention_packed_gradients<mxfp8e4m3_t>,
                    serial, nk_attention_pack_size_mxfp8e4m3_serial, nk_attention_pack_mxfp8e4m3_serial,
                    with_workspace(nk_attention_packed_gradients_mxfp8e4m3_serial,
                                   nk_attention_packed_gradients_workspace_mxfp8e4m3_serial));
    run_kernel_case("nk_attention_packed_gradients_mxfp8e5m2_serial", test_attention_packed_gradients<mxfp8e5m2_t>,
                    serial, nk_attention_pack_size_mxfp8e5m2_serial, nk_attention_pack_mxfp8e5m2_serial,
                    with_workspace(nk_attention_packed_gradients_mxfp8e5m2_serial,
                                   nk_attention_packed_gradients_workspace_mxfp8e5m2_serial));
    run_kernel_case("nk_attention_rope_f32_serial", test_attention_rope<f32_t>, serial, nk_attention_rope_f32_serial);
    run_kernel_case("nk_attention_rope_bf16_serial", test_attention_rope<bf16_t>, serial,
                    nk_attention_rope_bf16_serial);
    run_kernel_case("nk_attention_rope_e4m3_serial", test_attention_rope<e4m3_t>, serial,
                    nk_attention_rope_e4m3_serial);
}

} // namespace ashvardanian::numkong::test
