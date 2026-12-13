/**
 *  @file test/cross_wasm.cpp
 *  @author Ash Vardanian
 *  @date March 5, 2026
 *  @brief Batch operation tests - WASM ISA family.
 *
 *  The strict capability carries the bf16, i8, u8 and u1 GEMMs and the packing routines shared by
 *  every module; the relaxed one carries every other dtype and its own bf16, i8 and u8 twins.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp"
#include "cross.hpp"

namespace ashvardanian::numkong::test {

void run_cross_wasm_cases() {
#if NUMKONG_TARGET_V128RELAXED
    auto const v128relaxed = nk_cap_v128relaxed_k;
    run_kernel_case("nk_dots_packed_f64_v128relaxed", test_dots_packed<f64_t>, v128relaxed,
                    nk_dots_pack_size_f64_v128relaxed, nk_dots_pack_f64_v128relaxed,
                    with_workspace(nk_dots_packed_f64_v128relaxed, nk_dots_packed_workspace_f64_v128relaxed));
    run_kernel_case("nk_dots_pack_f64_v128relaxed", test_dots_pack_layout<f64_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_f64_v128relaxed, nk_dots_packed_shape_f64_v128relaxed,
                    nk_dots_pack_f64_v128relaxed);
    run_kernel_case("nk_dots_packed_f32_v128relaxed", test_dots_packed<f32_t>, v128relaxed,
                    nk_dots_pack_size_f32_v128relaxed, nk_dots_pack_f32_v128relaxed,
                    with_workspace(nk_dots_packed_f32_v128relaxed, nk_dots_packed_workspace_f32_v128relaxed),
                    nk_dots_pack_transposed_f32_v128relaxed, nk_dots_packed_shape_f32_v128relaxed,
                    nk_angulars_packed_f32_v128relaxed);
    run_kernel_case("nk_dots_pack_f32_v128relaxed", test_dots_pack_layout<f32_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_f32_v128relaxed, nk_dots_packed_shape_f32_v128relaxed,
                    nk_dots_pack_f32_v128relaxed);
    run_kernel_case("nk_dots_packed_bf16_v128relaxed", test_dots_packed<bf16_t>, v128relaxed,
                    nk_dots_pack_size_bf16_v128relaxed, nk_dots_pack_bf16_v128relaxed,
                    with_workspace(nk_dots_packed_bf16_v128relaxed, nk_dots_packed_workspace_bf16_v128relaxed),
                    nk_dots_pack_transposed_bf16_v128relaxed, nk_dots_packed_shape_bf16_v128relaxed,
                    nk_angulars_packed_bf16_v128relaxed);
    run_kernel_case("nk_dots_pack_bf16_v128relaxed", test_dots_pack_layout<bf16_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_bf16_v128relaxed, nk_dots_packed_shape_bf16_v128relaxed,
                    nk_dots_pack_bf16_v128relaxed);
    run_kernel_case("nk_dots_packed_f16_v128relaxed", test_dots_packed<f16_t>, v128relaxed,
                    nk_dots_pack_size_f16_v128relaxed, nk_dots_pack_f16_v128relaxed,
                    with_workspace(nk_dots_packed_f16_v128relaxed, nk_dots_packed_workspace_f16_v128relaxed),
                    nk_dots_pack_transposed_f16_v128relaxed, nk_dots_packed_shape_f16_v128relaxed,
                    nk_angulars_packed_f16_v128relaxed);
    run_kernel_case("nk_dots_pack_f16_v128relaxed", test_dots_pack_layout<f16_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_f16_v128relaxed, nk_dots_packed_shape_f16_v128relaxed,
                    nk_dots_pack_f16_v128relaxed);
    run_kernel_case("nk_dots_packed_e5m2_v128relaxed", test_dots_packed<e5m2_t>, v128relaxed,
                    nk_dots_pack_size_e5m2_v128relaxed, nk_dots_pack_e5m2_v128relaxed,
                    with_workspace(nk_dots_packed_e5m2_v128relaxed, nk_dots_packed_workspace_e5m2_v128relaxed));
    run_kernel_case("nk_dots_pack_e5m2_v128relaxed", test_dots_pack_layout<e5m2_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_e5m2_v128relaxed, nk_dots_packed_shape_e5m2_v128relaxed,
                    nk_dots_pack_e5m2_v128relaxed);
    run_kernel_case("nk_dots_packed_e4m3_v128relaxed", test_dots_packed<e4m3_t>, v128relaxed,
                    nk_dots_pack_size_e4m3_v128relaxed, nk_dots_pack_e4m3_v128relaxed,
                    with_workspace(nk_dots_packed_e4m3_v128relaxed, nk_dots_packed_workspace_e4m3_v128relaxed));
    run_kernel_case("nk_dots_pack_e4m3_v128relaxed", test_dots_pack_layout<e4m3_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_e4m3_v128relaxed, nk_dots_packed_shape_e4m3_v128relaxed,
                    nk_dots_pack_e4m3_v128relaxed);
    run_kernel_case("nk_dots_packed_e3m2_v128relaxed", test_dots_packed<e3m2_t>, v128relaxed,
                    nk_dots_pack_size_e3m2_v128relaxed, nk_dots_pack_e3m2_v128relaxed,
                    with_workspace(nk_dots_packed_e3m2_v128relaxed, nk_dots_packed_workspace_e3m2_v128relaxed));
    run_kernel_case("nk_dots_pack_e3m2_v128relaxed", test_dots_pack_layout<e3m2_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_e3m2_v128relaxed, nk_dots_packed_shape_e3m2_v128relaxed,
                    nk_dots_pack_e3m2_v128relaxed);
    run_kernel_case("nk_dots_packed_e2m3_v128relaxed", test_dots_packed<e2m3_t>, v128relaxed,
                    nk_dots_pack_size_e2m3_v128relaxed, nk_dots_pack_e2m3_v128relaxed,
                    with_workspace(nk_dots_packed_e2m3_v128relaxed, nk_dots_packed_workspace_e2m3_v128relaxed));
    run_kernel_case("nk_dots_pack_e2m3_v128relaxed", test_dots_pack_layout<e2m3_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_e2m3_v128relaxed, nk_dots_packed_shape_e2m3_v128relaxed,
                    nk_dots_pack_e2m3_v128relaxed);
    run_kernel_case("nk_dots_packed_e2m1_v128relaxed", test_dots_packed<e2m1x2_t>, v128relaxed,
                    nk_dots_pack_size_e2m1_v128relaxed, nk_dots_pack_e2m1_v128relaxed,
                    with_workspace(nk_dots_packed_e2m1_v128relaxed, nk_dots_packed_workspace_e2m1_v128relaxed));
    run_kernel_case("nk_dots_packed_nvfp4_v128relaxed", test_dots_packed<nvfp4_t>, v128relaxed,
                    nk_dots_pack_size_nvfp4_v128relaxed, nk_dots_pack_nvfp4_v128relaxed,
                    with_workspace(nk_dots_packed_nvfp4_v128relaxed, nk_dots_packed_workspace_nvfp4_v128relaxed));
    run_kernel_case("nk_dots_pack_e2m1_v128relaxed", test_dots_pack_layout<e2m1x2_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_e2m1_v128relaxed, nk_dots_packed_shape_e2m1_v128relaxed,
                    nk_dots_pack_e2m1_v128relaxed);
    run_kernel_case("nk_dots_pack_nvfp4_v128relaxed", test_dots_pack_layout<nvfp4_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_nvfp4_v128relaxed, nk_dots_packed_shape_nvfp4_v128relaxed,
                    nk_dots_pack_nvfp4_v128relaxed);
    run_kernel_case("nk_dots_packed_i8_v128relaxed", test_dots_packed<i8_t>, v128relaxed,
                    nk_dots_pack_size_i8_v128relaxed, nk_dots_pack_i8_v128relaxed,
                    with_workspace(nk_dots_packed_i8_v128relaxed, nk_dots_packed_workspace_i8_v128relaxed));
    run_kernel_case("nk_dots_pack_i8_v128relaxed", test_dots_pack_layout<i8_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_i8_v128relaxed, nk_dots_packed_shape_i8_v128relaxed, nk_dots_pack_i8_v128relaxed);
    run_kernel_case("nk_dots_packed_i4_v128relaxed", test_dots_packed<i4x2_t>, v128relaxed,
                    nk_dots_pack_size_i4_v128relaxed, nk_dots_pack_i4_v128relaxed,
                    with_workspace(nk_dots_packed_i4_v128relaxed, nk_dots_packed_workspace_i4_v128relaxed));
    run_kernel_case("nk_dots_pack_i4_v128relaxed", test_dots_pack_layout<i4x2_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_i4_v128relaxed, nk_dots_packed_shape_i4_v128relaxed, nk_dots_pack_i4_v128relaxed);
    run_kernel_case("nk_dots_packed_u8_v128relaxed", test_dots_packed<u8_t>, v128relaxed,
                    nk_dots_pack_size_u8_v128relaxed, nk_dots_pack_u8_v128relaxed,
                    with_workspace(nk_dots_packed_u8_v128relaxed, nk_dots_packed_workspace_u8_v128relaxed));
    run_kernel_case("nk_dots_pack_u8_v128relaxed", test_dots_pack_layout<u8_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_u8_v128relaxed, nk_dots_packed_shape_u8_v128relaxed, nk_dots_pack_u8_v128relaxed);
    run_kernel_case("nk_dots_packed_u4_v128relaxed", test_dots_packed<u4x2_t>, v128relaxed,
                    nk_dots_pack_size_u4_v128relaxed, nk_dots_pack_u4_v128relaxed,
                    with_workspace(nk_dots_packed_u4_v128relaxed, nk_dots_packed_workspace_u4_v128relaxed));
    run_kernel_case("nk_dots_pack_u4_v128relaxed", test_dots_pack_layout<u4x2_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_u4_v128relaxed, nk_dots_packed_shape_u4_v128relaxed, nk_dots_pack_u4_v128relaxed);

    run_kernel_case("nk_dots_symmetric_f64_v128relaxed", test_dots_symmetric<f64_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_f64_v128relaxed, nk_dots_symmetric_workspace_f64_v128relaxed));
    run_kernel_case("nk_dots_symmetric_f32_v128relaxed", test_dots_symmetric<f32_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_f32_v128relaxed, nk_dots_symmetric_workspace_f32_v128relaxed));
    run_kernel_case("nk_dots_symmetric_bf16_v128relaxed", test_dots_symmetric<bf16_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_bf16_v128relaxed, nk_dots_symmetric_workspace_bf16_v128relaxed));
    run_kernel_case("nk_dots_symmetric_f16_v128relaxed", test_dots_symmetric<f16_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_f16_v128relaxed, nk_dots_symmetric_workspace_f16_v128relaxed));
    run_kernel_case("nk_dots_symmetric_e5m2_v128relaxed", test_dots_symmetric<e5m2_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_e5m2_v128relaxed, nk_dots_symmetric_workspace_e5m2_v128relaxed));
    run_kernel_case("nk_dots_symmetric_e4m3_v128relaxed", test_dots_symmetric<e4m3_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_e4m3_v128relaxed, nk_dots_symmetric_workspace_e4m3_v128relaxed));
    run_kernel_case("nk_dots_symmetric_e3m2_v128relaxed", test_dots_symmetric<e3m2_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_e3m2_v128relaxed, nk_dots_symmetric_workspace_e3m2_v128relaxed));
    run_kernel_case("nk_dots_symmetric_e2m3_v128relaxed", test_dots_symmetric<e2m3_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_e2m3_v128relaxed, nk_dots_symmetric_workspace_e2m3_v128relaxed));
    run_kernel_case("nk_dots_symmetric_e2m1_v128relaxed", test_dots_symmetric<e2m1x2_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_e2m1_v128relaxed, nk_dots_symmetric_workspace_e2m1_v128relaxed));
    run_kernel_case("nk_dots_symmetric_nvfp4_v128relaxed", test_dots_symmetric<nvfp4_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_nvfp4_v128relaxed, nk_dots_symmetric_workspace_nvfp4_v128relaxed));
    run_kernel_case("nk_dots_symmetric_i8_v128relaxed", test_dots_symmetric<i8_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_i8_v128relaxed, nk_dots_symmetric_workspace_i8_v128relaxed));
    run_kernel_case("nk_dots_symmetric_i4_v128relaxed", test_dots_symmetric<i4x2_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_i4_v128relaxed, nk_dots_symmetric_workspace_i4_v128relaxed));
    run_kernel_case("nk_dots_symmetric_u8_v128relaxed", test_dots_symmetric<u8_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_u8_v128relaxed, nk_dots_symmetric_workspace_u8_v128relaxed));
    run_kernel_case("nk_dots_symmetric_u4_v128relaxed", test_dots_symmetric<u4x2_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_u4_v128relaxed, nk_dots_symmetric_workspace_u4_v128relaxed));

    run_kernel_case("nk_angulars_packed_f64_v128relaxed", test_angulars_packed<f64_t>, v128relaxed,
                    nk_dots_pack_size_f64_v128relaxed, nk_dots_pack_f64_v128relaxed,
                    with_workspace(nk_angulars_packed_f64_v128relaxed, nk_angulars_packed_workspace_f64_v128relaxed));
    run_kernel_case("nk_angulars_packed_f32_v128relaxed", test_angulars_packed<f32_t>, v128relaxed,
                    nk_dots_pack_size_f32_v128relaxed, nk_dots_pack_f32_v128relaxed,
                    with_workspace(nk_angulars_packed_f32_v128relaxed, nk_angulars_packed_workspace_f32_v128relaxed));
    run_kernel_case("nk_angulars_packed_bf16_v128relaxed", test_angulars_packed<bf16_t>, v128relaxed,
                    nk_dots_pack_size_bf16_v128relaxed, nk_dots_pack_bf16_v128relaxed,
                    with_workspace(nk_angulars_packed_bf16_v128relaxed, nk_angulars_packed_workspace_bf16_v128relaxed));
    run_kernel_case("nk_angulars_packed_f16_v128relaxed", test_angulars_packed<f16_t>, v128relaxed,
                    nk_dots_pack_size_f16_v128relaxed, nk_dots_pack_f16_v128relaxed,
                    with_workspace(nk_angulars_packed_f16_v128relaxed, nk_angulars_packed_workspace_f16_v128relaxed));
    run_kernel_case("nk_angulars_packed_e5m2_v128relaxed", test_angulars_packed<e5m2_t>, v128relaxed,
                    nk_dots_pack_size_e5m2_v128relaxed, nk_dots_pack_e5m2_v128relaxed,
                    with_workspace(nk_angulars_packed_e5m2_v128relaxed, nk_angulars_packed_workspace_e5m2_v128relaxed));
    run_kernel_case("nk_angulars_packed_e4m3_v128relaxed", test_angulars_packed<e4m3_t>, v128relaxed,
                    nk_dots_pack_size_e4m3_v128relaxed, nk_dots_pack_e4m3_v128relaxed,
                    with_workspace(nk_angulars_packed_e4m3_v128relaxed, nk_angulars_packed_workspace_e4m3_v128relaxed));
    run_kernel_case("nk_angulars_packed_e3m2_v128relaxed", test_angulars_packed<e3m2_t>, v128relaxed,
                    nk_dots_pack_size_e3m2_v128relaxed, nk_dots_pack_e3m2_v128relaxed,
                    with_workspace(nk_angulars_packed_e3m2_v128relaxed, nk_angulars_packed_workspace_e3m2_v128relaxed));
    run_kernel_case("nk_angulars_packed_e2m3_v128relaxed", test_angulars_packed<e2m3_t>, v128relaxed,
                    nk_dots_pack_size_e2m3_v128relaxed, nk_dots_pack_e2m3_v128relaxed,
                    with_workspace(nk_angulars_packed_e2m3_v128relaxed, nk_angulars_packed_workspace_e2m3_v128relaxed));
    run_kernel_case("nk_angulars_packed_e2m1_v128relaxed", test_angulars_packed<e2m1x2_t>, v128relaxed,
                    nk_dots_pack_size_e2m1_v128relaxed, nk_dots_pack_e2m1_v128relaxed,
                    with_workspace(nk_angulars_packed_e2m1_v128relaxed, nk_angulars_packed_workspace_e2m1_v128relaxed));
    run_kernel_case(
        "nk_angulars_packed_nvfp4_v128relaxed", test_angulars_packed<nvfp4_t>, v128relaxed,
        nk_dots_pack_size_nvfp4_v128relaxed, nk_dots_pack_nvfp4_v128relaxed,
        with_workspace(nk_angulars_packed_nvfp4_v128relaxed, nk_angulars_packed_workspace_nvfp4_v128relaxed));
    run_kernel_case("nk_angulars_packed_i8_v128relaxed", test_angulars_packed<i8_t>, v128relaxed,
                    nk_dots_pack_size_i8_v128relaxed, nk_dots_pack_i8_v128relaxed,
                    with_workspace(nk_angulars_packed_i8_v128relaxed, nk_angulars_packed_workspace_i8_v128relaxed));
    run_kernel_case("nk_angulars_packed_i4_v128relaxed", test_angulars_packed<i4x2_t>, v128relaxed,
                    nk_dots_pack_size_i4_v128relaxed, nk_dots_pack_i4_v128relaxed,
                    with_workspace(nk_angulars_packed_i4_v128relaxed, nk_angulars_packed_workspace_i4_v128relaxed));
    run_kernel_case("nk_angulars_packed_u8_v128relaxed", test_angulars_packed<u8_t>, v128relaxed,
                    nk_dots_pack_size_u8_v128relaxed, nk_dots_pack_u8_v128relaxed,
                    with_workspace(nk_angulars_packed_u8_v128relaxed, nk_angulars_packed_workspace_u8_v128relaxed));
    run_kernel_case("nk_angulars_packed_u4_v128relaxed", test_angulars_packed<u4x2_t>, v128relaxed,
                    nk_dots_pack_size_u4_v128relaxed, nk_dots_pack_u4_v128relaxed,
                    with_workspace(nk_angulars_packed_u4_v128relaxed, nk_angulars_packed_workspace_u4_v128relaxed));

    run_kernel_case(
        "nk_angulars_symmetric_f64_v128relaxed", test_angulars_symmetric<f64_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_f64_v128relaxed, nk_angulars_symmetric_workspace_f64_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_f32_v128relaxed", test_angulars_symmetric<f32_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_f32_v128relaxed, nk_angulars_symmetric_workspace_f32_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_bf16_v128relaxed", test_angulars_symmetric<bf16_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_bf16_v128relaxed, nk_angulars_symmetric_workspace_bf16_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_f16_v128relaxed", test_angulars_symmetric<f16_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_f16_v128relaxed, nk_angulars_symmetric_workspace_f16_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_e5m2_v128relaxed", test_angulars_symmetric<e5m2_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_e5m2_v128relaxed, nk_angulars_symmetric_workspace_e5m2_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_e4m3_v128relaxed", test_angulars_symmetric<e4m3_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_e4m3_v128relaxed, nk_angulars_symmetric_workspace_e4m3_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_e3m2_v128relaxed", test_angulars_symmetric<e3m2_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_e3m2_v128relaxed, nk_angulars_symmetric_workspace_e3m2_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_e2m3_v128relaxed", test_angulars_symmetric<e2m3_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_e2m3_v128relaxed, nk_angulars_symmetric_workspace_e2m3_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_e2m1_v128relaxed", test_angulars_symmetric<e2m1x2_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_e2m1_v128relaxed, nk_angulars_symmetric_workspace_e2m1_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_nvfp4_v128relaxed", test_angulars_symmetric<nvfp4_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_nvfp4_v128relaxed, nk_angulars_symmetric_workspace_nvfp4_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_i8_v128relaxed", test_angulars_symmetric<i8_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_i8_v128relaxed, nk_angulars_symmetric_workspace_i8_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_i4_v128relaxed", test_angulars_symmetric<i4x2_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_i4_v128relaxed, nk_angulars_symmetric_workspace_i4_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_u8_v128relaxed", test_angulars_symmetric<u8_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_u8_v128relaxed, nk_angulars_symmetric_workspace_u8_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_u4_v128relaxed", test_angulars_symmetric<u4x2_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_u4_v128relaxed, nk_angulars_symmetric_workspace_u4_v128relaxed));

    run_kernel_case(
        "nk_euclideans_packed_f64_v128relaxed", test_euclideans_packed<f64_t>, v128relaxed,
        nk_dots_pack_size_f64_v128relaxed, nk_dots_pack_f64_v128relaxed,
        with_workspace(nk_euclideans_packed_f64_v128relaxed, nk_euclideans_packed_workspace_f64_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_f32_v128relaxed", test_euclideans_packed<f32_t>, v128relaxed,
        nk_dots_pack_size_f32_v128relaxed, nk_dots_pack_f32_v128relaxed,
        with_workspace(nk_euclideans_packed_f32_v128relaxed, nk_euclideans_packed_workspace_f32_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_bf16_v128relaxed", test_euclideans_packed<bf16_t>, v128relaxed,
        nk_dots_pack_size_bf16_v128relaxed, nk_dots_pack_bf16_v128relaxed,
        with_workspace(nk_euclideans_packed_bf16_v128relaxed, nk_euclideans_packed_workspace_bf16_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_f16_v128relaxed", test_euclideans_packed<f16_t>, v128relaxed,
        nk_dots_pack_size_f16_v128relaxed, nk_dots_pack_f16_v128relaxed,
        with_workspace(nk_euclideans_packed_f16_v128relaxed, nk_euclideans_packed_workspace_f16_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_e5m2_v128relaxed", test_euclideans_packed<e5m2_t>, v128relaxed,
        nk_dots_pack_size_e5m2_v128relaxed, nk_dots_pack_e5m2_v128relaxed,
        with_workspace(nk_euclideans_packed_e5m2_v128relaxed, nk_euclideans_packed_workspace_e5m2_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_e4m3_v128relaxed", test_euclideans_packed<e4m3_t>, v128relaxed,
        nk_dots_pack_size_e4m3_v128relaxed, nk_dots_pack_e4m3_v128relaxed,
        with_workspace(nk_euclideans_packed_e4m3_v128relaxed, nk_euclideans_packed_workspace_e4m3_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_e3m2_v128relaxed", test_euclideans_packed<e3m2_t>, v128relaxed,
        nk_dots_pack_size_e3m2_v128relaxed, nk_dots_pack_e3m2_v128relaxed,
        with_workspace(nk_euclideans_packed_e3m2_v128relaxed, nk_euclideans_packed_workspace_e3m2_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_e2m3_v128relaxed", test_euclideans_packed<e2m3_t>, v128relaxed,
        nk_dots_pack_size_e2m3_v128relaxed, nk_dots_pack_e2m3_v128relaxed,
        with_workspace(nk_euclideans_packed_e2m3_v128relaxed, nk_euclideans_packed_workspace_e2m3_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_e2m1_v128relaxed", test_euclideans_packed<e2m1x2_t>, v128relaxed,
        nk_dots_pack_size_e2m1_v128relaxed, nk_dots_pack_e2m1_v128relaxed,
        with_workspace(nk_euclideans_packed_e2m1_v128relaxed, nk_euclideans_packed_workspace_e2m1_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_nvfp4_v128relaxed", test_euclideans_packed<nvfp4_t>, v128relaxed,
        nk_dots_pack_size_nvfp4_v128relaxed, nk_dots_pack_nvfp4_v128relaxed,
        with_workspace(nk_euclideans_packed_nvfp4_v128relaxed, nk_euclideans_packed_workspace_nvfp4_v128relaxed));
    run_kernel_case("nk_euclideans_packed_i8_v128relaxed", test_euclideans_packed<i8_t>, v128relaxed,
                    nk_dots_pack_size_i8_v128relaxed, nk_dots_pack_i8_v128relaxed,
                    with_workspace(nk_euclideans_packed_i8_v128relaxed, nk_euclideans_packed_workspace_i8_v128relaxed));
    run_kernel_case("nk_euclideans_packed_i4_v128relaxed", test_euclideans_packed<i4x2_t>, v128relaxed,
                    nk_dots_pack_size_i4_v128relaxed, nk_dots_pack_i4_v128relaxed,
                    with_workspace(nk_euclideans_packed_i4_v128relaxed, nk_euclideans_packed_workspace_i4_v128relaxed));
    run_kernel_case("nk_euclideans_packed_u8_v128relaxed", test_euclideans_packed<u8_t>, v128relaxed,
                    nk_dots_pack_size_u8_v128relaxed, nk_dots_pack_u8_v128relaxed,
                    with_workspace(nk_euclideans_packed_u8_v128relaxed, nk_euclideans_packed_workspace_u8_v128relaxed));
    run_kernel_case("nk_euclideans_packed_u4_v128relaxed", test_euclideans_packed<u4x2_t>, v128relaxed,
                    nk_dots_pack_size_u4_v128relaxed, nk_dots_pack_u4_v128relaxed,
                    with_workspace(nk_euclideans_packed_u4_v128relaxed, nk_euclideans_packed_workspace_u4_v128relaxed));

    run_kernel_case(
        "nk_euclideans_symmetric_f64_v128relaxed", test_euclideans_symmetric<f64_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_f64_v128relaxed, nk_euclideans_symmetric_workspace_f64_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_f32_v128relaxed", test_euclideans_symmetric<f32_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_f32_v128relaxed, nk_euclideans_symmetric_workspace_f32_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_bf16_v128relaxed", test_euclideans_symmetric<bf16_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_bf16_v128relaxed, nk_euclideans_symmetric_workspace_bf16_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_f16_v128relaxed", test_euclideans_symmetric<f16_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_f16_v128relaxed, nk_euclideans_symmetric_workspace_f16_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_e5m2_v128relaxed", test_euclideans_symmetric<e5m2_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_e5m2_v128relaxed, nk_euclideans_symmetric_workspace_e5m2_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_e4m3_v128relaxed", test_euclideans_symmetric<e4m3_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_e4m3_v128relaxed, nk_euclideans_symmetric_workspace_e4m3_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_e3m2_v128relaxed", test_euclideans_symmetric<e3m2_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_e3m2_v128relaxed, nk_euclideans_symmetric_workspace_e3m2_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m3_v128relaxed", test_euclideans_symmetric<e2m3_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_e2m3_v128relaxed, nk_euclideans_symmetric_workspace_e2m3_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m1_v128relaxed", test_euclideans_symmetric<e2m1x2_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_e2m1_v128relaxed, nk_euclideans_symmetric_workspace_e2m1_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_nvfp4_v128relaxed", test_euclideans_symmetric<nvfp4_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_nvfp4_v128relaxed, nk_euclideans_symmetric_workspace_nvfp4_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_i8_v128relaxed", test_euclideans_symmetric<i8_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_i8_v128relaxed, nk_euclideans_symmetric_workspace_i8_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_i4_v128relaxed", test_euclideans_symmetric<i4x2_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_i4_v128relaxed, nk_euclideans_symmetric_workspace_i4_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_u8_v128relaxed", test_euclideans_symmetric<u8_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_u8_v128relaxed, nk_euclideans_symmetric_workspace_u8_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_u4_v128relaxed", test_euclideans_symmetric<u4x2_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_u4_v128relaxed, nk_euclideans_symmetric_workspace_u4_v128relaxed));

    run_kernel_case(
        "nk_attention_packed_bf16_v128relaxed", test_attention_packed<bf16_t>, v128relaxed,
        nk_attention_pack_size_bf16_v128relaxed, nk_attention_pack_bf16_v128relaxed,
        with_workspace(nk_attention_packed_bf16_v128relaxed, nk_attention_packed_workspace_bf16_v128relaxed));
    run_kernel_case("nk_attention_append_bf16_v128relaxed", test_attention_append<bf16_t>, v128relaxed,
                    nk_attention_pack_size_bf16_v128relaxed, nk_attention_packed_shape_bf16_v128relaxed,
                    nk_attention_pack_bf16_v128relaxed, nk_attention_append_bf16_v128relaxed);
    run_kernel_case(
        "nk_attention_packed_e4m3_v128relaxed", test_attention_packed<e4m3_t>, v128relaxed,
        nk_attention_pack_size_e4m3_v128relaxed, nk_attention_pack_e4m3_v128relaxed,
        with_workspace(nk_attention_packed_e4m3_v128relaxed, nk_attention_packed_workspace_e4m3_v128relaxed));
    run_kernel_case("nk_attention_append_e4m3_v128relaxed", test_attention_append<e4m3_t>, v128relaxed,
                    nk_attention_pack_size_e4m3_v128relaxed, nk_attention_packed_shape_e4m3_v128relaxed,
                    nk_attention_pack_e4m3_v128relaxed, nk_attention_append_e4m3_v128relaxed);
    run_kernel_case("nk_attention_packed_i8_v128relaxed", test_attention_packed<i8_t>, v128relaxed,
                    nk_attention_pack_size_i8_v128relaxed, nk_attention_pack_i8_v128relaxed,
                    with_workspace(nk_attention_packed_i8_v128relaxed, nk_attention_packed_workspace_i8_v128relaxed));
    run_kernel_case("nk_attention_append_i8_v128relaxed", test_attention_append<i8_t>, v128relaxed,
                    nk_attention_pack_size_i8_v128relaxed, nk_attention_packed_shape_i8_v128relaxed,
                    nk_attention_pack_i8_v128relaxed, nk_attention_append_i8_v128relaxed);
    run_kernel_case("nk_dots_packed_mxfp4_v128relaxed", test_dots_packed<mxfp4_t>, v128relaxed,
                    nk_dots_pack_size_mxfp4_v128relaxed, nk_dots_pack_mxfp4_v128relaxed,
                    with_workspace(nk_dots_packed_mxfp4_v128relaxed, nk_dots_packed_workspace_mxfp4_v128relaxed));
    run_kernel_case("nk_dots_pack_mxfp4_v128relaxed", test_dots_pack_layout<mxfp4_t, host_backend_t>, v128relaxed,
                    nk_dots_pack_size_mxfp4_v128relaxed, nk_dots_packed_shape_mxfp4_v128relaxed,
                    nk_dots_pack_mxfp4_v128relaxed);
    run_kernel_case("nk_dots_symmetric_mxfp4_v128relaxed", test_dots_symmetric<mxfp4_t>, v128relaxed,
                    with_workspace(nk_dots_symmetric_mxfp4_v128relaxed, nk_dots_symmetric_workspace_mxfp4_v128relaxed));
    run_kernel_case(
        "nk_angulars_packed_mxfp4_v128relaxed", test_angulars_packed<mxfp4_t>, v128relaxed,
        nk_dots_pack_size_mxfp4_v128relaxed, nk_dots_pack_mxfp4_v128relaxed,
        with_workspace(nk_angulars_packed_mxfp4_v128relaxed, nk_angulars_packed_workspace_mxfp4_v128relaxed));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp4_v128relaxed", test_angulars_symmetric<mxfp4_t>, v128relaxed,
        with_workspace(nk_angulars_symmetric_mxfp4_v128relaxed, nk_angulars_symmetric_workspace_mxfp4_v128relaxed));
    run_kernel_case(
        "nk_euclideans_packed_mxfp4_v128relaxed", test_euclideans_packed<mxfp4_t>, v128relaxed,
        nk_dots_pack_size_mxfp4_v128relaxed, nk_dots_pack_mxfp4_v128relaxed,
        with_workspace(nk_euclideans_packed_mxfp4_v128relaxed, nk_euclideans_packed_workspace_mxfp4_v128relaxed));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp4_v128relaxed", test_euclideans_symmetric<mxfp4_t>, v128relaxed,
        with_workspace(nk_euclideans_symmetric_mxfp4_v128relaxed, nk_euclideans_symmetric_workspace_mxfp4_v128relaxed));
    run_kernel_case(
        "nk_dots_packed_mxfp6e2m3_v128relaxed", test_dots_packed<mxfp6e2m3_t>, v128relaxed,
        nk_dots_pack_size_mxfp6e2m3_v128relaxed, nk_dots_pack_mxfp6e2m3_v128relaxed,
        with_workspace(nk_dots_packed_mxfp6e2m3_v128relaxed, nk_dots_packed_workspace_mxfp6e2m3_v128relaxed));
    run_kernel_case("nk_dots_pack_mxfp6e2m3_v128relaxed", test_dots_pack_layout<mxfp6e2m3_t, host_backend_t>,
                    v128relaxed, nk_dots_pack_size_mxfp6e2m3_v128relaxed, nk_dots_packed_shape_mxfp6e2m3_v128relaxed,
                    nk_dots_pack_mxfp6e2m3_v128relaxed);
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e2m3_v128relaxed", test_dots_symmetric<mxfp6e2m3_t>, v128relaxed,
        with_workspace(nk_dots_symmetric_mxfp6e2m3_v128relaxed, nk_dots_symmetric_workspace_mxfp6e2m3_v128relaxed));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e2m3_v128relaxed", test_angulars_packed<mxfp6e2m3_t>, v128relaxed,
        nk_dots_pack_size_mxfp6e2m3_v128relaxed, nk_dots_pack_mxfp6e2m3_v128relaxed,
        with_workspace(nk_angulars_packed_mxfp6e2m3_v128relaxed, nk_angulars_packed_workspace_mxfp6e2m3_v128relaxed));
    run_kernel_case("nk_angulars_symmetric_mxfp6e2m3_v128relaxed", test_angulars_symmetric<mxfp6e2m3_t>, v128relaxed,
                    with_workspace(nk_angulars_symmetric_mxfp6e2m3_v128relaxed,
                                   nk_angulars_symmetric_workspace_mxfp6e2m3_v128relaxed));
    run_kernel_case("nk_euclideans_packed_mxfp6e2m3_v128relaxed", test_euclideans_packed<mxfp6e2m3_t>, v128relaxed,
                    nk_dots_pack_size_mxfp6e2m3_v128relaxed, nk_dots_pack_mxfp6e2m3_v128relaxed,
                    with_workspace(nk_euclideans_packed_mxfp6e2m3_v128relaxed,
                                   nk_euclideans_packed_workspace_mxfp6e2m3_v128relaxed));
    run_kernel_case("nk_euclideans_symmetric_mxfp6e2m3_v128relaxed", test_euclideans_symmetric<mxfp6e2m3_t>,
                    v128relaxed,
                    with_workspace(nk_euclideans_symmetric_mxfp6e2m3_v128relaxed,
                                   nk_euclideans_symmetric_workspace_mxfp6e2m3_v128relaxed));
    run_kernel_case(
        "nk_dots_packed_mxfp6e3m2_v128relaxed", test_dots_packed<mxfp6e3m2_t>, v128relaxed,
        nk_dots_pack_size_mxfp6e3m2_v128relaxed, nk_dots_pack_mxfp6e3m2_v128relaxed,
        with_workspace(nk_dots_packed_mxfp6e3m2_v128relaxed, nk_dots_packed_workspace_mxfp6e3m2_v128relaxed));
    run_kernel_case("nk_dots_pack_mxfp6e3m2_v128relaxed", test_dots_pack_layout<mxfp6e3m2_t, host_backend_t>,
                    v128relaxed, nk_dots_pack_size_mxfp6e3m2_v128relaxed, nk_dots_packed_shape_mxfp6e3m2_v128relaxed,
                    nk_dots_pack_mxfp6e3m2_v128relaxed);
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e3m2_v128relaxed", test_dots_symmetric<mxfp6e3m2_t>, v128relaxed,
        with_workspace(nk_dots_symmetric_mxfp6e3m2_v128relaxed, nk_dots_symmetric_workspace_mxfp6e3m2_v128relaxed));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e3m2_v128relaxed", test_angulars_packed<mxfp6e3m2_t>, v128relaxed,
        nk_dots_pack_size_mxfp6e3m2_v128relaxed, nk_dots_pack_mxfp6e3m2_v128relaxed,
        with_workspace(nk_angulars_packed_mxfp6e3m2_v128relaxed, nk_angulars_packed_workspace_mxfp6e3m2_v128relaxed));
    run_kernel_case("nk_angulars_symmetric_mxfp6e3m2_v128relaxed", test_angulars_symmetric<mxfp6e3m2_t>, v128relaxed,
                    with_workspace(nk_angulars_symmetric_mxfp6e3m2_v128relaxed,
                                   nk_angulars_symmetric_workspace_mxfp6e3m2_v128relaxed));
    run_kernel_case("nk_euclideans_packed_mxfp6e3m2_v128relaxed", test_euclideans_packed<mxfp6e3m2_t>, v128relaxed,
                    nk_dots_pack_size_mxfp6e3m2_v128relaxed, nk_dots_pack_mxfp6e3m2_v128relaxed,
                    with_workspace(nk_euclideans_packed_mxfp6e3m2_v128relaxed,
                                   nk_euclideans_packed_workspace_mxfp6e3m2_v128relaxed));
    run_kernel_case("nk_euclideans_symmetric_mxfp6e3m2_v128relaxed", test_euclideans_symmetric<mxfp6e3m2_t>,
                    v128relaxed,
                    with_workspace(nk_euclideans_symmetric_mxfp6e3m2_v128relaxed,
                                   nk_euclideans_symmetric_workspace_mxfp6e3m2_v128relaxed));
    run_kernel_case(
        "nk_dots_packed_mxfp8e4m3_v128relaxed", test_dots_packed<mxfp8e4m3_t>, v128relaxed,
        nk_dots_pack_size_mxfp8e4m3_v128relaxed, nk_dots_pack_mxfp8e4m3_v128relaxed,
        with_workspace(nk_dots_packed_mxfp8e4m3_v128relaxed, nk_dots_packed_workspace_mxfp8e4m3_v128relaxed));
    run_kernel_case("nk_dots_pack_mxfp8e4m3_v128relaxed", test_dots_pack_layout<mxfp8e4m3_t, host_backend_t>,
                    v128relaxed, nk_dots_pack_size_mxfp8e4m3_v128relaxed, nk_dots_packed_shape_mxfp8e4m3_v128relaxed,
                    nk_dots_pack_mxfp8e4m3_v128relaxed);
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e4m3_v128relaxed", test_dots_symmetric<mxfp8e4m3_t>, v128relaxed,
        with_workspace(nk_dots_symmetric_mxfp8e4m3_v128relaxed, nk_dots_symmetric_workspace_mxfp8e4m3_v128relaxed));
    run_kernel_case(
        "nk_angulars_packed_mxfp8e4m3_v128relaxed", test_angulars_packed<mxfp8e4m3_t>, v128relaxed,
        nk_dots_pack_size_mxfp8e4m3_v128relaxed, nk_dots_pack_mxfp8e4m3_v128relaxed,
        with_workspace(nk_angulars_packed_mxfp8e4m3_v128relaxed, nk_angulars_packed_workspace_mxfp8e4m3_v128relaxed));
    run_kernel_case("nk_angulars_symmetric_mxfp8e4m3_v128relaxed", test_angulars_symmetric<mxfp8e4m3_t>, v128relaxed,
                    with_workspace(nk_angulars_symmetric_mxfp8e4m3_v128relaxed,
                                   nk_angulars_symmetric_workspace_mxfp8e4m3_v128relaxed));
    run_kernel_case("nk_euclideans_packed_mxfp8e4m3_v128relaxed", test_euclideans_packed<mxfp8e4m3_t>, v128relaxed,
                    nk_dots_pack_size_mxfp8e4m3_v128relaxed, nk_dots_pack_mxfp8e4m3_v128relaxed,
                    with_workspace(nk_euclideans_packed_mxfp8e4m3_v128relaxed,
                                   nk_euclideans_packed_workspace_mxfp8e4m3_v128relaxed));
    run_kernel_case("nk_euclideans_symmetric_mxfp8e4m3_v128relaxed", test_euclideans_symmetric<mxfp8e4m3_t>,
                    v128relaxed,
                    with_workspace(nk_euclideans_symmetric_mxfp8e4m3_v128relaxed,
                                   nk_euclideans_symmetric_workspace_mxfp8e4m3_v128relaxed));
    run_kernel_case(
        "nk_dots_packed_mxfp8e5m2_v128relaxed", test_dots_packed<mxfp8e5m2_t>, v128relaxed,
        nk_dots_pack_size_mxfp8e5m2_v128relaxed, nk_dots_pack_mxfp8e5m2_v128relaxed,
        with_workspace(nk_dots_packed_mxfp8e5m2_v128relaxed, nk_dots_packed_workspace_mxfp8e5m2_v128relaxed));
    run_kernel_case("nk_dots_pack_mxfp8e5m2_v128relaxed", test_dots_pack_layout<mxfp8e5m2_t, host_backend_t>,
                    v128relaxed, nk_dots_pack_size_mxfp8e5m2_v128relaxed, nk_dots_packed_shape_mxfp8e5m2_v128relaxed,
                    nk_dots_pack_mxfp8e5m2_v128relaxed);
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e5m2_v128relaxed", test_dots_symmetric<mxfp8e5m2_t>, v128relaxed,
        with_workspace(nk_dots_symmetric_mxfp8e5m2_v128relaxed, nk_dots_symmetric_workspace_mxfp8e5m2_v128relaxed));
    run_kernel_case(
        "nk_angulars_packed_mxfp8e5m2_v128relaxed", test_angulars_packed<mxfp8e5m2_t>, v128relaxed,
        nk_dots_pack_size_mxfp8e5m2_v128relaxed, nk_dots_pack_mxfp8e5m2_v128relaxed,
        with_workspace(nk_angulars_packed_mxfp8e5m2_v128relaxed, nk_angulars_packed_workspace_mxfp8e5m2_v128relaxed));
    run_kernel_case("nk_angulars_symmetric_mxfp8e5m2_v128relaxed", test_angulars_symmetric<mxfp8e5m2_t>, v128relaxed,
                    with_workspace(nk_angulars_symmetric_mxfp8e5m2_v128relaxed,
                                   nk_angulars_symmetric_workspace_mxfp8e5m2_v128relaxed));
    run_kernel_case("nk_euclideans_packed_mxfp8e5m2_v128relaxed", test_euclideans_packed<mxfp8e5m2_t>, v128relaxed,
                    nk_dots_pack_size_mxfp8e5m2_v128relaxed, nk_dots_pack_mxfp8e5m2_v128relaxed,
                    with_workspace(nk_euclideans_packed_mxfp8e5m2_v128relaxed,
                                   nk_euclideans_packed_workspace_mxfp8e5m2_v128relaxed));
    run_kernel_case("nk_euclideans_symmetric_mxfp8e5m2_v128relaxed", test_euclideans_symmetric<mxfp8e5m2_t>,
                    v128relaxed,
                    with_workspace(nk_euclideans_symmetric_mxfp8e5m2_v128relaxed,
                                   nk_euclideans_symmetric_workspace_mxfp8e5m2_v128relaxed));
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_V128
    auto const v128 = nk_cap_v128_k;
    run_kernel_case("nk_dots_packed_bf16_v128", test_dots_packed<bf16_t>, v128, nk_dots_pack_size_bf16_v128,
                    nk_dots_pack_bf16_v128,
                    with_workspace(nk_dots_packed_bf16_v128, nk_dots_packed_workspace_bf16_v128),
                    nk_dots_pack_transposed_bf16_v128, nk_dots_packed_shape_bf16_v128, nk_angulars_packed_bf16_v128);
    run_kernel_case("nk_dots_pack_bf16_v128", test_dots_pack_layout<bf16_t, host_backend_t>, v128,
                    nk_dots_pack_size_bf16_v128, nk_dots_packed_shape_bf16_v128, nk_dots_pack_bf16_v128);
    run_kernel_case("nk_dots_packed_i8_v128", test_dots_packed<i8_t>, v128, nk_dots_pack_size_i8_v128,
                    nk_dots_pack_i8_v128, with_workspace(nk_dots_packed_i8_v128, nk_dots_packed_workspace_i8_v128));
    run_kernel_case("nk_dots_pack_i8_v128", test_dots_pack_layout<i8_t, host_backend_t>, v128,
                    nk_dots_pack_size_i8_v128, nk_dots_packed_shape_i8_v128, nk_dots_pack_i8_v128);
    run_kernel_case("nk_dots_packed_u8_v128", test_dots_packed<u8_t>, v128, nk_dots_pack_size_u8_v128,
                    nk_dots_pack_u8_v128, with_workspace(nk_dots_packed_u8_v128, nk_dots_packed_workspace_u8_v128));
    run_kernel_case("nk_dots_pack_u8_v128", test_dots_pack_layout<u8_t, host_backend_t>, v128,
                    nk_dots_pack_size_u8_v128, nk_dots_packed_shape_u8_v128, nk_dots_pack_u8_v128);
    run_kernel_case("nk_dots_packed_u1_v128", test_dots_packed<u1x8_t>, v128, nk_dots_pack_size_u1_v128,
                    nk_dots_pack_u1_v128, with_workspace(nk_dots_packed_u1_v128, nk_dots_packed_workspace_u1_v128));
    run_kernel_case("nk_dots_pack_u1_v128", test_dots_pack_layout<u1x8_t, host_backend_t>, v128,
                    nk_dots_pack_size_u1_v128, nk_dots_packed_shape_u1_v128, nk_dots_pack_u1_v128);

    run_kernel_case("nk_dots_symmetric_bf16_v128", test_dots_symmetric<bf16_t>, v128,
                    with_workspace(nk_dots_symmetric_bf16_v128, nk_dots_symmetric_workspace_bf16_v128));
    run_kernel_case("nk_dots_symmetric_i8_v128", test_dots_symmetric<i8_t>, v128,
                    with_workspace(nk_dots_symmetric_i8_v128, nk_dots_symmetric_workspace_i8_v128));
    run_kernel_case("nk_dots_symmetric_u8_v128", test_dots_symmetric<u8_t>, v128,
                    with_workspace(nk_dots_symmetric_u8_v128, nk_dots_symmetric_workspace_u8_v128));
    run_kernel_case("nk_dots_symmetric_u1_v128", test_dots_symmetric<u1x8_t>, v128,
                    with_workspace(nk_dots_symmetric_u1_v128, nk_dots_symmetric_workspace_u1_v128));

    run_kernel_case("nk_angulars_packed_bf16_v128", test_angulars_packed<bf16_t>, v128, nk_dots_pack_size_bf16_v128,
                    nk_dots_pack_bf16_v128,
                    with_workspace(nk_angulars_packed_bf16_v128, nk_angulars_packed_workspace_bf16_v128));
    run_kernel_case("nk_angulars_packed_i8_v128", test_angulars_packed<i8_t>, v128, nk_dots_pack_size_i8_v128,
                    nk_dots_pack_i8_v128,
                    with_workspace(nk_angulars_packed_i8_v128, nk_angulars_packed_workspace_i8_v128));
    run_kernel_case("nk_angulars_packed_u8_v128", test_angulars_packed<u8_t>, v128, nk_dots_pack_size_u8_v128,
                    nk_dots_pack_u8_v128,
                    with_workspace(nk_angulars_packed_u8_v128, nk_angulars_packed_workspace_u8_v128));

    run_kernel_case("nk_angulars_symmetric_bf16_v128", test_angulars_symmetric<bf16_t>, v128,
                    with_workspace(nk_angulars_symmetric_bf16_v128, nk_angulars_symmetric_workspace_bf16_v128));
    run_kernel_case("nk_angulars_symmetric_i8_v128", test_angulars_symmetric<i8_t>, v128,
                    with_workspace(nk_angulars_symmetric_i8_v128, nk_angulars_symmetric_workspace_i8_v128));
    run_kernel_case("nk_angulars_symmetric_u8_v128", test_angulars_symmetric<u8_t>, v128,
                    with_workspace(nk_angulars_symmetric_u8_v128, nk_angulars_symmetric_workspace_u8_v128));

    run_kernel_case("nk_euclideans_packed_bf16_v128", test_euclideans_packed<bf16_t>, v128, nk_dots_pack_size_bf16_v128,
                    nk_dots_pack_bf16_v128,
                    with_workspace(nk_euclideans_packed_bf16_v128, nk_euclideans_packed_workspace_bf16_v128));
    run_kernel_case("nk_euclideans_packed_i8_v128", test_euclideans_packed<i8_t>, v128, nk_dots_pack_size_i8_v128,
                    nk_dots_pack_i8_v128,
                    with_workspace(nk_euclideans_packed_i8_v128, nk_euclideans_packed_workspace_i8_v128));
    run_kernel_case("nk_euclideans_packed_u8_v128", test_euclideans_packed<u8_t>, v128, nk_dots_pack_size_u8_v128,
                    nk_dots_pack_u8_v128,
                    with_workspace(nk_euclideans_packed_u8_v128, nk_euclideans_packed_workspace_u8_v128));

    run_kernel_case("nk_euclideans_symmetric_bf16_v128", test_euclideans_symmetric<bf16_t>, v128,
                    with_workspace(nk_euclideans_symmetric_bf16_v128, nk_euclideans_symmetric_workspace_bf16_v128));
    run_kernel_case("nk_euclideans_symmetric_i8_v128", test_euclideans_symmetric<i8_t>, v128,
                    with_workspace(nk_euclideans_symmetric_i8_v128, nk_euclideans_symmetric_workspace_i8_v128));
    run_kernel_case("nk_euclideans_symmetric_u8_v128", test_euclideans_symmetric<u8_t>, v128,
                    with_workspace(nk_euclideans_symmetric_u8_v128, nk_euclideans_symmetric_workspace_u8_v128));

    run_kernel_case("nk_hammings_packed_u1_v128", test_hammings_packed<u1x8_t>, v128, nk_dots_pack_size_u1_v128,
                    nk_dots_pack_u1_v128,
                    with_workspace(nk_hammings_packed_u1_v128, nk_hammings_packed_workspace_u1_v128));
    run_kernel_case("nk_jaccards_packed_u1_v128", test_jaccards_packed<u1x8_t>, v128, nk_dots_pack_size_u1_v128,
                    nk_dots_pack_u1_v128,
                    with_workspace(nk_jaccards_packed_u1_v128, nk_jaccards_packed_workspace_u1_v128));
    run_kernel_case("nk_hammings_symmetric_u1_v128", test_hammings_symmetric<u1x8_t>, v128,
                    with_workspace(nk_hammings_symmetric_u1_v128, nk_hammings_symmetric_workspace_u1_v128));
    run_kernel_case("nk_jaccards_symmetric_u1_v128", test_jaccards_symmetric<u1x8_t>, v128,
                    with_workspace(nk_jaccards_symmetric_u1_v128, nk_jaccards_symmetric_workspace_u1_v128));
#endif // NUMKONG_TARGET_V128
}

} // namespace ashvardanian::numkong::test
