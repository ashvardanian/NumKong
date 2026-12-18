/**
 *  @file test/family_selection.cpp
 *  @author Ash Vardanian
 *  @date December 1, 2026
 *  @brief Public-ABI checks of a library leaving families or dtypes out of its build.
 *
 *  A build leaving members out through @c NUMKONG_FAMILIES or @c NUMKONG_DTYPES registers this
 *  test alone, as the precision suites call the kernels it drops.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstring> // `std::strstr`

#include "numkong/numkong.h" // `nk_dot_f32_best`, `nk_find_kernel_punned`, `nk_status_name`

#include "harness.hpp" // `expect_true`

using namespace ashvardanian::numkong::test;

/** A kept member's dispatch point and finder succeed, a left-out one's answer -23. */
static void test_dot_selection() {
    nk_f32_t a[4] = {1, 2, 3, 4}, b[4] = {4, 3, 2, 1};
    nk_f64_t const poison = -1;
    nk_f64_t result = poison;
    nk_status_t const dot = nk_dot_f32_best(a, b, 4, &result, nk_cap_cpus_k, nullptr);
    // Outputs start non-empty, so a finder that refuses without clearing them is caught
    nk_kernel_punned_t const seed = reinterpret_cast<nk_kernel_punned_t>(&test_dot_selection);
    nk_kernel_punned_t kernel = seed;
    nk_capability_t capability = nk_cap_serial_k;
    nk_status_t const finder = nk_find_kernel_punned(nk_kernel_dot_k, nk_f32_k, nk_cap_cpus_k, &kernel, &capability);
    if (NUMKONG_FAMILY_DOT && NUMKONG_DTYPE_F32) {
        expect_true(dot == nk_success_k && result == 20);
        expect_true(finder == nk_success_k && kernel && (capability & nk_cap_cpus_k));
        kernel = seed, capability = nk_cap_serial_k;
        expect_true(nk_find_kernel_punned(nk_kernel_dot_k, nk_f32_k, 0, &kernel, &capability) == nk_missing_kernel_k);
        expect_true(!kernel && !capability);
    }
    else {
        expect_true(dot == nk_unsupported_k && (result == poison || result == 0));
        expect_true(finder == nk_unsupported_k && !kernel && !capability);
    }
}

/** The same for @c curved, which the minimal preset leaves out while keeping its dtype. */
static void test_bilinear_selection() {
    nk_f32_t a[4] = {1, 2, 3, 4}, b[4] = {4, 3, 2, 1}, c[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    nk_f64_t const poison = -1;
    nk_f64_t result = poison;
    nk_status_t const bilinear = nk_bilinear_f32_best(a, b, c, 4, &result, nk_cap_cpus_k, nullptr);
    // Outputs start non-empty, so a finder that refuses without clearing them is caught
    nk_kernel_punned_t const seed = reinterpret_cast<nk_kernel_punned_t>(&test_bilinear_selection);
    nk_kernel_punned_t kernel = seed;
    nk_capability_t capability = nk_cap_serial_k;
    nk_status_t const finder = nk_find_kernel_punned(nk_kernel_bilinear_k, nk_f32_k, nk_cap_cpus_k, &kernel,
                                                     &capability);
    if (NUMKONG_FAMILY_CURVED && NUMKONG_DTYPE_F32) {
        expect_true(bilinear == nk_success_k && result == 20);
        expect_true(finder == nk_success_k && kernel && (capability & nk_cap_cpus_k));
        kernel = seed, capability = nk_cap_serial_k;
        expect_true(nk_find_kernel_punned(nk_kernel_bilinear_k, nk_f32_k, 0, &kernel, &capability) ==
                    nk_missing_kernel_k);
        expect_true(!kernel && !capability);
    }
    else {
        expect_true(bilinear == nk_unsupported_k && (result == poison || result == 0));
        expect_true(finder == nk_unsupported_k && !kernel && !capability);
    }
}

/** @c nk_status_name names the status a left-out member answers. */
static void test_unsupported_name() {
    expect_true(std::strstr(nk_status_name(nk_unsupported_k), "leaves out") != nullptr);
}

int main(int argc, char **argv) {
    start_test_run(argc, argv);
    run_test_case("test_dot_selection", test_dot_selection);
    run_test_case("test_bilinear_selection", test_bilinear_selection);
    run_test_case("test_unsupported_name", test_unsupported_name);
    return finish_test_run();
}
