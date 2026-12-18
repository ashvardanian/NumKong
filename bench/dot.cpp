/**
 *  @file bench/dot.cpp
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief Dot product benchmarks.
 */

#include <complex> // `std::complex`

#include "numkong/dot.h" // `nk_dot_f64_serial`

#include "harness.hpp" // `section`

namespace ashvardanian::numkong::bench {

#if NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE

nk_status_t dot_f32_with_blas(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result, nk_stream_t) {
    *result = cblas_dsdot(static_cast<int>(n), a, 1, b, 1);
    return nk_success_k;
}

nk_status_t dot_f64_with_blas(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result, nk_stream_t) {
    *result = cblas_ddot(static_cast<int>(n), a, 1, b, 1);
    return nk_success_k;
}

nk_status_t dot_f32c_with_blas(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result, nk_stream_t) {
    nk_f32c_t reduced_result_f32;
#if NUMKONG_COMPARE_TO_ACCELERATE
    cblas_cdotu_sub(static_cast<int>(n), reinterpret_cast<std::complex<float> const *>(a), 1,
                    reinterpret_cast<std::complex<float> const *>(b), 1,
                    reinterpret_cast<std::complex<float> *>(&reduced_result_f32));
#else
    cblas_cdotu_sub(static_cast<int>(n), reinterpret_cast<nk_f32_t const *>(a), 1,
                    reinterpret_cast<nk_f32_t const *>(b), 1, reinterpret_cast<nk_f32_t *>(&reduced_result_f32));
#endif
    result->real = (nk_f64_t)reduced_result_f32.real;
    result->imag = (nk_f64_t)reduced_result_f32.imag;
    return nk_success_k;
}

nk_status_t dot_f64c_with_blas(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result, nk_stream_t) {
#if NUMKONG_COMPARE_TO_ACCELERATE
    cblas_zdotu_sub(static_cast<int>(n), reinterpret_cast<std::complex<double> const *>(a), 1,
                    reinterpret_cast<std::complex<double> const *>(b), 1,
                    reinterpret_cast<std::complex<double> *>(result));
#else
    cblas_zdotu_sub(static_cast<int>(n), reinterpret_cast<nk_f64_t const *>(a), 1,
                    reinterpret_cast<nk_f64_t const *>(b), 1, reinterpret_cast<nk_f64_t *>(result));
#endif
    return nk_success_k;
}

nk_status_t vdot_f32c_with_blas(nk_f32c_t const *a, nk_f32c_t const *b, nk_size_t n, nk_f64c_t *result, nk_stream_t) {
    nk_f32c_t reduced_result_f32;
#if NUMKONG_COMPARE_TO_ACCELERATE
    cblas_cdotc_sub(static_cast<int>(n), reinterpret_cast<std::complex<float> const *>(a), 1,
                    reinterpret_cast<std::complex<float> const *>(b), 1,
                    reinterpret_cast<std::complex<float> *>(&reduced_result_f32));
#else
    cblas_cdotc_sub(static_cast<int>(n), reinterpret_cast<nk_f32_t const *>(a), 1,
                    reinterpret_cast<nk_f32_t const *>(b), 1, reinterpret_cast<nk_f32_t *>(&reduced_result_f32));
#endif
    result->real = (nk_f64_t)reduced_result_f32.real;
    result->imag = (nk_f64_t)reduced_result_f32.imag;
    return nk_success_k;
}

nk_status_t vdot_f64c_with_blas(nk_f64c_t const *a, nk_f64c_t const *b, nk_size_t n, nk_f64c_t *result, nk_stream_t) {
#if NUMKONG_COMPARE_TO_ACCELERATE
    cblas_zdotc_sub(static_cast<int>(n), reinterpret_cast<std::complex<double> const *>(a), 1,
                    reinterpret_cast<std::complex<double> const *>(b), 1,
                    reinterpret_cast<std::complex<double> *>(result));
#else
    cblas_zdotc_sub(static_cast<int>(n), reinterpret_cast<nk_f64_t const *>(a), 1,
                    reinterpret_cast<nk_f64_t const *>(b), 1, reinterpret_cast<nk_f64_t *>(result));
#endif
    return nk_success_k;
}

#endif // NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE

void bench_dot(bench_settings_t const &env) {
    constexpr nk_dtype_t f64_k = nk_f64_k;
    constexpr nk_dtype_t f32_k = nk_f32_k;
    constexpr nk_dtype_t bf16_k = nk_bf16_k;
    constexpr nk_dtype_t f16_k = nk_f16_k;
    constexpr nk_dtype_t e5m2_k = nk_e5m2_k;
    constexpr nk_dtype_t e4m3_k = nk_e4m3_k;
    constexpr nk_dtype_t e3m2_k = nk_e3m2_k;
    constexpr nk_dtype_t nvfp4_k = nk_nvfp4_k;
    constexpr nk_dtype_t mxfp4_k = nk_mxfp4_k;
    constexpr nk_dtype_t mxfp6e2m3_k = nk_mxfp6e2m3_k;
    constexpr nk_dtype_t mxfp6e3m2_k = nk_mxfp6e3m2_k;
    constexpr nk_dtype_t mxfp8e4m3_k = nk_mxfp8e4m3_k;
    constexpr nk_dtype_t mxfp8e5m2_k = nk_mxfp8e5m2_k;
    constexpr nk_dtype_t e2m3_k = nk_e2m3_k;
    constexpr nk_dtype_t e2m1_k = nk_e2m1_k;
    constexpr nk_dtype_t i8_k = nk_i8_k;
    constexpr nk_dtype_t i4_k = nk_i4_k;
    constexpr nk_dtype_t u8_k = nk_u8_k;
    constexpr nk_dtype_t u4_k = nk_u4_k;
    constexpr nk_dtype_t u1_k = nk_u1_k;
    constexpr nk_dtype_t f64c_k = nk_f64c_k;
    constexpr nk_dtype_t f32c_k = nk_f32c_k;
    constexpr nk_dtype_t f16c_k = nk_f16c_k;
    constexpr nk_dtype_t bf16c_k = nk_bf16c_k;

#if NUMKONG_COMPARE_TO_BLAS || NUMKONG_COMPARE_TO_MKL || NUMKONG_COMPARE_TO_ACCELERATE
    section(env, "Dot Products External Baselines", nk_cap_serial_k);
    run_dense<f64c_k>(env, "dot_f64c_with_blas", dot_f64c_with_blas);
    run_dense<f64c_k>(env, "vdot_f64c_with_blas", vdot_f64c_with_blas);
    run_dense<f32c_k>(env, "dot_f32c_with_blas", dot_f32c_with_blas);
    run_dense<f32c_k>(env, "vdot_f32c_with_blas", vdot_f32c_with_blas);
    run_dense<f64_k>(env, "dot_f64_with_blas", dot_f64_with_blas);
    run_dense<f32_k>(env, "dot_f32_with_blas", dot_f32_with_blas);
#endif

#if NUMKONG_TARGET_NEON
    if (section(env, "Dot Products NEON", nk_cap_neon_k)) {
        run_dense<f64c_k>(env, "dot_f64c_neon", nk_dot_f64c_neon);
        run_dense<f64c_k>(env, "vdot_f64c_neon", nk_vdot_f64c_neon);
        run_dense<f32c_k>(env, "dot_f32c_neon", nk_dot_f32c_neon);
        run_dense<f32c_k>(env, "vdot_f32c_neon", nk_vdot_f32c_neon);
        run_dense<f64_k>(env, "dot_f64_neon", nk_dot_f64_neon);
        run_dense<f32_k>(env, "dot_f32_neon", nk_dot_f32_neon);
        run_dense<bf16_k>(env, "dot_bf16_neon", nk_dot_bf16_neon);
        run_dense<f16_k>(env, "dot_f16_neon", nk_dot_f16_neon);
        run_dense<e5m2_k>(env, "dot_e5m2_neon", nk_dot_e5m2_neon);
        run_dense<e4m3_k>(env, "dot_e4m3_neon", nk_dot_e4m3_neon);
        run_dense<e3m2_k>(env, "dot_e3m2_neon", nk_dot_e3m2_neon);
        run_dense<e2m3_k>(env, "dot_e2m3_neon", nk_dot_e2m3_neon);
        run_dense<nvfp4_k>(env, "dot_nvfp4_neon", nk_dot_nvfp4_neon);
        run_dense<mxfp4_k>(env, "dot_mxfp4_neon", nk_dot_mxfp4_neon);
        run_dense<mxfp6e2m3_k>(env, "dot_mxfp6e2m3_neon", nk_dot_mxfp6e2m3_neon);
        run_dense<mxfp6e3m2_k>(env, "dot_mxfp6e3m2_neon", nk_dot_mxfp6e3m2_neon);
        run_dense<mxfp8e4m3_k>(env, "dot_mxfp8e4m3_neon", nk_dot_mxfp8e4m3_neon);
        run_dense<mxfp8e5m2_k>(env, "dot_mxfp8e5m2_neon", nk_dot_mxfp8e5m2_neon);
        run_dense<f16c_k>(env, "dot_f16c_neon", nk_dot_f16c_neon);
        run_dense<f16c_k>(env, "vdot_f16c_neon", nk_vdot_f16c_neon);
        run_dense<u1_k>(env, "dot_u1_neon", nk_dot_u1_neon);
    }
#endif

#if NUMKONG_TARGET_NEONSDOT
    if (section(env, "Dot Products NEON I8", nk_cap_neonsdot_k)) {
        run_dense<e3m2_k>(env, "dot_e3m2_neonsdot", nk_dot_e3m2_neonsdot);
        run_dense<e2m3_k>(env, "dot_e2m3_neonsdot", nk_dot_e2m3_neonsdot);
        run_dense<e2m1_k>(env, "dot_e2m1_neonsdot", nk_dot_e2m1_neonsdot);
        run_dense<nvfp4_k>(env, "dot_nvfp4_neonsdot", nk_dot_nvfp4_neonsdot);
        run_dense<mxfp4_k>(env, "dot_mxfp4_neonsdot", nk_dot_mxfp4_neonsdot);
        run_dense<mxfp6e2m3_k>(env, "dot_mxfp6e2m3_neonsdot", nk_dot_mxfp6e2m3_neonsdot);
        run_dense<i8_k>(env, "dot_i8_neonsdot", nk_dot_i8_neonsdot);
        run_dense<i4_k>(env, "dot_i4_neonsdot", nk_dot_i4_neonsdot);
        run_dense<u8_k>(env, "dot_u8_neonsdot", nk_dot_u8_neonsdot);
        run_dense<u4_k>(env, "dot_u4_neonsdot", nk_dot_u4_neonsdot);
    }
#endif

#if NUMKONG_TARGET_NEONFHM
    if (section(env, "Dot Products NEON FHM", nk_cap_neonfhm_k)) {
        run_dense<f16c_k>(env, "dot_f16c_neonfhm", nk_dot_f16c_neonfhm);
        run_dense<f16c_k>(env, "vdot_f16c_neonfhm", nk_vdot_f16c_neonfhm);
        run_dense<f16_k>(env, "dot_f16_neonfhm", nk_dot_f16_neonfhm);
        run_dense<e5m2_k>(env, "dot_e5m2_neonfhm", nk_dot_e5m2_neonfhm);
        run_dense<e4m3_k>(env, "dot_e4m3_neonfhm", nk_dot_e4m3_neonfhm);
        run_dense<mxfp8e4m3_k>(env, "dot_mxfp8e4m3_neonfhm", nk_dot_mxfp8e4m3_neonfhm);
        run_dense<mxfp8e5m2_k>(env, "dot_mxfp8e5m2_neonfhm", nk_dot_mxfp8e5m2_neonfhm);
    }
#endif

#if NUMKONG_TARGET_NEONBFDOT
    if (section(env, "Dot Products NEON BF16", nk_cap_neonbfdot_k)) {
        run_dense<bf16c_k>(env, "dot_bf16c_neonbfdot", nk_dot_bf16c_neonbfdot);
        run_dense<bf16c_k>(env, "vdot_bf16c_neonbfdot", nk_vdot_bf16c_neonbfdot);
        run_dense<bf16_k>(env, "dot_bf16_neonbfdot", nk_dot_bf16_neonbfdot);
        run_dense<e5m2_k>(env, "dot_e5m2_neonbfdot", nk_dot_e5m2_neonbfdot);
        run_dense<e4m3_k>(env, "dot_e4m3_neonbfdot", nk_dot_e4m3_neonbfdot);
    }
#endif

#if NUMKONG_TARGET_SVE
    if (section(env, "Dot Products SVE", nk_cap_sve_k)) {
        run_dense<f64c_k>(env, "dot_f64c_sve", nk_dot_f64c_sve);
        run_dense<f64c_k>(env, "vdot_f64c_sve", nk_vdot_f64c_sve);
        run_dense<f32c_k>(env, "dot_f32c_sve", nk_dot_f32c_sve);
        run_dense<f32c_k>(env, "vdot_f32c_sve", nk_vdot_f32c_sve);
        run_dense<f64_k>(env, "dot_f64_sve", nk_dot_f64_sve);
        run_dense<f32_k>(env, "dot_f32_sve", nk_dot_f32_sve);
    }
#endif

#if NUMKONG_TARGET_SVEHALF
    if (section(env, "Dot Products SVE HALF", nk_cap_svehalf_k)) {
        run_dense<f16c_k>(env, "dot_f16c_svehalf", nk_dot_f16c_svehalf);
        run_dense<f16c_k>(env, "vdot_f16c_svehalf", nk_vdot_f16c_svehalf);
        run_dense<f16_k>(env, "dot_f16_svehalf", nk_dot_f16_svehalf);
    }
#endif

#if NUMKONG_TARGET_SVEBFDOT
    if (section(env, "Dot Products SVE BF16", nk_cap_svebfdot_k)) {
        run_dense<bf16_k>(env, "dot_bf16_svebfdot", nk_dot_bf16_svebfdot);
    }
#endif

#if NUMKONG_TARGET_SVESDOT
    if (section(env, "Dot Products SVE I8", nk_cap_svesdot_k)) {
        run_dense<i8_k>(env, "dot_i8_svesdot", nk_dot_i8_svesdot);
        run_dense<u8_k>(env, "dot_u8_svesdot", nk_dot_u8_svesdot);
    }
#endif

#if NUMKONG_TARGET_NEONFP8
    if (section(env, "Dot Products NEON FP8", nk_cap_neonfp8_k)) {
        run_dense<e5m2_k>(env, "dot_e5m2_neonfp8", nk_dot_e5m2_neonfp8);
        run_dense<e4m3_k>(env, "dot_e4m3_neonfp8", nk_dot_e4m3_neonfp8);
        run_dense<e3m2_k>(env, "dot_e3m2_neonfp8", nk_dot_e3m2_neonfp8);
        run_dense<e2m3_k>(env, "dot_e2m3_neonfp8", nk_dot_e2m3_neonfp8);
    }
#endif

#if NUMKONG_TARGET_HASWELL
    if (section(env, "Dot Products Haswell", nk_cap_haswell_k)) {
        run_dense<f64c_k>(env, "dot_f64c_haswell", nk_dot_f64c_haswell);
        run_dense<f64c_k>(env, "vdot_f64c_haswell", nk_vdot_f64c_haswell);
        run_dense<f32c_k>(env, "dot_f32c_haswell", nk_dot_f32c_haswell);
        run_dense<f32c_k>(env, "vdot_f32c_haswell", nk_vdot_f32c_haswell);
        run_dense<bf16c_k>(env, "dot_bf16c_haswell", nk_dot_bf16c_haswell);
        run_dense<bf16c_k>(env, "vdot_bf16c_haswell", nk_vdot_bf16c_haswell);
        run_dense<f16c_k>(env, "dot_f16c_haswell", nk_dot_f16c_haswell);
        run_dense<f16c_k>(env, "vdot_f16c_haswell", nk_vdot_f16c_haswell);
        run_dense<f64_k>(env, "dot_f64_haswell", nk_dot_f64_haswell);
        run_dense<f32_k>(env, "dot_f32_haswell", nk_dot_f32_haswell);
        run_dense<bf16_k>(env, "dot_bf16_haswell", nk_dot_bf16_haswell);
        run_dense<f16_k>(env, "dot_f16_haswell", nk_dot_f16_haswell);
        run_dense<e5m2_k>(env, "dot_e5m2_haswell", nk_dot_e5m2_haswell);
        run_dense<e4m3_k>(env, "dot_e4m3_haswell", nk_dot_e4m3_haswell);
        run_dense<e3m2_k>(env, "dot_e3m2_haswell", nk_dot_e3m2_haswell);
        run_dense<e2m3_k>(env, "dot_e2m3_haswell", nk_dot_e2m3_haswell);
        run_dense<e2m1_k>(env, "dot_e2m1_haswell", nk_dot_e2m1_haswell);
        run_dense<nvfp4_k>(env, "dot_nvfp4_haswell", nk_dot_nvfp4_haswell);
        run_dense<mxfp4_k>(env, "dot_mxfp4_haswell", nk_dot_mxfp4_haswell);
        run_dense<mxfp6e2m3_k>(env, "dot_mxfp6e2m3_haswell", nk_dot_mxfp6e2m3_haswell);
        run_dense<mxfp6e3m2_k>(env, "dot_mxfp6e3m2_haswell", nk_dot_mxfp6e3m2_haswell);
        run_dense<mxfp8e4m3_k>(env, "dot_mxfp8e4m3_haswell", nk_dot_mxfp8e4m3_haswell);
        run_dense<mxfp8e5m2_k>(env, "dot_mxfp8e5m2_haswell", nk_dot_mxfp8e5m2_haswell);
        run_dense<i8_k>(env, "dot_i8_haswell", nk_dot_i8_haswell);
        run_dense<i4_k>(env, "dot_i4_haswell", nk_dot_i4_haswell);
        run_dense<u8_k>(env, "dot_u8_haswell", nk_dot_u8_haswell);
        run_dense<u4_k>(env, "dot_u4_haswell", nk_dot_u4_haswell);
        run_dense<u1_k>(env, "dot_u1_haswell", nk_dot_u1_haswell);
    }
#endif

#if NUMKONG_TARGET_SKYLAKE
    if (section(env, "Dot Products Skylake", nk_cap_skylake_k)) {
        run_dense<f64c_k>(env, "dot_f64c_skylake", nk_dot_f64c_skylake);
        run_dense<f64c_k>(env, "vdot_f64c_skylake", nk_vdot_f64c_skylake);
        run_dense<f32c_k>(env, "dot_f32c_skylake", nk_dot_f32c_skylake);
        run_dense<f32c_k>(env, "vdot_f32c_skylake", nk_vdot_f32c_skylake);
        run_dense<f64_k>(env, "dot_f64_skylake", nk_dot_f64_skylake);
        run_dense<f32_k>(env, "dot_f32_skylake", nk_dot_f32_skylake);
        run_dense<bf16_k>(env, "dot_bf16_skylake", nk_dot_bf16_skylake);
        run_dense<f16_k>(env, "dot_f16_skylake", nk_dot_f16_skylake);
        run_dense<e5m2_k>(env, "dot_e5m2_skylake", nk_dot_e5m2_skylake);
        run_dense<e4m3_k>(env, "dot_e4m3_skylake", nk_dot_e4m3_skylake);
        run_dense<e3m2_k>(env, "dot_e3m2_skylake", nk_dot_e3m2_skylake);
        run_dense<e2m3_k>(env, "dot_e2m3_skylake", nk_dot_e2m3_skylake);
        run_dense<e2m1_k>(env, "dot_e2m1_skylake", nk_dot_e2m1_skylake);
        run_dense<nvfp4_k>(env, "dot_nvfp4_skylake", nk_dot_nvfp4_skylake);
        run_dense<i8_k>(env, "dot_i8_skylake", nk_dot_i8_skylake);
        run_dense<u8_k>(env, "dot_u8_skylake", nk_dot_u8_skylake);
    }
#endif

#if NUMKONG_TARGET_ICELAKE
    if (section(env, "Dot Products Ice Lake", nk_cap_icelake_k)) {
        run_dense<e4m3_k>(env, "dot_e4m3_icelake", nk_dot_e4m3_icelake);
        run_dense<e3m2_k>(env, "dot_e3m2_icelake", nk_dot_e3m2_icelake);
        run_dense<e2m3_k>(env, "dot_e2m3_icelake", nk_dot_e2m3_icelake);
        run_dense<nvfp4_k>(env, "dot_nvfp4_icelake", nk_dot_nvfp4_icelake);
        run_dense<i8_k>(env, "dot_i8_icelake", nk_dot_i8_icelake);
        run_dense<i4_k>(env, "dot_i4_icelake", nk_dot_i4_icelake);
        run_dense<u8_k>(env, "dot_u8_icelake", nk_dot_u8_icelake);
        run_dense<u4_k>(env, "dot_u4_icelake", nk_dot_u4_icelake);
        run_dense<u1_k>(env, "dot_u1_icelake", nk_dot_u1_icelake);
    }
#endif

#if NUMKONG_TARGET_ALDER
    if (section(env, "Dot Products Alder", nk_cap_alder_k)) {
        run_dense<e2m3_k>(env, "dot_e2m3_alder", nk_dot_e2m3_alder);
        run_dense<e2m1_k>(env, "dot_e2m1_alder", nk_dot_e2m1_alder);
        run_dense<i8_k>(env, "dot_i8_alder", nk_dot_i8_alder);
        run_dense<u8_k>(env, "dot_u8_alder", nk_dot_u8_alder);
    }
#endif

#if NUMKONG_TARGET_SIERRA
    if (section(env, "Dot Products Sierra", nk_cap_sierra_k)) {
        run_dense<e2m3_k>(env, "dot_e2m3_sierra", nk_dot_e2m3_sierra);
        run_dense<e2m1_k>(env, "dot_e2m1_sierra", nk_dot_e2m1_sierra);
        run_dense<nvfp4_k>(env, "dot_nvfp4_sierra", nk_dot_nvfp4_sierra);
        run_dense<i8_k>(env, "dot_i8_sierra", nk_dot_i8_sierra);
        run_dense<u8_k>(env, "dot_u8_sierra", nk_dot_u8_sierra);
    }
#endif

#if NUMKONG_TARGET_GENOA
    if (section(env, "Dot Products Genoa", nk_cap_genoa_k)) {
        run_dense<bf16c_k>(env, "dot_bf16c_genoa", nk_dot_bf16c_genoa);
        run_dense<bf16c_k>(env, "vdot_bf16c_genoa", nk_vdot_bf16c_genoa);
        run_dense<bf16_k>(env, "dot_bf16_genoa", nk_dot_bf16_genoa);
        run_dense<e5m2_k>(env, "dot_e5m2_genoa", nk_dot_e5m2_genoa);
    }
#endif

#if NUMKONG_TARGET_DIAMOND
    if (section(env, "Dot Products Diamond", nk_cap_diamond_k)) {
        run_dense<f16_k>(env, "dot_f16_diamond", nk_dot_f16_diamond);
        run_dense<e5m2_k>(env, "dot_e5m2_diamond", nk_dot_e5m2_diamond);
        run_dense<e4m3_k>(env, "dot_e4m3_diamond", nk_dot_e4m3_diamond);
        run_dense<nvfp4_k>(env, "dot_nvfp4_diamond", nk_dot_nvfp4_diamond);
    }
#endif

#if NUMKONG_TARGET_RVV
    if (section(env, "Dot Products RVV", nk_cap_rvv_k)) {
        run_dense<f64_k>(env, "dot_f64_rvv", nk_dot_f64_rvv);
        run_dense<f32_k>(env, "dot_f32_rvv", nk_dot_f32_rvv);
        run_dense<i8_k>(env, "dot_i8_rvv", nk_dot_i8_rvv);
        run_dense<u8_k>(env, "dot_u8_rvv", nk_dot_u8_rvv);
        run_dense<nvfp4_k>(env, "dot_nvfp4_rvv", nk_dot_nvfp4_rvv);
        run_dense<mxfp4_k>(env, "dot_mxfp4_rvv", nk_dot_mxfp4_rvv);
        run_dense<mxfp6e2m3_k>(env, "dot_mxfp6e2m3_rvv", nk_dot_mxfp6e2m3_rvv);
        run_dense<mxfp6e3m2_k>(env, "dot_mxfp6e3m2_rvv", nk_dot_mxfp6e3m2_rvv);
        run_dense<mxfp8e4m3_k>(env, "dot_mxfp8e4m3_rvv", nk_dot_mxfp8e4m3_rvv);
        run_dense<mxfp8e5m2_k>(env, "dot_mxfp8e5m2_rvv", nk_dot_mxfp8e5m2_rvv);
        run_dense<u1_k>(env, "dot_u1_rvv", nk_dot_u1_rvv);
    }
#endif

#if NUMKONG_TARGET_V128RELAXED
    if (section(env, "Dot Products V128 Relaxed", nk_cap_v128relaxed_k)) {
        run_dense<f64c_k>(env, "dot_f64c_v128relaxed", nk_dot_f64c_v128relaxed);
        run_dense<f64c_k>(env, "vdot_f64c_v128relaxed", nk_vdot_f64c_v128relaxed);
        run_dense<f32c_k>(env, "dot_f32c_v128relaxed", nk_dot_f32c_v128relaxed);
        run_dense<f32c_k>(env, "vdot_f32c_v128relaxed", nk_vdot_f32c_v128relaxed);
        run_dense<f64_k>(env, "dot_f64_v128relaxed", nk_dot_f64_v128relaxed);
        run_dense<f32_k>(env, "dot_f32_v128relaxed", nk_dot_f32_v128relaxed);
        run_dense<bf16_k>(env, "dot_bf16_v128relaxed", nk_dot_bf16_v128relaxed);
        run_dense<f16_k>(env, "dot_f16_v128relaxed", nk_dot_f16_v128relaxed);
        run_dense<e5m2_k>(env, "dot_e5m2_v128relaxed", nk_dot_e5m2_v128relaxed);
        run_dense<e4m3_k>(env, "dot_e4m3_v128relaxed", nk_dot_e4m3_v128relaxed);
        run_dense<e3m2_k>(env, "dot_e3m2_v128relaxed", nk_dot_e3m2_v128relaxed);
        run_dense<e2m3_k>(env, "dot_e2m3_v128relaxed", nk_dot_e2m3_v128relaxed);
        run_dense<e2m1_k>(env, "dot_e2m1_v128relaxed", nk_dot_e2m1_v128relaxed);
        run_dense<nvfp4_k>(env, "dot_nvfp4_v128relaxed", nk_dot_nvfp4_v128relaxed);
        run_dense<mxfp4_k>(env, "dot_mxfp4_v128relaxed", nk_dot_mxfp4_v128relaxed);
        run_dense<mxfp6e2m3_k>(env, "dot_mxfp6e2m3_v128relaxed", nk_dot_mxfp6e2m3_v128relaxed);
        run_dense<mxfp6e3m2_k>(env, "dot_mxfp6e3m2_v128relaxed", nk_dot_mxfp6e3m2_v128relaxed);
        run_dense<mxfp8e4m3_k>(env, "dot_mxfp8e4m3_v128relaxed", nk_dot_mxfp8e4m3_v128relaxed);
        run_dense<mxfp8e5m2_k>(env, "dot_mxfp8e5m2_v128relaxed", nk_dot_mxfp8e5m2_v128relaxed);
        run_dense<i8_k>(env, "dot_i8_v128relaxed", nk_dot_i8_v128relaxed);
        run_dense<i4_k>(env, "dot_i4_v128relaxed", nk_dot_i4_v128relaxed);
        run_dense<u8_k>(env, "dot_u8_v128relaxed", nk_dot_u8_v128relaxed);
        run_dense<u4_k>(env, "dot_u4_v128relaxed", nk_dot_u4_v128relaxed);
    }
#endif

#if NUMKONG_TARGET_V128
    if (section(env, "Dot Products V128", nk_cap_v128_k)) {
        run_dense<bf16_k>(env, "dot_bf16_v128", nk_dot_bf16_v128);
        run_dense<i8_k>(env, "dot_i8_v128", nk_dot_i8_v128);
        run_dense<u8_k>(env, "dot_u8_v128", nk_dot_u8_v128);
        run_dense<u1_k>(env, "dot_u1_v128", nk_dot_u1_v128);
    }
#endif

#if NUMKONG_TARGET_LOONGSONASX
    if (section(env, "Dot Products LoongArch LASX", nk_cap_loongsonasx_k)) {
        run_dense<f64_k>(env, "dot_f64_loongsonasx", nk_dot_f64_loongsonasx);
        run_dense<f32_k>(env, "dot_f32_loongsonasx", nk_dot_f32_loongsonasx);
        run_dense<bf16_k>(env, "dot_bf16_loongsonasx", nk_dot_bf16_loongsonasx);
        run_dense<i8_k>(env, "dot_i8_loongsonasx", nk_dot_i8_loongsonasx);
        run_dense<u8_k>(env, "dot_u8_loongsonasx", nk_dot_u8_loongsonasx);
    }
#endif

    // Serial fallbacks
    section(env, "Dot Products Serial", nk_cap_serial_k);
    run_dense<f64c_k>(env, "dot_f64c_serial", nk_dot_f64c_serial);
    run_dense<f64c_k>(env, "vdot_f64c_serial", nk_vdot_f64c_serial);
    run_dense<f32c_k>(env, "dot_f32c_serial", nk_dot_f32c_serial);
    run_dense<f32c_k>(env, "vdot_f32c_serial", nk_vdot_f32c_serial);
    run_dense<bf16c_k>(env, "dot_bf16c_serial", nk_dot_bf16c_serial);
    run_dense<bf16c_k>(env, "vdot_bf16c_serial", nk_vdot_bf16c_serial);
    run_dense<f16c_k>(env, "dot_f16c_serial", nk_dot_f16c_serial);
    run_dense<f16c_k>(env, "vdot_f16c_serial", nk_vdot_f16c_serial);
    run_dense<f64_k>(env, "dot_f64_serial", nk_dot_f64_serial);
    run_dense<f32_k>(env, "dot_f32_serial", nk_dot_f32_serial);
    run_dense<bf16_k>(env, "dot_bf16_serial", nk_dot_bf16_serial);
    run_dense<f16_k>(env, "dot_f16_serial", nk_dot_f16_serial);
    run_dense<e5m2_k>(env, "dot_e5m2_serial", nk_dot_e5m2_serial);
    run_dense<e4m3_k>(env, "dot_e4m3_serial", nk_dot_e4m3_serial);
    run_dense<e3m2_k>(env, "dot_e3m2_serial", nk_dot_e3m2_serial);
    run_dense<e2m3_k>(env, "dot_e2m3_serial", nk_dot_e2m3_serial);
    run_dense<e2m1_k>(env, "dot_e2m1_serial", nk_dot_e2m1_serial);
    run_dense<nvfp4_k>(env, "dot_nvfp4_serial", nk_dot_nvfp4_serial);
    run_dense<mxfp4_k>(env, "dot_mxfp4_serial", nk_dot_mxfp4_serial);
    run_dense<mxfp6e2m3_k>(env, "dot_mxfp6e2m3_serial", nk_dot_mxfp6e2m3_serial);
    run_dense<mxfp6e3m2_k>(env, "dot_mxfp6e3m2_serial", nk_dot_mxfp6e3m2_serial);
    run_dense<mxfp8e4m3_k>(env, "dot_mxfp8e4m3_serial", nk_dot_mxfp8e4m3_serial);
    run_dense<mxfp8e5m2_k>(env, "dot_mxfp8e5m2_serial", nk_dot_mxfp8e5m2_serial);
    run_dense<i8_k>(env, "dot_i8_serial", nk_dot_i8_serial);
    run_dense<i4_k>(env, "dot_i4_serial", nk_dot_i4_serial);
    run_dense<u8_k>(env, "dot_u8_serial", nk_dot_u8_serial);
    run_dense<u4_k>(env, "dot_u4_serial", nk_dot_u4_serial);
    run_dense<u1_k>(env, "dot_u1_serial", nk_dot_u1_serial);
}

} // namespace ashvardanian::numkong::bench
