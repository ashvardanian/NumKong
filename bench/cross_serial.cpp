/**
 *  @file bench/cross_serial.cpp
 *  @author Ash Vardanian
 *  @date January 14, 2025
 *  @brief Batch operation benchmarks, serial fallback.
 */

#include "numkong/attention.h" // `nk_attention_pack_size_bf16_serial`
#include "numkong/dot.h"       // `nk_cap_serial_k`
#include "numkong/dots.h"     // `nk_dots_pack_size_f32_serial`
#include "numkong/sets.h"     // `nk_hammings_packed_u1_serial`
#include "numkong/spatials.h" // `nk_angulars_packed_f32_serial`

#include "cross.hpp" // `run_dots_packed`

namespace ashvardanian::numkong::bench {

void bench_cross_serial(bench_settings_t const &env) {
    constexpr nk_dtype_t f64_k = nk_f64_k;
    constexpr nk_dtype_t f32_k = nk_f32_k;
    constexpr nk_dtype_t bf16_k = nk_bf16_k;
    constexpr nk_dtype_t f16_k = nk_f16_k;
    constexpr nk_dtype_t e5m2_k = nk_e5m2_k;
    constexpr nk_dtype_t e4m3_k = nk_e4m3_k;
    constexpr nk_dtype_t e3m2_k = nk_e3m2_k;
    constexpr nk_dtype_t e2m3_k = nk_e2m3_k;
    constexpr nk_dtype_t e2m1_k = nk_e2m1_k;
    constexpr nk_dtype_t i8_k = nk_i8_k;
    constexpr nk_dtype_t i4_k = nk_i4_k;
    constexpr nk_dtype_t u8_k = nk_u8_k;
    constexpr nk_dtype_t u4_k = nk_u4_k;
    constexpr nk_dtype_t u1_k = nk_u1_k;

    section(env, "Cross Serial", nk_cap_serial_k);
    run_dots_packed<f64_k>(env, "dots_packed_f64_serial", nk_dots_pack_size_f64_serial, nk_dots_pack_f64_serial,
                           nk_dots_packed_f64_serial);
    run_dots_packed<f32_k>(env, "dots_packed_f32_serial", nk_dots_pack_size_f32_serial, nk_dots_pack_f32_serial,
                           nk_dots_packed_f32_serial);
    run_dots_packed<bf16_k>(env, "dots_packed_bf16_serial", nk_dots_pack_size_bf16_serial, nk_dots_pack_bf16_serial,
                            nk_dots_packed_bf16_serial);
    run_dots_packed_gradients<bf16_k>(env, "dots_packed_gradients_bf16_serial", nk_dots_packed_gradients_bf16_serial);
    run_dots_packed_gradients<f16_k>(env, "dots_packed_gradients_f16_serial", nk_dots_packed_gradients_f16_serial);
    run_dots_packed<f16_k>(env, "dots_packed_f16_serial", nk_dots_pack_size_f16_serial, nk_dots_pack_f16_serial,
                           nk_dots_packed_f16_serial);
    run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_serial", nk_dots_pack_size_e5m2_serial, nk_dots_pack_e5m2_serial,
                            nk_dots_packed_e5m2_serial);
    run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_serial", nk_dots_pack_size_e4m3_serial, nk_dots_pack_e4m3_serial,
                            nk_dots_packed_e4m3_serial);
    run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_serial", nk_dots_pack_size_e3m2_serial, nk_dots_pack_e3m2_serial,
                            nk_dots_packed_e3m2_serial);
    run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_serial", nk_dots_pack_size_e2m3_serial, nk_dots_pack_e2m3_serial,
                            nk_dots_packed_e2m3_serial);
    run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_serial", nk_dots_pack_size_e2m1_serial, nk_dots_pack_e2m1_serial,
                            nk_dots_packed_e2m1_serial);
    run_dots_packed<nk_mxfp6e2m3_k>(env, "dots_packed_mxfp6e2m3_serial", nk_dots_pack_size_mxfp6e2m3_serial,
                                    nk_dots_pack_mxfp6e2m3_serial, nk_dots_packed_mxfp6e2m3_serial);
    run_dots_symmetric<nk_mxfp6e2m3_k>(env, "dots_symmetric_mxfp6e2m3_serial", nk_dots_symmetric_mxfp6e2m3_serial);
    run_angulars_packed<nk_mxfp6e2m3_k>(env, "angulars_packed_mxfp6e2m3_serial", nk_dots_pack_size_mxfp6e2m3_serial,
                                        nk_dots_pack_mxfp6e2m3_serial, nk_angulars_packed_mxfp6e2m3_serial);
    run_angulars_symmetric<nk_mxfp6e2m3_k>(env, "angulars_symmetric_mxfp6e2m3_serial",
                                           nk_angulars_symmetric_mxfp6e2m3_serial);
    run_euclideans_packed<nk_mxfp6e2m3_k>(env, "euclideans_packed_mxfp6e2m3_serial", nk_dots_pack_size_mxfp6e2m3_serial,
                                          nk_dots_pack_mxfp6e2m3_serial, nk_euclideans_packed_mxfp6e2m3_serial);
    run_euclideans_symmetric<nk_mxfp6e2m3_k>(env, "euclideans_symmetric_mxfp6e2m3_serial",
                                             nk_euclideans_symmetric_mxfp6e2m3_serial);
    run_dots_packed<nk_mxfp6e3m2_k>(env, "dots_packed_mxfp6e3m2_serial", nk_dots_pack_size_mxfp6e3m2_serial,
                                    nk_dots_pack_mxfp6e3m2_serial, nk_dots_packed_mxfp6e3m2_serial);
    run_dots_symmetric<nk_mxfp6e3m2_k>(env, "dots_symmetric_mxfp6e3m2_serial", nk_dots_symmetric_mxfp6e3m2_serial);
    run_angulars_packed<nk_mxfp6e3m2_k>(env, "angulars_packed_mxfp6e3m2_serial", nk_dots_pack_size_mxfp6e3m2_serial,
                                        nk_dots_pack_mxfp6e3m2_serial, nk_angulars_packed_mxfp6e3m2_serial);
    run_angulars_symmetric<nk_mxfp6e3m2_k>(env, "angulars_symmetric_mxfp6e3m2_serial",
                                           nk_angulars_symmetric_mxfp6e3m2_serial);
    run_euclideans_packed<nk_mxfp6e3m2_k>(env, "euclideans_packed_mxfp6e3m2_serial", nk_dots_pack_size_mxfp6e3m2_serial,
                                          nk_dots_pack_mxfp6e3m2_serial, nk_euclideans_packed_mxfp6e3m2_serial);
    run_euclideans_symmetric<nk_mxfp6e3m2_k>(env, "euclideans_symmetric_mxfp6e3m2_serial",
                                             nk_euclideans_symmetric_mxfp6e3m2_serial);
    run_dots_packed<nk_nvfp4_k>(env, "dots_packed_nvfp4_serial", nk_dots_pack_size_nvfp4_serial,
                                nk_dots_pack_nvfp4_serial, nk_dots_packed_nvfp4_serial);
    run_dots_packed<nk_mxfp4_k>(env, "dots_packed_mxfp4_serial", nk_dots_pack_size_mxfp4_serial,
                                nk_dots_pack_mxfp4_serial, nk_dots_packed_mxfp4_serial);
    run_dots_packed<nk_mxfp8e4m3_k>(env, "dots_packed_mxfp8e4m3_serial", nk_dots_pack_size_mxfp8e4m3_serial,
                                    nk_dots_pack_mxfp8e4m3_serial, nk_dots_packed_mxfp8e4m3_serial);
    run_dots_packed<nk_mxfp8e5m2_k>(env, "dots_packed_mxfp8e5m2_serial", nk_dots_pack_size_mxfp8e5m2_serial,
                                    nk_dots_pack_mxfp8e5m2_serial, nk_dots_packed_mxfp8e5m2_serial);
    run_dots_packed<i8_k>(env, "dots_packed_i8_serial", nk_dots_pack_size_i8_serial, nk_dots_pack_i8_serial,
                          nk_dots_packed_i8_serial);
    run_dots_packed<i4_k>(env, "dots_packed_i4_serial", nk_dots_pack_size_i4_serial, nk_dots_pack_i4_serial,
                          nk_dots_packed_i4_serial);
    run_dots_packed<u8_k>(env, "dots_packed_u8_serial", nk_dots_pack_size_u8_serial, nk_dots_pack_u8_serial,
                          nk_dots_packed_u8_serial);
    run_dots_packed<u4_k>(env, "dots_packed_u4_serial", nk_dots_pack_size_u4_serial, nk_dots_pack_u4_serial,
                          nk_dots_packed_u4_serial);
    run_dots_packed<u1_k>(env, "dots_packed_u1_serial", nk_dots_pack_size_u1_serial, nk_dots_pack_u1_serial,
                          nk_dots_packed_u1_serial);

    run_dots_symmetric<f64_k>(env, "dots_symmetric_f64_serial", nk_dots_symmetric_f64_serial);
    run_dots_symmetric<f32_k>(env, "dots_symmetric_f32_serial", nk_dots_symmetric_f32_serial);
    run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_serial", nk_dots_symmetric_bf16_serial);
    run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_serial", nk_dots_symmetric_f16_serial);
    run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_serial", nk_dots_symmetric_e5m2_serial);
    run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_serial", nk_dots_symmetric_e4m3_serial);
    run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_serial", nk_dots_symmetric_e3m2_serial);
    run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_serial", nk_dots_symmetric_e2m3_serial);
    run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_serial", nk_dots_symmetric_e2m1_serial);
    run_dots_symmetric<nk_nvfp4_k>(env, "dots_symmetric_nvfp4_serial", nk_dots_symmetric_nvfp4_serial);
    run_dots_symmetric<nk_mxfp4_k>(env, "dots_symmetric_mxfp4_serial", nk_dots_symmetric_mxfp4_serial);
    run_dots_symmetric<nk_mxfp8e4m3_k>(env, "dots_symmetric_mxfp8e4m3_serial", nk_dots_symmetric_mxfp8e4m3_serial);
    run_dots_symmetric<nk_mxfp8e5m2_k>(env, "dots_symmetric_mxfp8e5m2_serial", nk_dots_symmetric_mxfp8e5m2_serial);
    run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_serial", nk_dots_symmetric_i8_serial);
    run_dots_symmetric<i4_k>(env, "dots_symmetric_i4_serial", nk_dots_symmetric_i4_serial);
    run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_serial", nk_dots_symmetric_u8_serial);
    run_dots_symmetric<u4_k>(env, "dots_symmetric_u4_serial", nk_dots_symmetric_u4_serial);
    run_dots_symmetric<u1_k>(env, "dots_symmetric_u1_serial", nk_dots_symmetric_u1_serial);

    run_hammings_packed<u1_k>(env, "hammings_packed_u1_serial", nk_dots_pack_size_u1_serial, nk_dots_pack_u1_serial,
                              nk_hammings_packed_u1_serial);
    run_hammings_symmetric<u1_k>(env, "hammings_symmetric_u1_serial", nk_hammings_symmetric_u1_serial);
    run_jaccards_packed<u1_k>(env, "jaccards_packed_u1_serial", nk_dots_pack_size_u1_serial, nk_dots_pack_u1_serial,
                              nk_jaccards_packed_u1_serial);
    run_jaccards_symmetric<u1_k>(env, "jaccards_symmetric_u1_serial", nk_jaccards_symmetric_u1_serial);

    run_angulars_packed<f32_k>(env, "angulars_packed_f32_serial", nk_dots_pack_size_f32_serial, nk_dots_pack_f32_serial,
                               nk_angulars_packed_f32_serial);
    run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_serial", nk_dots_pack_size_bf16_serial,
                                nk_dots_pack_bf16_serial, nk_angulars_packed_bf16_serial);
    run_angulars_packed<f16_k>(env, "angulars_packed_f16_serial", nk_dots_pack_size_f16_serial, nk_dots_pack_f16_serial,
                               nk_angulars_packed_f16_serial);
    run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_serial", nk_dots_pack_size_e4m3_serial,
                                nk_dots_pack_e4m3_serial, nk_angulars_packed_e4m3_serial);
    run_angulars_symmetric<f32_k>(env, "angulars_symmetric_f32_serial", nk_angulars_symmetric_f32_serial);
    run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_serial", nk_angulars_symmetric_bf16_serial);
    run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_serial", nk_angulars_symmetric_f16_serial);
    run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_serial", nk_angulars_symmetric_e4m3_serial);
    run_euclideans_packed<f32_k>(env, "euclideans_packed_f32_serial", nk_dots_pack_size_f32_serial,
                                 nk_dots_pack_f32_serial, nk_euclideans_packed_f32_serial);
    run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_serial", nk_dots_pack_size_bf16_serial,
                                  nk_dots_pack_bf16_serial, nk_euclideans_packed_bf16_serial);
    run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_serial", nk_dots_pack_size_f16_serial,
                                 nk_dots_pack_f16_serial, nk_euclideans_packed_f16_serial);
    run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_serial", nk_dots_pack_size_e4m3_serial,
                                  nk_dots_pack_e4m3_serial, nk_euclideans_packed_e4m3_serial);
    run_euclideans_symmetric<f32_k>(env, "euclideans_symmetric_f32_serial", nk_euclideans_symmetric_f32_serial);
    run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_serial", nk_euclideans_symmetric_bf16_serial);
    run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_serial", nk_euclideans_symmetric_f16_serial);
    run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_serial", nk_euclideans_symmetric_e4m3_serial);

    run_angulars_packed<f64_k>(env, "angulars_packed_f64_serial", nk_dots_pack_size_f64_serial, nk_dots_pack_f64_serial,
                               nk_angulars_packed_f64_serial);
    run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_serial", nk_dots_pack_size_e5m2_serial,
                                nk_dots_pack_e5m2_serial, nk_angulars_packed_e5m2_serial);
    run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_serial", nk_dots_pack_size_e3m2_serial,
                                nk_dots_pack_e3m2_serial, nk_angulars_packed_e3m2_serial);
    run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_serial", nk_dots_pack_size_e2m3_serial,
                                nk_dots_pack_e2m3_serial, nk_angulars_packed_e2m3_serial);
    run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_serial", nk_dots_pack_size_e2m1_serial,
                                nk_dots_pack_e2m1_serial, nk_angulars_packed_e2m1_serial);
    run_angulars_packed<nk_nvfp4_k>(env, "angulars_packed_nvfp4_serial", nk_dots_pack_size_nvfp4_serial,
                                    nk_dots_pack_nvfp4_serial, nk_angulars_packed_nvfp4_serial);
    run_angulars_packed<nk_mxfp4_k>(env, "angulars_packed_mxfp4_serial", nk_dots_pack_size_mxfp4_serial,
                                    nk_dots_pack_mxfp4_serial, nk_angulars_packed_mxfp4_serial);
    run_angulars_packed<nk_mxfp8e4m3_k>(env, "angulars_packed_mxfp8e4m3_serial", nk_dots_pack_size_mxfp8e4m3_serial,
                                        nk_dots_pack_mxfp8e4m3_serial, nk_angulars_packed_mxfp8e4m3_serial);
    run_angulars_packed<nk_mxfp8e5m2_k>(env, "angulars_packed_mxfp8e5m2_serial", nk_dots_pack_size_mxfp8e5m2_serial,
                                        nk_dots_pack_mxfp8e5m2_serial, nk_angulars_packed_mxfp8e5m2_serial);
    run_angulars_packed<i8_k>(env, "angulars_packed_i8_serial", nk_dots_pack_size_i8_serial, nk_dots_pack_i8_serial,
                              nk_angulars_packed_i8_serial);
    run_angulars_packed<i4_k>(env, "angulars_packed_i4_serial", nk_dots_pack_size_i4_serial, nk_dots_pack_i4_serial,
                              nk_angulars_packed_i4_serial);
    run_angulars_packed<u8_k>(env, "angulars_packed_u8_serial", nk_dots_pack_size_u8_serial, nk_dots_pack_u8_serial,
                              nk_angulars_packed_u8_serial);
    run_angulars_packed<u4_k>(env, "angulars_packed_u4_serial", nk_dots_pack_size_u4_serial, nk_dots_pack_u4_serial,
                              nk_angulars_packed_u4_serial);
    run_angulars_symmetric<f64_k>(env, "angulars_symmetric_f64_serial", nk_angulars_symmetric_f64_serial);
    run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_serial", nk_angulars_symmetric_e5m2_serial);
    run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_serial", nk_angulars_symmetric_e3m2_serial);
    run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_serial", nk_angulars_symmetric_e2m3_serial);
    run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_serial", nk_angulars_symmetric_e2m1_serial);
    run_angulars_symmetric<nk_nvfp4_k>(env, "angulars_symmetric_nvfp4_serial", nk_angulars_symmetric_nvfp4_serial);
    run_angulars_symmetric<nk_mxfp4_k>(env, "angulars_symmetric_mxfp4_serial", nk_angulars_symmetric_mxfp4_serial);
    run_angulars_symmetric<nk_mxfp8e4m3_k>(env, "angulars_symmetric_mxfp8e4m3_serial",
                                           nk_angulars_symmetric_mxfp8e4m3_serial);
    run_angulars_symmetric<nk_mxfp8e5m2_k>(env, "angulars_symmetric_mxfp8e5m2_serial",
                                           nk_angulars_symmetric_mxfp8e5m2_serial);
    run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_serial", nk_angulars_symmetric_i8_serial);
    run_angulars_symmetric<i4_k>(env, "angulars_symmetric_i4_serial", nk_angulars_symmetric_i4_serial);
    run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_serial", nk_angulars_symmetric_u8_serial);
    run_angulars_symmetric<u4_k>(env, "angulars_symmetric_u4_serial", nk_angulars_symmetric_u4_serial);
    run_euclideans_packed<f64_k>(env, "euclideans_packed_f64_serial", nk_dots_pack_size_f64_serial,
                                 nk_dots_pack_f64_serial, nk_euclideans_packed_f64_serial);
    run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_serial", nk_dots_pack_size_e5m2_serial,
                                  nk_dots_pack_e5m2_serial, nk_euclideans_packed_e5m2_serial);
    run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_serial", nk_dots_pack_size_e3m2_serial,
                                  nk_dots_pack_e3m2_serial, nk_euclideans_packed_e3m2_serial);
    run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_serial", nk_dots_pack_size_e2m3_serial,
                                  nk_dots_pack_e2m3_serial, nk_euclideans_packed_e2m3_serial);
    run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_serial", nk_dots_pack_size_e2m1_serial,
                                  nk_dots_pack_e2m1_serial, nk_euclideans_packed_e2m1_serial);
    run_euclideans_packed<nk_nvfp4_k>(env, "euclideans_packed_nvfp4_serial", nk_dots_pack_size_nvfp4_serial,
                                      nk_dots_pack_nvfp4_serial, nk_euclideans_packed_nvfp4_serial);
    run_euclideans_packed<nk_mxfp4_k>(env, "euclideans_packed_mxfp4_serial", nk_dots_pack_size_mxfp4_serial,
                                      nk_dots_pack_mxfp4_serial, nk_euclideans_packed_mxfp4_serial);
    run_euclideans_packed<nk_mxfp8e4m3_k>(env, "euclideans_packed_mxfp8e4m3_serial", nk_dots_pack_size_mxfp8e4m3_serial,
                                          nk_dots_pack_mxfp8e4m3_serial, nk_euclideans_packed_mxfp8e4m3_serial);
    run_euclideans_packed<nk_mxfp8e5m2_k>(env, "euclideans_packed_mxfp8e5m2_serial", nk_dots_pack_size_mxfp8e5m2_serial,
                                          nk_dots_pack_mxfp8e5m2_serial, nk_euclideans_packed_mxfp8e5m2_serial);
    run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_serial", nk_dots_pack_size_i8_serial, nk_dots_pack_i8_serial,
                                nk_euclideans_packed_i8_serial);
    run_euclideans_packed<i4_k>(env, "euclideans_packed_i4_serial", nk_dots_pack_size_i4_serial, nk_dots_pack_i4_serial,
                                nk_euclideans_packed_i4_serial);
    run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_serial", nk_dots_pack_size_u8_serial, nk_dots_pack_u8_serial,
                                nk_euclideans_packed_u8_serial);
    run_euclideans_packed<u4_k>(env, "euclideans_packed_u4_serial", nk_dots_pack_size_u4_serial, nk_dots_pack_u4_serial,
                                nk_euclideans_packed_u4_serial);
    run_euclideans_symmetric<f64_k>(env, "euclideans_symmetric_f64_serial", nk_euclideans_symmetric_f64_serial);
    run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_serial", nk_euclideans_symmetric_e5m2_serial);
    run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_serial", nk_euclideans_symmetric_e3m2_serial);
    run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_serial", nk_euclideans_symmetric_e2m3_serial);
    run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_serial", nk_euclideans_symmetric_e2m1_serial);
    run_euclideans_symmetric<nk_nvfp4_k>(env, "euclideans_symmetric_nvfp4_serial",
                                         nk_euclideans_symmetric_nvfp4_serial);
    run_euclideans_symmetric<nk_mxfp4_k>(env, "euclideans_symmetric_mxfp4_serial",
                                         nk_euclideans_symmetric_mxfp4_serial);
    run_euclideans_symmetric<nk_mxfp8e4m3_k>(env, "euclideans_symmetric_mxfp8e4m3_serial",
                                             nk_euclideans_symmetric_mxfp8e4m3_serial);
    run_euclideans_symmetric<nk_mxfp8e5m2_k>(env, "euclideans_symmetric_mxfp8e5m2_serial",
                                             nk_euclideans_symmetric_mxfp8e5m2_serial);
    run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_serial", nk_euclideans_symmetric_i8_serial);
    run_euclideans_symmetric<i4_k>(env, "euclideans_symmetric_i4_serial", nk_euclideans_symmetric_i4_serial);
    run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_serial", nk_euclideans_symmetric_u8_serial);
    run_euclideans_symmetric<u4_k>(env, "euclideans_symmetric_u4_serial", nk_euclideans_symmetric_u4_serial);

    run_attention<bf16_k>(env, "attention_packed_bf16_serial", nk_attention_pack_size_bf16_serial,
                          nk_attention_pack_bf16_serial, nk_attention_packed_bf16_serial);
    run_attention<f16_k>(env, "attention_packed_f16_serial", nk_attention_pack_size_f16_serial,
                         nk_attention_pack_f16_serial, nk_attention_packed_f16_serial);
    run_attention<e4m3_k>(env, "attention_packed_e4m3_serial", nk_attention_pack_size_e4m3_serial,
                          nk_attention_pack_e4m3_serial, nk_attention_packed_e4m3_serial);
    run_attention<i8_k>(env, "attention_packed_i8_serial", nk_attention_pack_size_i8_serial,
                        nk_attention_pack_i8_serial, nk_attention_packed_i8_serial);
    run_attention<nk_nvfp4_k>(env, "attention_packed_nvfp4_serial", nk_attention_pack_size_nvfp4_serial,
                              nk_attention_pack_nvfp4_serial, nk_attention_packed_nvfp4_serial);
    run_attention<nk_mxfp4_k>(env, "attention_packed_mxfp4_serial", nk_attention_pack_size_mxfp4_serial,
                              nk_attention_pack_mxfp4_serial, nk_attention_packed_mxfp4_serial);
    run_attention<nk_mxfp6e2m3_k>(env, "attention_packed_mxfp6e2m3_serial", nk_attention_pack_size_mxfp6e2m3_serial,
                                  nk_attention_pack_mxfp6e2m3_serial, nk_attention_packed_mxfp6e2m3_serial);
    run_attention<nk_mxfp6e3m2_k>(env, "attention_packed_mxfp6e3m2_serial", nk_attention_pack_size_mxfp6e3m2_serial,
                                  nk_attention_pack_mxfp6e3m2_serial, nk_attention_packed_mxfp6e3m2_serial);
    run_attention<nk_mxfp8e4m3_k>(env, "attention_packed_mxfp8e4m3_serial", nk_attention_pack_size_mxfp8e4m3_serial,
                                  nk_attention_pack_mxfp8e4m3_serial, nk_attention_packed_mxfp8e4m3_serial);
    run_attention<nk_mxfp8e5m2_k>(env, "attention_packed_mxfp8e5m2_serial", nk_attention_pack_size_mxfp8e5m2_serial,
                                  nk_attention_pack_mxfp8e5m2_serial, nk_attention_packed_mxfp8e5m2_serial);
    run_attention_gradients<bf16_k>(env, "attention_packed_gradients_bf16_serial", nk_attention_pack_size_bf16_serial,
                                    nk_attention_pack_bf16_serial, nk_attention_packed_bf16_serial,
                                    nk_attention_packed_gradients_bf16_serial);
    run_attention_gradients<nk_nvfp4_k>(env, "attention_packed_gradients_nvfp4_serial",
                                        nk_attention_pack_size_nvfp4_serial, nk_attention_pack_nvfp4_serial,
                                        nk_attention_packed_nvfp4_serial, nk_attention_packed_gradients_nvfp4_serial);
    run_attention_gradients<nk_mxfp4_k>(env, "attention_packed_gradients_mxfp4_serial",
                                        nk_attention_pack_size_mxfp4_serial, nk_attention_pack_mxfp4_serial,
                                        nk_attention_packed_mxfp4_serial, nk_attention_packed_gradients_mxfp4_serial);
    run_attention_gradients<nk_mxfp6e2m3_k>(env, "attention_packed_gradients_mxfp6e2m3_serial",
                                            nk_attention_pack_size_mxfp6e2m3_serial, nk_attention_pack_mxfp6e2m3_serial,
                                            nk_attention_packed_mxfp6e2m3_serial,
                                            nk_attention_packed_gradients_mxfp6e2m3_serial);
    run_attention_gradients<nk_mxfp6e3m2_k>(env, "attention_packed_gradients_mxfp6e3m2_serial",
                                            nk_attention_pack_size_mxfp6e3m2_serial, nk_attention_pack_mxfp6e3m2_serial,
                                            nk_attention_packed_mxfp6e3m2_serial,
                                            nk_attention_packed_gradients_mxfp6e3m2_serial);
    run_attention_gradients<nk_mxfp8e4m3_k>(env, "attention_packed_gradients_mxfp8e4m3_serial",
                                            nk_attention_pack_size_mxfp8e4m3_serial, nk_attention_pack_mxfp8e4m3_serial,
                                            nk_attention_packed_mxfp8e4m3_serial,
                                            nk_attention_packed_gradients_mxfp8e4m3_serial);
    run_attention_gradients<nk_mxfp8e5m2_k>(env, "attention_packed_gradients_mxfp8e5m2_serial",
                                            nk_attention_pack_size_mxfp8e5m2_serial, nk_attention_pack_mxfp8e5m2_serial,
                                            nk_attention_packed_mxfp8e5m2_serial,
                                            nk_attention_packed_gradients_mxfp8e5m2_serial);
    run_attention_rope<f32_k>(env, "attention_rope_f32_serial", nk_attention_rope_f32_serial);
    run_attention_rope<bf16_k>(env, "attention_rope_bf16_serial", nk_attention_rope_bf16_serial);
    run_attention_rope<e4m3_k>(env, "attention_rope_e4m3_serial", nk_attention_rope_e4m3_serial);
}

} // namespace ashvardanian::numkong::bench
