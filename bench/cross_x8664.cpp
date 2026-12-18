/**
 *  @file bench/cross_x8664.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief Batch operation benchmarks, x86-64 ISA family.
 *
 *  Covers Haswell, Skylake, Ice Lake, Genoa, Diamond, Alder, Sierra, Sapphire AMX, Granite AMX, Diamond AMX.
 */

#include "numkong/attention.h" // `nk_attention_pack_size_bf16_haswell`
#include "numkong/dot.h"       // `nk_cap_haswell_k`
#include "numkong/dots.h"     // `nk_dots_pack_size_bf16_genoa`
#include "numkong/sets.h"     // `nk_hammings_packed_u1_haswell`
#include "numkong/spatials.h" // `nk_angulars_packed_bf16_genoa`

#include "cross.hpp" // `run_dots_packed`

namespace ashvardanian::numkong::bench {

void bench_cross_x8664(bench_settings_t const &env) {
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

#if NUMKONG_TARGET_HASWELL
    if (section(env, "Cross Haswell", nk_cap_haswell_k)) {

        run_dots_packed<f64_k>(env, "dots_packed_f64_haswell", nk_dots_pack_size_f64_haswell, nk_dots_pack_f64_haswell,
                               nk_dots_packed_f64_haswell);
        run_dots_packed<f32_k>(env, "dots_packed_f32_haswell", nk_dots_pack_size_f32_haswell, nk_dots_pack_f32_haswell,
                               nk_dots_packed_f32_haswell);
        run_dots_packed<bf16_k>(env, "dots_packed_bf16_haswell", nk_dots_pack_size_bf16_haswell,
                                nk_dots_pack_bf16_haswell, nk_dots_packed_bf16_haswell);
        run_dots_packed_gradients<bf16_k>(env, "dots_packed_gradients_bf16_haswell",
                                          nk_dots_packed_gradients_bf16_haswell);
        run_dots_packed_gradients<f16_k>(env, "dots_packed_gradients_f16_haswell",
                                         nk_dots_packed_gradients_f16_haswell);
        run_dots_packed<f16_k>(env, "dots_packed_f16_haswell", nk_dots_pack_size_f16_haswell, nk_dots_pack_f16_haswell,
                               nk_dots_packed_f16_haswell);
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_haswell", nk_dots_pack_size_e5m2_haswell,
                                nk_dots_pack_e5m2_haswell, nk_dots_packed_e5m2_haswell);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_haswell", nk_dots_pack_size_e4m3_haswell,
                                nk_dots_pack_e4m3_haswell, nk_dots_packed_e4m3_haswell);
        run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_haswell", nk_dots_pack_size_e3m2_haswell,
                                nk_dots_pack_e3m2_haswell, nk_dots_packed_e3m2_haswell);
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_haswell", nk_dots_pack_size_e2m3_haswell,
                                nk_dots_pack_e2m3_haswell, nk_dots_packed_e2m3_haswell);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_haswell", nk_dots_pack_size_e2m1_haswell,
                                nk_dots_pack_e2m1_haswell, nk_dots_packed_e2m1_haswell);
        run_dots_packed<i8_k>(env, "dots_packed_i8_haswell", nk_dots_pack_size_i8_haswell, nk_dots_pack_i8_haswell,
                              nk_dots_packed_i8_haswell);
        run_dots_packed<i4_k>(env, "dots_packed_i4_haswell", nk_dots_pack_size_i4_haswell, nk_dots_pack_i4_haswell,
                              nk_dots_packed_i4_haswell);
        run_dots_packed<u8_k>(env, "dots_packed_u8_haswell", nk_dots_pack_size_u8_haswell, nk_dots_pack_u8_haswell,
                              nk_dots_packed_u8_haswell);
        run_dots_packed<u4_k>(env, "dots_packed_u4_haswell", nk_dots_pack_size_u4_haswell, nk_dots_pack_u4_haswell,
                              nk_dots_packed_u4_haswell);
        run_dots_packed<u1_k>(env, "dots_packed_u1_haswell", nk_dots_pack_size_u1_haswell, nk_dots_pack_u1_haswell,
                              nk_dots_packed_u1_haswell);

        run_dots_symmetric<f64_k>(env, "dots_symmetric_f64_haswell", nk_dots_symmetric_f64_haswell);
        run_dots_symmetric<f32_k>(env, "dots_symmetric_f32_haswell", nk_dots_symmetric_f32_haswell);
        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_haswell", nk_dots_symmetric_bf16_haswell);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_haswell", nk_dots_symmetric_f16_haswell);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_haswell", nk_dots_symmetric_e5m2_haswell);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_haswell", nk_dots_symmetric_e4m3_haswell);
        run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_haswell", nk_dots_symmetric_e3m2_haswell);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_haswell", nk_dots_symmetric_e2m3_haswell);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_haswell", nk_dots_symmetric_e2m1_haswell);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_haswell", nk_dots_symmetric_i8_haswell);
        run_dots_symmetric<i4_k>(env, "dots_symmetric_i4_haswell", nk_dots_symmetric_i4_haswell);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_haswell", nk_dots_symmetric_u8_haswell);
        run_dots_symmetric<u4_k>(env, "dots_symmetric_u4_haswell", nk_dots_symmetric_u4_haswell);
        run_dots_symmetric<u1_k>(env, "dots_symmetric_u1_haswell", nk_dots_symmetric_u1_haswell);

        run_angulars_packed<f64_k>(env, "angulars_packed_f64_haswell", nk_dots_pack_size_f64_haswell,
                                   nk_dots_pack_f64_haswell, nk_angulars_packed_f64_haswell);
        run_angulars_packed<f32_k>(env, "angulars_packed_f32_haswell", nk_dots_pack_size_f32_haswell,
                                   nk_dots_pack_f32_haswell, nk_angulars_packed_f32_haswell);
        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_haswell", nk_dots_pack_size_bf16_haswell,
                                    nk_dots_pack_bf16_haswell, nk_angulars_packed_bf16_haswell);
        run_angulars_packed<f16_k>(env, "angulars_packed_f16_haswell", nk_dots_pack_size_f16_haswell,
                                   nk_dots_pack_f16_haswell, nk_angulars_packed_f16_haswell);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_haswell", nk_dots_pack_size_e5m2_haswell,
                                    nk_dots_pack_e5m2_haswell, nk_angulars_packed_e5m2_haswell);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_haswell", nk_dots_pack_size_e4m3_haswell,
                                    nk_dots_pack_e4m3_haswell, nk_angulars_packed_e4m3_haswell);
        run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_haswell", nk_dots_pack_size_e3m2_haswell,
                                    nk_dots_pack_e3m2_haswell, nk_angulars_packed_e3m2_haswell);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_haswell", nk_dots_pack_size_e2m3_haswell,
                                    nk_dots_pack_e2m3_haswell, nk_angulars_packed_e2m3_haswell);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_haswell", nk_dots_pack_size_e2m1_haswell,
                                    nk_dots_pack_e2m1_haswell, nk_angulars_packed_e2m1_haswell);
        run_angulars_packed<i8_k>(env, "angulars_packed_i8_haswell", nk_dots_pack_size_i8_haswell,
                                  nk_dots_pack_i8_haswell, nk_angulars_packed_i8_haswell);
        run_angulars_packed<i4_k>(env, "angulars_packed_i4_haswell", nk_dots_pack_size_i4_haswell,
                                  nk_dots_pack_i4_haswell, nk_angulars_packed_i4_haswell);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_haswell", nk_dots_pack_size_u8_haswell,
                                  nk_dots_pack_u8_haswell, nk_angulars_packed_u8_haswell);
        run_angulars_packed<u4_k>(env, "angulars_packed_u4_haswell", nk_dots_pack_size_u4_haswell,
                                  nk_dots_pack_u4_haswell, nk_angulars_packed_u4_haswell);

        run_angulars_symmetric<f64_k>(env, "angulars_symmetric_f64_haswell", nk_angulars_symmetric_f64_haswell);
        run_angulars_symmetric<f32_k>(env, "angulars_symmetric_f32_haswell", nk_angulars_symmetric_f32_haswell);
        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_haswell", nk_angulars_symmetric_bf16_haswell);
        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_haswell", nk_angulars_symmetric_f16_haswell);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_haswell", nk_angulars_symmetric_e5m2_haswell);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_haswell", nk_angulars_symmetric_e4m3_haswell);
        run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_haswell", nk_angulars_symmetric_e3m2_haswell);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_haswell", nk_angulars_symmetric_e2m3_haswell);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_haswell", nk_angulars_symmetric_e2m1_haswell);
        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_haswell", nk_angulars_symmetric_i8_haswell);
        run_angulars_symmetric<i4_k>(env, "angulars_symmetric_i4_haswell", nk_angulars_symmetric_i4_haswell);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_haswell", nk_angulars_symmetric_u8_haswell);
        run_angulars_symmetric<u4_k>(env, "angulars_symmetric_u4_haswell", nk_angulars_symmetric_u4_haswell);

        run_euclideans_packed<f64_k>(env, "euclideans_packed_f64_haswell", nk_dots_pack_size_f64_haswell,
                                     nk_dots_pack_f64_haswell, nk_euclideans_packed_f64_haswell);
        run_euclideans_packed<f32_k>(env, "euclideans_packed_f32_haswell", nk_dots_pack_size_f32_haswell,
                                     nk_dots_pack_f32_haswell, nk_euclideans_packed_f32_haswell);
        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_haswell", nk_dots_pack_size_bf16_haswell,
                                      nk_dots_pack_bf16_haswell, nk_euclideans_packed_bf16_haswell);
        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_haswell", nk_dots_pack_size_f16_haswell,
                                     nk_dots_pack_f16_haswell, nk_euclideans_packed_f16_haswell);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_haswell", nk_dots_pack_size_e5m2_haswell,
                                      nk_dots_pack_e5m2_haswell, nk_euclideans_packed_e5m2_haswell);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_haswell", nk_dots_pack_size_e4m3_haswell,
                                      nk_dots_pack_e4m3_haswell, nk_euclideans_packed_e4m3_haswell);
        run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_haswell", nk_dots_pack_size_e3m2_haswell,
                                      nk_dots_pack_e3m2_haswell, nk_euclideans_packed_e3m2_haswell);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_haswell", nk_dots_pack_size_e2m3_haswell,
                                      nk_dots_pack_e2m3_haswell, nk_euclideans_packed_e2m3_haswell);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_haswell", nk_dots_pack_size_e2m1_haswell,
                                      nk_dots_pack_e2m1_haswell, nk_euclideans_packed_e2m1_haswell);
        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_haswell", nk_dots_pack_size_i8_haswell,
                                    nk_dots_pack_i8_haswell, nk_euclideans_packed_i8_haswell);
        run_euclideans_packed<i4_k>(env, "euclideans_packed_i4_haswell", nk_dots_pack_size_i4_haswell,
                                    nk_dots_pack_i4_haswell, nk_euclideans_packed_i4_haswell);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_haswell", nk_dots_pack_size_u8_haswell,
                                    nk_dots_pack_u8_haswell, nk_euclideans_packed_u8_haswell);
        run_euclideans_packed<u4_k>(env, "euclideans_packed_u4_haswell", nk_dots_pack_size_u4_haswell,
                                    nk_dots_pack_u4_haswell, nk_euclideans_packed_u4_haswell);

        run_euclideans_symmetric<f64_k>(env, "euclideans_symmetric_f64_haswell", nk_euclideans_symmetric_f64_haswell);
        run_euclideans_symmetric<f32_k>(env, "euclideans_symmetric_f32_haswell", nk_euclideans_symmetric_f32_haswell);
        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_haswell",
                                         nk_euclideans_symmetric_bf16_haswell);
        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_haswell", nk_euclideans_symmetric_f16_haswell);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_haswell",
                                         nk_euclideans_symmetric_e5m2_haswell);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_haswell",
                                         nk_euclideans_symmetric_e4m3_haswell);
        run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_haswell",
                                         nk_euclideans_symmetric_e3m2_haswell);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_haswell",
                                         nk_euclideans_symmetric_e2m3_haswell);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_haswell",
                                         nk_euclideans_symmetric_e2m1_haswell);
        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_haswell", nk_euclideans_symmetric_i8_haswell);
        run_euclideans_symmetric<i4_k>(env, "euclideans_symmetric_i4_haswell", nk_euclideans_symmetric_i4_haswell);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_haswell", nk_euclideans_symmetric_u8_haswell);
        run_euclideans_symmetric<u4_k>(env, "euclideans_symmetric_u4_haswell", nk_euclideans_symmetric_u4_haswell);

        run_hammings_packed<u1_k>(env, "hammings_packed_u1_haswell", nk_dots_pack_size_u1_haswell,
                                  nk_dots_pack_u1_haswell, nk_hammings_packed_u1_haswell);
        run_hammings_symmetric<u1_k>(env, "hammings_symmetric_u1_haswell", nk_hammings_symmetric_u1_haswell);
        run_jaccards_packed<u1_k>(env, "jaccards_packed_u1_haswell", nk_dots_pack_size_u1_haswell,
                                  nk_dots_pack_u1_haswell, nk_jaccards_packed_u1_haswell);
        run_jaccards_symmetric<u1_k>(env, "jaccards_symmetric_u1_haswell", nk_jaccards_symmetric_u1_haswell);

        run_attention<bf16_k>(env, "attention_packed_bf16_haswell", nk_attention_pack_size_bf16_haswell,
                              nk_attention_pack_bf16_haswell, nk_attention_packed_bf16_haswell);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_haswell", nk_attention_pack_size_e4m3_haswell,
                              nk_attention_pack_e4m3_haswell, nk_attention_packed_e4m3_haswell);
        run_attention<i8_k>(env, "attention_packed_i8_haswell", nk_attention_pack_size_i8_haswell,
                            nk_attention_pack_i8_haswell, nk_attention_packed_i8_haswell);
        run_attention_rope<f32_k>(env, "attention_rope_f32_haswell", nk_attention_rope_f32_haswell);
        run_attention_rope<bf16_k>(env, "attention_rope_bf16_haswell", nk_attention_rope_bf16_haswell);
        run_attention_rope<e4m3_k>(env, "attention_rope_e4m3_haswell", nk_attention_rope_e4m3_haswell);
    }

#endif

#if NUMKONG_TARGET_SKYLAKE
    if (section(env, "Cross Skylake", nk_cap_skylake_k)) {

        run_dots_packed<f64_k>(env, "dots_packed_f64_skylake", nk_dots_pack_size_f64_skylake, nk_dots_pack_f64_skylake,
                               nk_dots_packed_f64_skylake);
        run_dots_packed<f32_k>(env, "dots_packed_f32_skylake", nk_dots_pack_size_f32_skylake, nk_dots_pack_f32_skylake,
                               nk_dots_packed_f32_skylake);
        run_dots_packed<bf16_k>(env, "dots_packed_bf16_skylake", nk_dots_pack_size_bf16_skylake,
                                nk_dots_pack_bf16_skylake, nk_dots_packed_bf16_skylake);
        run_dots_packed_gradients<bf16_k>(env, "dots_packed_gradients_bf16_skylake",
                                          nk_dots_packed_gradients_bf16_skylake);
        run_dots_packed_gradients<f16_k>(env, "dots_packed_gradients_f16_skylake",
                                         nk_dots_packed_gradients_f16_skylake);
        run_dots_packed<f16_k>(env, "dots_packed_f16_skylake", nk_dots_pack_size_f16_skylake, nk_dots_pack_f16_skylake,
                               nk_dots_packed_f16_skylake);
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_skylake", nk_dots_pack_size_e5m2_skylake,
                                nk_dots_pack_e5m2_skylake, nk_dots_packed_e5m2_skylake);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_skylake", nk_dots_pack_size_e4m3_skylake,
                                nk_dots_pack_e4m3_skylake, nk_dots_packed_e4m3_skylake);
        run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_skylake", nk_dots_pack_size_e3m2_skylake,
                                nk_dots_pack_e3m2_skylake, nk_dots_packed_e3m2_skylake);
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_skylake", nk_dots_pack_size_e2m3_skylake,
                                nk_dots_pack_e2m3_skylake, nk_dots_packed_e2m3_skylake);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_skylake", nk_dots_pack_size_e2m1_skylake,
                                nk_dots_pack_e2m1_skylake, nk_dots_packed_e2m1_skylake);
        run_dots_packed<nk_nvfp4_k>(env, "dots_packed_nvfp4_skylake", nk_dots_pack_size_nvfp4_skylake,
                                    nk_dots_pack_nvfp4_skylake, nk_dots_packed_nvfp4_skylake);
        run_dots_packed<nk_mxfp4_k>(env, "dots_packed_mxfp4_skylake", nk_dots_pack_size_mxfp4_skylake,
                                    nk_dots_pack_mxfp4_skylake, nk_dots_packed_mxfp4_skylake);
        run_dots_packed<nk_mxfp6e2m3_k>(env, "dots_packed_mxfp6e2m3_skylake", nk_dots_pack_size_mxfp6e2m3_skylake,
                                        nk_dots_pack_mxfp6e2m3_skylake, nk_dots_packed_mxfp6e2m3_skylake);
        run_dots_packed<nk_mxfp6e3m2_k>(env, "dots_packed_mxfp6e3m2_skylake", nk_dots_pack_size_mxfp6e3m2_skylake,
                                        nk_dots_pack_mxfp6e3m2_skylake, nk_dots_packed_mxfp6e3m2_skylake);
        run_dots_packed<nk_mxfp8e4m3_k>(env, "dots_packed_mxfp8e4m3_skylake", nk_dots_pack_size_mxfp8e4m3_skylake,
                                        nk_dots_pack_mxfp8e4m3_skylake, nk_dots_packed_mxfp8e4m3_skylake);
        run_dots_packed<nk_mxfp8e5m2_k>(env, "dots_packed_mxfp8e5m2_skylake", nk_dots_pack_size_mxfp8e5m2_skylake,
                                        nk_dots_pack_mxfp8e5m2_skylake, nk_dots_packed_mxfp8e5m2_skylake);

        run_dots_symmetric<f64_k>(env, "dots_symmetric_f64_skylake", nk_dots_symmetric_f64_skylake);
        run_dots_symmetric<f32_k>(env, "dots_symmetric_f32_skylake", nk_dots_symmetric_f32_skylake);
        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_skylake", nk_dots_symmetric_bf16_skylake);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_skylake", nk_dots_symmetric_f16_skylake);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_skylake", nk_dots_symmetric_e5m2_skylake);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_skylake", nk_dots_symmetric_e4m3_skylake);
        run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_skylake", nk_dots_symmetric_e3m2_skylake);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_skylake", nk_dots_symmetric_e2m3_skylake);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_skylake", nk_dots_symmetric_e2m1_skylake);
        run_dots_symmetric<nk_nvfp4_k>(env, "dots_symmetric_nvfp4_skylake", nk_dots_symmetric_nvfp4_skylake);
        run_dots_symmetric<nk_mxfp4_k>(env, "dots_symmetric_mxfp4_skylake", nk_dots_symmetric_mxfp4_skylake);
        run_dots_symmetric<nk_mxfp6e2m3_k>(env, "dots_symmetric_mxfp6e2m3_skylake",
                                           nk_dots_symmetric_mxfp6e2m3_skylake);
        run_dots_symmetric<nk_mxfp6e3m2_k>(env, "dots_symmetric_mxfp6e3m2_skylake",
                                           nk_dots_symmetric_mxfp6e3m2_skylake);
        run_dots_symmetric<nk_mxfp8e4m3_k>(env, "dots_symmetric_mxfp8e4m3_skylake",
                                           nk_dots_symmetric_mxfp8e4m3_skylake);
        run_dots_symmetric<nk_mxfp8e5m2_k>(env, "dots_symmetric_mxfp8e5m2_skylake",
                                           nk_dots_symmetric_mxfp8e5m2_skylake);

        run_angulars_packed<f64_k>(env, "angulars_packed_f64_skylake", nk_dots_pack_size_f64_skylake,
                                   nk_dots_pack_f64_skylake, nk_angulars_packed_f64_skylake);
        run_angulars_packed<f32_k>(env, "angulars_packed_f32_skylake", nk_dots_pack_size_f32_skylake,
                                   nk_dots_pack_f32_skylake, nk_angulars_packed_f32_skylake);
        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_skylake", nk_dots_pack_size_bf16_skylake,
                                    nk_dots_pack_bf16_skylake, nk_angulars_packed_bf16_skylake);
        run_angulars_packed<f16_k>(env, "angulars_packed_f16_skylake", nk_dots_pack_size_f16_skylake,
                                   nk_dots_pack_f16_skylake, nk_angulars_packed_f16_skylake);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_skylake", nk_dots_pack_size_e5m2_skylake,
                                    nk_dots_pack_e5m2_skylake, nk_angulars_packed_e5m2_skylake);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_skylake", nk_dots_pack_size_e4m3_skylake,
                                    nk_dots_pack_e4m3_skylake, nk_angulars_packed_e4m3_skylake);
        run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_skylake", nk_dots_pack_size_e3m2_skylake,
                                    nk_dots_pack_e3m2_skylake, nk_angulars_packed_e3m2_skylake);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_skylake", nk_dots_pack_size_e2m3_skylake,
                                    nk_dots_pack_e2m3_skylake, nk_angulars_packed_e2m3_skylake);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_skylake", nk_dots_pack_size_e2m1_skylake,
                                    nk_dots_pack_e2m1_skylake, nk_angulars_packed_e2m1_skylake);
        run_angulars_packed<nk_nvfp4_k>(env, "angulars_packed_nvfp4_skylake", nk_dots_pack_size_nvfp4_skylake,
                                        nk_dots_pack_nvfp4_skylake, nk_angulars_packed_nvfp4_skylake);
        run_angulars_packed<nk_mxfp4_k>(env, "angulars_packed_mxfp4_skylake", nk_dots_pack_size_mxfp4_skylake,
                                        nk_dots_pack_mxfp4_skylake, nk_angulars_packed_mxfp4_skylake);
        run_angulars_packed<nk_mxfp6e2m3_k>(env, "angulars_packed_mxfp6e2m3_skylake",
                                            nk_dots_pack_size_mxfp6e2m3_skylake, nk_dots_pack_mxfp6e2m3_skylake,
                                            nk_angulars_packed_mxfp6e2m3_skylake);
        run_angulars_packed<nk_mxfp6e3m2_k>(env, "angulars_packed_mxfp6e3m2_skylake",
                                            nk_dots_pack_size_mxfp6e3m2_skylake, nk_dots_pack_mxfp6e3m2_skylake,
                                            nk_angulars_packed_mxfp6e3m2_skylake);
        run_angulars_packed<nk_mxfp8e4m3_k>(env, "angulars_packed_mxfp8e4m3_skylake",
                                            nk_dots_pack_size_mxfp8e4m3_skylake, nk_dots_pack_mxfp8e4m3_skylake,
                                            nk_angulars_packed_mxfp8e4m3_skylake);
        run_angulars_packed<nk_mxfp8e5m2_k>(env, "angulars_packed_mxfp8e5m2_skylake",
                                            nk_dots_pack_size_mxfp8e5m2_skylake, nk_dots_pack_mxfp8e5m2_skylake,
                                            nk_angulars_packed_mxfp8e5m2_skylake);

        run_angulars_symmetric<f64_k>(env, "angulars_symmetric_f64_skylake", nk_angulars_symmetric_f64_skylake);
        run_angulars_symmetric<f32_k>(env, "angulars_symmetric_f32_skylake", nk_angulars_symmetric_f32_skylake);
        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_skylake", nk_angulars_symmetric_bf16_skylake);
        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_skylake", nk_angulars_symmetric_f16_skylake);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_skylake", nk_angulars_symmetric_e5m2_skylake);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_skylake", nk_angulars_symmetric_e4m3_skylake);
        run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_skylake", nk_angulars_symmetric_e3m2_skylake);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_skylake", nk_angulars_symmetric_e2m3_skylake);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_skylake", nk_angulars_symmetric_e2m1_skylake);
        run_angulars_symmetric<nk_nvfp4_k>(env, "angulars_symmetric_nvfp4_skylake",
                                           nk_angulars_symmetric_nvfp4_skylake);
        run_angulars_symmetric<nk_mxfp4_k>(env, "angulars_symmetric_mxfp4_skylake",
                                           nk_angulars_symmetric_mxfp4_skylake);
        run_angulars_symmetric<nk_mxfp6e2m3_k>(env, "angulars_symmetric_mxfp6e2m3_skylake",
                                               nk_angulars_symmetric_mxfp6e2m3_skylake);
        run_angulars_symmetric<nk_mxfp6e3m2_k>(env, "angulars_symmetric_mxfp6e3m2_skylake",
                                               nk_angulars_symmetric_mxfp6e3m2_skylake);
        run_angulars_symmetric<nk_mxfp8e4m3_k>(env, "angulars_symmetric_mxfp8e4m3_skylake",
                                               nk_angulars_symmetric_mxfp8e4m3_skylake);
        run_angulars_symmetric<nk_mxfp8e5m2_k>(env, "angulars_symmetric_mxfp8e5m2_skylake",
                                               nk_angulars_symmetric_mxfp8e5m2_skylake);

        run_euclideans_packed<f64_k>(env, "euclideans_packed_f64_skylake", nk_dots_pack_size_f64_skylake,
                                     nk_dots_pack_f64_skylake, nk_euclideans_packed_f64_skylake);
        run_euclideans_packed<f32_k>(env, "euclideans_packed_f32_skylake", nk_dots_pack_size_f32_skylake,
                                     nk_dots_pack_f32_skylake, nk_euclideans_packed_f32_skylake);
        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_skylake", nk_dots_pack_size_bf16_skylake,
                                      nk_dots_pack_bf16_skylake, nk_euclideans_packed_bf16_skylake);
        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_skylake", nk_dots_pack_size_f16_skylake,
                                     nk_dots_pack_f16_skylake, nk_euclideans_packed_f16_skylake);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_skylake", nk_dots_pack_size_e5m2_skylake,
                                      nk_dots_pack_e5m2_skylake, nk_euclideans_packed_e5m2_skylake);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_skylake", nk_dots_pack_size_e4m3_skylake,
                                      nk_dots_pack_e4m3_skylake, nk_euclideans_packed_e4m3_skylake);
        run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_skylake", nk_dots_pack_size_e3m2_skylake,
                                      nk_dots_pack_e3m2_skylake, nk_euclideans_packed_e3m2_skylake);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_skylake", nk_dots_pack_size_e2m3_skylake,
                                      nk_dots_pack_e2m3_skylake, nk_euclideans_packed_e2m3_skylake);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_skylake", nk_dots_pack_size_e2m1_skylake,
                                      nk_dots_pack_e2m1_skylake, nk_euclideans_packed_e2m1_skylake);
        run_euclideans_packed<nk_nvfp4_k>(env, "euclideans_packed_nvfp4_skylake", nk_dots_pack_size_nvfp4_skylake,
                                          nk_dots_pack_nvfp4_skylake, nk_euclideans_packed_nvfp4_skylake);
        run_euclideans_packed<nk_mxfp4_k>(env, "euclideans_packed_mxfp4_skylake", nk_dots_pack_size_mxfp4_skylake,
                                          nk_dots_pack_mxfp4_skylake, nk_euclideans_packed_mxfp4_skylake);
        run_euclideans_packed<nk_mxfp6e2m3_k>(env, "euclideans_packed_mxfp6e2m3_skylake",
                                              nk_dots_pack_size_mxfp6e2m3_skylake, nk_dots_pack_mxfp6e2m3_skylake,
                                              nk_euclideans_packed_mxfp6e2m3_skylake);
        run_euclideans_packed<nk_mxfp6e3m2_k>(env, "euclideans_packed_mxfp6e3m2_skylake",
                                              nk_dots_pack_size_mxfp6e3m2_skylake, nk_dots_pack_mxfp6e3m2_skylake,
                                              nk_euclideans_packed_mxfp6e3m2_skylake);
        run_euclideans_packed<nk_mxfp8e4m3_k>(env, "euclideans_packed_mxfp8e4m3_skylake",
                                              nk_dots_pack_size_mxfp8e4m3_skylake, nk_dots_pack_mxfp8e4m3_skylake,
                                              nk_euclideans_packed_mxfp8e4m3_skylake);
        run_euclideans_packed<nk_mxfp8e5m2_k>(env, "euclideans_packed_mxfp8e5m2_skylake",
                                              nk_dots_pack_size_mxfp8e5m2_skylake, nk_dots_pack_mxfp8e5m2_skylake,
                                              nk_euclideans_packed_mxfp8e5m2_skylake);

        run_euclideans_symmetric<f64_k>(env, "euclideans_symmetric_f64_skylake", nk_euclideans_symmetric_f64_skylake);
        run_euclideans_symmetric<f32_k>(env, "euclideans_symmetric_f32_skylake", nk_euclideans_symmetric_f32_skylake);
        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_skylake",
                                         nk_euclideans_symmetric_bf16_skylake);
        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_skylake", nk_euclideans_symmetric_f16_skylake);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_skylake",
                                         nk_euclideans_symmetric_e5m2_skylake);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_skylake",
                                         nk_euclideans_symmetric_e4m3_skylake);
        run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_skylake",
                                         nk_euclideans_symmetric_e3m2_skylake);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_skylake",
                                         nk_euclideans_symmetric_e2m3_skylake);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_skylake",
                                         nk_euclideans_symmetric_e2m1_skylake);
        run_euclideans_symmetric<nk_nvfp4_k>(env, "euclideans_symmetric_nvfp4_skylake",
                                             nk_euclideans_symmetric_nvfp4_skylake);
        run_euclideans_symmetric<nk_mxfp4_k>(env, "euclideans_symmetric_mxfp4_skylake",
                                             nk_euclideans_symmetric_mxfp4_skylake);
        run_euclideans_symmetric<nk_mxfp6e2m3_k>(env, "euclideans_symmetric_mxfp6e2m3_skylake",
                                                 nk_euclideans_symmetric_mxfp6e2m3_skylake);
        run_euclideans_symmetric<nk_mxfp6e3m2_k>(env, "euclideans_symmetric_mxfp6e3m2_skylake",
                                                 nk_euclideans_symmetric_mxfp6e3m2_skylake);
        run_euclideans_symmetric<nk_mxfp8e4m3_k>(env, "euclideans_symmetric_mxfp8e4m3_skylake",
                                                 nk_euclideans_symmetric_mxfp8e4m3_skylake);
        run_euclideans_symmetric<nk_mxfp8e5m2_k>(env, "euclideans_symmetric_mxfp8e5m2_skylake",
                                                 nk_euclideans_symmetric_mxfp8e5m2_skylake);

        run_attention<bf16_k>(env, "attention_packed_bf16_skylake", nk_attention_pack_size_bf16_skylake,
                              nk_attention_pack_bf16_skylake, nk_attention_packed_bf16_skylake);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_skylake", nk_attention_pack_size_e4m3_skylake,
                              nk_attention_pack_e4m3_skylake, nk_attention_packed_e4m3_skylake);
        run_attention_rope<f32_k>(env, "attention_rope_f32_skylake", nk_attention_rope_f32_skylake);
        run_attention_rope<bf16_k>(env, "attention_rope_bf16_skylake", nk_attention_rope_bf16_skylake);
        run_attention_rope<e4m3_k>(env, "attention_rope_e4m3_skylake", nk_attention_rope_e4m3_skylake);
    }

#endif

#if NUMKONG_TARGET_ICELAKE
    if (section(env, "Cross Ice Lake", nk_cap_icelake_k)) {
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_icelake", nk_dots_pack_size_e2m3_icelake,
                                nk_dots_pack_e2m3_icelake, nk_dots_packed_e2m3_icelake);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_icelake", nk_dots_pack_size_e2m1_icelake,
                                nk_dots_pack_e2m1_icelake, nk_dots_packed_e2m1_icelake);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_icelake", nk_dots_symmetric_e2m3_icelake);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_icelake", nk_dots_symmetric_e2m1_icelake);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_icelake", nk_dots_pack_size_e2m3_icelake,
                                    nk_dots_pack_e2m3_icelake, nk_angulars_packed_e2m3_icelake);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_icelake", nk_dots_pack_size_e2m1_icelake,
                                    nk_dots_pack_e2m1_icelake, nk_angulars_packed_e2m1_icelake);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_icelake", nk_angulars_symmetric_e2m3_icelake);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_icelake", nk_angulars_symmetric_e2m1_icelake);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_icelake", nk_dots_pack_size_e2m3_icelake,
                                      nk_dots_pack_e2m3_icelake, nk_euclideans_packed_e2m3_icelake);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_icelake", nk_dots_pack_size_e2m1_icelake,
                                      nk_dots_pack_e2m1_icelake, nk_euclideans_packed_e2m1_icelake);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_icelake",
                                         nk_euclideans_symmetric_e2m3_icelake);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_icelake",
                                         nk_euclideans_symmetric_e2m1_icelake);

        run_dots_packed<i8_k>(env, "dots_packed_i8_icelake", nk_dots_pack_size_i8_icelake, nk_dots_pack_i8_icelake,
                              nk_dots_packed_i8_icelake);
        run_dots_packed<i4_k>(env, "dots_packed_i4_icelake", nk_dots_pack_size_i4_icelake, nk_dots_pack_i4_icelake,
                              nk_dots_packed_i4_icelake);
        run_dots_packed<u8_k>(env, "dots_packed_u8_icelake", nk_dots_pack_size_u8_icelake, nk_dots_pack_u8_icelake,
                              nk_dots_packed_u8_icelake);
        run_dots_packed<u4_k>(env, "dots_packed_u4_icelake", nk_dots_pack_size_u4_icelake, nk_dots_pack_u4_icelake,
                              nk_dots_packed_u4_icelake);
        run_dots_packed<u1_k>(env, "dots_packed_u1_icelake", nk_dots_pack_size_u1_icelake, nk_dots_pack_u1_icelake,
                              nk_dots_packed_u1_icelake);

        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_icelake", nk_dots_symmetric_i8_icelake);
        run_dots_symmetric<i4_k>(env, "dots_symmetric_i4_icelake", nk_dots_symmetric_i4_icelake);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_icelake", nk_dots_symmetric_u8_icelake);
        run_dots_symmetric<u4_k>(env, "dots_symmetric_u4_icelake", nk_dots_symmetric_u4_icelake);
        run_dots_symmetric<u1_k>(env, "dots_symmetric_u1_icelake", nk_dots_symmetric_u1_icelake);

        run_angulars_packed<i8_k>(env, "angulars_packed_i8_icelake", nk_dots_pack_size_i8_icelake,
                                  nk_dots_pack_i8_icelake, nk_angulars_packed_i8_icelake);
        run_angulars_packed<i4_k>(env, "angulars_packed_i4_icelake", nk_dots_pack_size_i4_icelake,
                                  nk_dots_pack_i4_icelake, nk_angulars_packed_i4_icelake);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_icelake", nk_dots_pack_size_u8_icelake,
                                  nk_dots_pack_u8_icelake, nk_angulars_packed_u8_icelake);
        run_angulars_packed<u4_k>(env, "angulars_packed_u4_icelake", nk_dots_pack_size_u4_icelake,
                                  nk_dots_pack_u4_icelake, nk_angulars_packed_u4_icelake);

        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_icelake", nk_angulars_symmetric_i8_icelake);
        run_angulars_symmetric<i4_k>(env, "angulars_symmetric_i4_icelake", nk_angulars_symmetric_i4_icelake);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_icelake", nk_angulars_symmetric_u8_icelake);
        run_angulars_symmetric<u4_k>(env, "angulars_symmetric_u4_icelake", nk_angulars_symmetric_u4_icelake);

        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_icelake", nk_dots_pack_size_i8_icelake,
                                    nk_dots_pack_i8_icelake, nk_euclideans_packed_i8_icelake);
        run_euclideans_packed<i4_k>(env, "euclideans_packed_i4_icelake", nk_dots_pack_size_i4_icelake,
                                    nk_dots_pack_i4_icelake, nk_euclideans_packed_i4_icelake);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_icelake", nk_dots_pack_size_u8_icelake,
                                    nk_dots_pack_u8_icelake, nk_euclideans_packed_u8_icelake);
        run_euclideans_packed<u4_k>(env, "euclideans_packed_u4_icelake", nk_dots_pack_size_u4_icelake,
                                    nk_dots_pack_u4_icelake, nk_euclideans_packed_u4_icelake);

        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_icelake", nk_euclideans_symmetric_i8_icelake);
        run_euclideans_symmetric<i4_k>(env, "euclideans_symmetric_i4_icelake", nk_euclideans_symmetric_i4_icelake);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_icelake", nk_euclideans_symmetric_u8_icelake);
        run_euclideans_symmetric<u4_k>(env, "euclideans_symmetric_u4_icelake", nk_euclideans_symmetric_u4_icelake);

        run_hammings_packed<u1_k>(env, "hammings_packed_u1_icelake", nk_dots_pack_size_u1_icelake,
                                  nk_dots_pack_u1_icelake, nk_hammings_packed_u1_icelake);
        run_hammings_symmetric<u1_k>(env, "hammings_symmetric_u1_icelake", nk_hammings_symmetric_u1_icelake);
        run_jaccards_packed<u1_k>(env, "jaccards_packed_u1_icelake", nk_dots_pack_size_u1_icelake,
                                  nk_dots_pack_u1_icelake, nk_jaccards_packed_u1_icelake);
        run_jaccards_symmetric<u1_k>(env, "jaccards_symmetric_u1_icelake", nk_jaccards_symmetric_u1_icelake);

        run_attention<i8_k>(env, "attention_packed_i8_icelake", nk_attention_pack_size_i8_icelake,
                            nk_attention_pack_i8_icelake, nk_attention_packed_i8_icelake);
    }

#endif

#if NUMKONG_TARGET_GENOA
    if (section(env, "Cross Genoa", nk_cap_genoa_k)) {

        run_dots_packed<bf16_k>(env, "dots_packed_bf16_genoa", nk_dots_pack_size_bf16_genoa, nk_dots_pack_bf16_genoa,
                                nk_dots_packed_bf16_genoa);
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_genoa", nk_dots_pack_size_e5m2_genoa, nk_dots_pack_e5m2_genoa,
                                nk_dots_packed_e5m2_genoa);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_genoa", nk_dots_pack_size_e4m3_genoa, nk_dots_pack_e4m3_genoa,
                                nk_dots_packed_e4m3_genoa);
        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_genoa", nk_dots_symmetric_bf16_genoa);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_genoa", nk_dots_symmetric_e5m2_genoa);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_genoa", nk_dots_symmetric_e4m3_genoa);
        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_genoa", nk_dots_pack_size_bf16_genoa,
                                    nk_dots_pack_bf16_genoa, nk_angulars_packed_bf16_genoa);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_genoa", nk_dots_pack_size_e5m2_genoa,
                                    nk_dots_pack_e5m2_genoa, nk_angulars_packed_e5m2_genoa);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_genoa", nk_dots_pack_size_e4m3_genoa,
                                    nk_dots_pack_e4m3_genoa, nk_angulars_packed_e4m3_genoa);
        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_genoa", nk_angulars_symmetric_bf16_genoa);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_genoa", nk_angulars_symmetric_e5m2_genoa);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_genoa", nk_angulars_symmetric_e4m3_genoa);
        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_genoa", nk_dots_pack_size_bf16_genoa,
                                      nk_dots_pack_bf16_genoa, nk_euclideans_packed_bf16_genoa);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_genoa", nk_dots_pack_size_e5m2_genoa,
                                      nk_dots_pack_e5m2_genoa, nk_euclideans_packed_e5m2_genoa);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_genoa", nk_dots_pack_size_e4m3_genoa,
                                      nk_dots_pack_e4m3_genoa, nk_euclideans_packed_e4m3_genoa);
        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_genoa", nk_euclideans_symmetric_bf16_genoa);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_genoa", nk_euclideans_symmetric_e5m2_genoa);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_genoa", nk_euclideans_symmetric_e4m3_genoa);

        run_attention<bf16_k>(env, "attention_packed_bf16_genoa", nk_attention_pack_size_bf16_genoa,
                              nk_attention_pack_bf16_genoa, nk_attention_packed_bf16_genoa);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_genoa", nk_attention_pack_size_e4m3_genoa,
                              nk_attention_pack_e4m3_genoa, nk_attention_packed_e4m3_genoa);
    }

#endif

#if NUMKONG_TARGET_DIAMOND
    if (section(env, "Cross Diamond", nk_cap_diamond_k)) {
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_diamond", nk_dots_pack_size_e5m2_diamond,
                                nk_dots_pack_e5m2_diamond, nk_dots_packed_e5m2_diamond);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_diamond", nk_dots_pack_size_e4m3_diamond,
                                nk_dots_pack_e4m3_diamond, nk_dots_packed_e4m3_diamond);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_diamond", nk_dots_symmetric_e5m2_diamond);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_diamond", nk_dots_symmetric_e4m3_diamond);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_diamond", nk_dots_pack_size_e5m2_diamond,
                                    nk_dots_pack_e5m2_diamond, nk_angulars_packed_e5m2_diamond);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_diamond", nk_dots_pack_size_e4m3_diamond,
                                    nk_dots_pack_e4m3_diamond, nk_angulars_packed_e4m3_diamond);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_diamond", nk_angulars_symmetric_e5m2_diamond);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_diamond", nk_angulars_symmetric_e4m3_diamond);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_diamond", nk_dots_pack_size_e5m2_diamond,
                                      nk_dots_pack_e5m2_diamond, nk_euclideans_packed_e5m2_diamond);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_diamond", nk_dots_pack_size_e4m3_diamond,
                                      nk_dots_pack_e4m3_diamond, nk_euclideans_packed_e4m3_diamond);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_diamond",
                                         nk_euclideans_symmetric_e5m2_diamond);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_diamond",
                                         nk_euclideans_symmetric_e4m3_diamond);
    }
#endif

#if NUMKONG_TARGET_ALDER
    if (section(env, "Cross Alder", nk_cap_alder_k)) {

        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_alder", nk_dots_pack_size_e2m3_alder, nk_dots_pack_e2m3_alder,
                                nk_dots_packed_e2m3_alder);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_alder", nk_dots_pack_size_e2m1_alder, nk_dots_pack_e2m1_alder,
                                nk_dots_packed_e2m1_alder);
        run_dots_packed<i8_k>(env, "dots_packed_i8_alder", nk_dots_pack_size_i8_alder, nk_dots_pack_i8_alder,
                              nk_dots_packed_i8_alder);
        run_dots_packed<u8_k>(env, "dots_packed_u8_alder", nk_dots_pack_size_u8_alder, nk_dots_pack_u8_alder,
                              nk_dots_packed_u8_alder);

        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_alder", nk_dots_symmetric_e2m3_alder);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_alder", nk_dots_symmetric_e2m1_alder);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_alder", nk_dots_symmetric_i8_alder);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_alder", nk_dots_symmetric_u8_alder);

        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_alder", nk_dots_pack_size_e2m3_alder,
                                    nk_dots_pack_e2m3_alder, nk_angulars_packed_e2m3_alder);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_alder", nk_dots_pack_size_e2m1_alder,
                                    nk_dots_pack_e2m1_alder, nk_angulars_packed_e2m1_alder);
        run_angulars_packed<i8_k>(env, "angulars_packed_i8_alder", nk_dots_pack_size_i8_alder, nk_dots_pack_i8_alder,
                                  nk_angulars_packed_i8_alder);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_alder", nk_dots_pack_size_u8_alder, nk_dots_pack_u8_alder,
                                  nk_angulars_packed_u8_alder);

        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_alder", nk_angulars_symmetric_e2m3_alder);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_alder", nk_angulars_symmetric_e2m1_alder);
        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_alder", nk_angulars_symmetric_i8_alder);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_alder", nk_angulars_symmetric_u8_alder);

        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_alder", nk_dots_pack_size_e2m3_alder,
                                      nk_dots_pack_e2m3_alder, nk_euclideans_packed_e2m3_alder);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_alder", nk_dots_pack_size_e2m1_alder,
                                      nk_dots_pack_e2m1_alder, nk_euclideans_packed_e2m1_alder);
        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_alder", nk_dots_pack_size_i8_alder,
                                    nk_dots_pack_i8_alder, nk_euclideans_packed_i8_alder);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_alder", nk_dots_pack_size_u8_alder,
                                    nk_dots_pack_u8_alder, nk_euclideans_packed_u8_alder);

        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_alder", nk_euclideans_symmetric_e2m3_alder);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_alder", nk_euclideans_symmetric_e2m1_alder);
        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_alder", nk_euclideans_symmetric_i8_alder);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_alder", nk_euclideans_symmetric_u8_alder);
    }

#endif

#if NUMKONG_TARGET_SIERRA
    if (section(env, "Cross Sierra", nk_cap_sierra_k)) {

        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_sierra", nk_dots_pack_size_e2m3_sierra, nk_dots_pack_e2m3_sierra,
                                nk_dots_packed_e2m3_sierra);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_sierra", nk_dots_pack_size_e2m1_sierra, nk_dots_pack_e2m1_sierra,
                                nk_dots_packed_e2m1_sierra);
        run_dots_packed<i8_k>(env, "dots_packed_i8_sierra", nk_dots_pack_size_i8_sierra, nk_dots_pack_i8_sierra,
                              nk_dots_packed_i8_sierra);
        run_dots_packed<u8_k>(env, "dots_packed_u8_sierra", nk_dots_pack_size_u8_sierra, nk_dots_pack_u8_sierra,
                              nk_dots_packed_u8_sierra);

        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_sierra", nk_dots_symmetric_e2m3_sierra);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_sierra", nk_dots_symmetric_e2m1_sierra);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_sierra", nk_dots_symmetric_i8_sierra);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_sierra", nk_dots_symmetric_u8_sierra);

        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_sierra", nk_dots_pack_size_e2m3_sierra,
                                    nk_dots_pack_e2m3_sierra, nk_angulars_packed_e2m3_sierra);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_sierra", nk_dots_pack_size_e2m1_sierra,
                                    nk_dots_pack_e2m1_sierra, nk_angulars_packed_e2m1_sierra);
        run_angulars_packed<i8_k>(env, "angulars_packed_i8_sierra", nk_dots_pack_size_i8_sierra, nk_dots_pack_i8_sierra,
                                  nk_angulars_packed_i8_sierra);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_sierra", nk_dots_pack_size_u8_sierra, nk_dots_pack_u8_sierra,
                                  nk_angulars_packed_u8_sierra);

        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_sierra", nk_angulars_symmetric_e2m3_sierra);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_sierra", nk_angulars_symmetric_e2m1_sierra);
        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_sierra", nk_angulars_symmetric_i8_sierra);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_sierra", nk_angulars_symmetric_u8_sierra);

        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_sierra", nk_dots_pack_size_e2m3_sierra,
                                      nk_dots_pack_e2m3_sierra, nk_euclideans_packed_e2m3_sierra);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_sierra", nk_dots_pack_size_e2m1_sierra,
                                      nk_dots_pack_e2m1_sierra, nk_euclideans_packed_e2m1_sierra);
        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_sierra", nk_dots_pack_size_i8_sierra,
                                    nk_dots_pack_i8_sierra, nk_euclideans_packed_i8_sierra);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_sierra", nk_dots_pack_size_u8_sierra,
                                    nk_dots_pack_u8_sierra, nk_euclideans_packed_u8_sierra);

        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_sierra", nk_euclideans_symmetric_e2m3_sierra);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_sierra", nk_euclideans_symmetric_e2m1_sierra);
        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_sierra", nk_euclideans_symmetric_i8_sierra);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_sierra", nk_euclideans_symmetric_u8_sierra);
    }

#endif

#if NUMKONG_TARGET_SAPPHIREAMX
    if (section(env, "Cross Sapphire AMX", nk_cap_sapphireamx_k)) {

        run_dots_packed<bf16_k>(env, "dots_packed_bf16_sapphireamx", nk_dots_pack_size_bf16_sapphireamx,
                                nk_dots_pack_bf16_sapphireamx, nk_dots_packed_bf16_sapphireamx);
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_sapphireamx", nk_dots_pack_size_e5m2_sapphireamx,
                                nk_dots_pack_e5m2_sapphireamx, nk_dots_packed_e5m2_sapphireamx);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_sapphireamx", nk_dots_pack_size_e4m3_sapphireamx,
                                nk_dots_pack_e4m3_sapphireamx, nk_dots_packed_e4m3_sapphireamx);
        run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_sapphireamx", nk_dots_pack_size_e3m2_sapphireamx,
                                nk_dots_pack_e3m2_sapphireamx, nk_dots_packed_e3m2_sapphireamx);
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_sapphireamx", nk_dots_pack_size_e2m3_sapphireamx,
                                nk_dots_pack_e2m3_sapphireamx, nk_dots_packed_e2m3_sapphireamx);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_sapphireamx", nk_dots_pack_size_e2m1_sapphireamx,
                                nk_dots_pack_e2m1_sapphireamx, nk_dots_packed_e2m1_sapphireamx);
        run_dots_packed<nk_nvfp4_k>(env, "dots_packed_nvfp4_sapphireamx", nk_dots_pack_size_nvfp4_sapphireamx,
                                    nk_dots_pack_nvfp4_sapphireamx, nk_dots_packed_nvfp4_sapphireamx);
        run_dots_packed<nk_mxfp4_k>(env, "dots_packed_mxfp4_sapphireamx", nk_dots_pack_size_mxfp4_sapphireamx,
                                    nk_dots_pack_mxfp4_sapphireamx, nk_dots_packed_mxfp4_sapphireamx);
        run_dots_packed<nk_mxfp8e4m3_k>(env, "dots_packed_mxfp8e4m3_sapphireamx",
                                        nk_dots_pack_size_mxfp8e4m3_sapphireamx, nk_dots_pack_mxfp8e4m3_sapphireamx,
                                        nk_dots_packed_mxfp8e4m3_sapphireamx);
        run_dots_packed<nk_mxfp8e5m2_k>(env, "dots_packed_mxfp8e5m2_sapphireamx",
                                        nk_dots_pack_size_mxfp8e5m2_sapphireamx, nk_dots_pack_mxfp8e5m2_sapphireamx,
                                        nk_dots_packed_mxfp8e5m2_sapphireamx);
        run_dots_packed<i8_k>(env, "dots_packed_i8_sapphireamx", nk_dots_pack_size_i8_sapphireamx,
                              nk_dots_pack_i8_sapphireamx, nk_dots_packed_i8_sapphireamx);
        run_dots_packed<u8_k>(env, "dots_packed_u8_sapphireamx", nk_dots_pack_size_u8_sapphireamx,
                              nk_dots_pack_u8_sapphireamx, nk_dots_packed_u8_sapphireamx);

        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_sapphireamx", nk_dots_symmetric_bf16_sapphireamx);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_sapphireamx", nk_dots_symmetric_e5m2_sapphireamx);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_sapphireamx", nk_dots_symmetric_e4m3_sapphireamx);
        run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_sapphireamx", nk_dots_symmetric_e3m2_sapphireamx);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_sapphireamx", nk_dots_symmetric_e2m3_sapphireamx);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_sapphireamx", nk_dots_symmetric_e2m1_sapphireamx);
        run_dots_symmetric<nk_nvfp4_k>(env, "dots_symmetric_nvfp4_sapphireamx", nk_dots_symmetric_nvfp4_sapphireamx);
        run_dots_symmetric<nk_mxfp4_k>(env, "dots_symmetric_mxfp4_sapphireamx", nk_dots_symmetric_mxfp4_sapphireamx);
        run_dots_symmetric<nk_mxfp8e4m3_k>(env, "dots_symmetric_mxfp8e4m3_sapphireamx",
                                           nk_dots_symmetric_mxfp8e4m3_sapphireamx);
        run_dots_symmetric<nk_mxfp8e5m2_k>(env, "dots_symmetric_mxfp8e5m2_sapphireamx",
                                           nk_dots_symmetric_mxfp8e5m2_sapphireamx);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_sapphireamx", nk_dots_symmetric_i8_sapphireamx);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_sapphireamx", nk_dots_symmetric_u8_sapphireamx);

        run_attention<bf16_k>(env, "attention_packed_bf16_sapphireamx", nk_attention_pack_size_bf16_sapphireamx,
                              nk_attention_pack_bf16_sapphireamx, nk_attention_packed_bf16_sapphireamx);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_sapphireamx", nk_attention_pack_size_e4m3_sapphireamx,
                              nk_attention_pack_e4m3_sapphireamx, nk_attention_packed_e4m3_sapphireamx);
        run_attention<i8_k>(env, "attention_packed_i8_sapphireamx", nk_attention_pack_size_i8_sapphireamx,
                            nk_attention_pack_i8_sapphireamx, nk_attention_packed_i8_sapphireamx);

        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_sapphireamx", nk_dots_pack_size_bf16_sapphireamx,
                                    nk_dots_pack_bf16_sapphireamx, nk_angulars_packed_bf16_sapphireamx);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_sapphireamx", nk_dots_pack_size_e5m2_sapphireamx,
                                    nk_dots_pack_e5m2_sapphireamx, nk_angulars_packed_e5m2_sapphireamx);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_sapphireamx", nk_dots_pack_size_e4m3_sapphireamx,
                                    nk_dots_pack_e4m3_sapphireamx, nk_angulars_packed_e4m3_sapphireamx);
        run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_sapphireamx", nk_dots_pack_size_e3m2_sapphireamx,
                                    nk_dots_pack_e3m2_sapphireamx, nk_angulars_packed_e3m2_sapphireamx);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_sapphireamx", nk_dots_pack_size_e2m3_sapphireamx,
                                    nk_dots_pack_e2m3_sapphireamx, nk_angulars_packed_e2m3_sapphireamx);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_sapphireamx", nk_dots_pack_size_e2m1_sapphireamx,
                                    nk_dots_pack_e2m1_sapphireamx, nk_angulars_packed_e2m1_sapphireamx);
        run_angulars_packed<nk_nvfp4_k>(env, "angulars_packed_nvfp4_sapphireamx", nk_dots_pack_size_nvfp4_sapphireamx,
                                        nk_dots_pack_nvfp4_sapphireamx, nk_angulars_packed_nvfp4_sapphireamx);
        run_angulars_packed<nk_mxfp4_k>(env, "angulars_packed_mxfp4_sapphireamx", nk_dots_pack_size_mxfp4_sapphireamx,
                                        nk_dots_pack_mxfp4_sapphireamx, nk_angulars_packed_mxfp4_sapphireamx);
        run_angulars_packed<nk_mxfp8e4m3_k>(env, "angulars_packed_mxfp8e4m3_sapphireamx",
                                            nk_dots_pack_size_mxfp8e4m3_sapphireamx, nk_dots_pack_mxfp8e4m3_sapphireamx,
                                            nk_angulars_packed_mxfp8e4m3_sapphireamx);
        run_angulars_packed<nk_mxfp8e5m2_k>(env, "angulars_packed_mxfp8e5m2_sapphireamx",
                                            nk_dots_pack_size_mxfp8e5m2_sapphireamx, nk_dots_pack_mxfp8e5m2_sapphireamx,
                                            nk_angulars_packed_mxfp8e5m2_sapphireamx);
        run_angulars_packed<i8_k>(env, "angulars_packed_i8_sapphireamx", nk_dots_pack_size_i8_sapphireamx,
                                  nk_dots_pack_i8_sapphireamx, nk_angulars_packed_i8_sapphireamx);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_sapphireamx", nk_dots_pack_size_u8_sapphireamx,
                                  nk_dots_pack_u8_sapphireamx, nk_angulars_packed_u8_sapphireamx);

        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_sapphireamx",
                                       nk_angulars_symmetric_bf16_sapphireamx);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_sapphireamx",
                                       nk_angulars_symmetric_e5m2_sapphireamx);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_sapphireamx",
                                       nk_angulars_symmetric_e4m3_sapphireamx);
        run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_sapphireamx",
                                       nk_angulars_symmetric_e3m2_sapphireamx);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_sapphireamx",
                                       nk_angulars_symmetric_e2m3_sapphireamx);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_sapphireamx",
                                       nk_angulars_symmetric_e2m1_sapphireamx);
        run_angulars_symmetric<nk_nvfp4_k>(env, "angulars_symmetric_nvfp4_sapphireamx",
                                           nk_angulars_symmetric_nvfp4_sapphireamx);
        run_angulars_symmetric<nk_mxfp4_k>(env, "angulars_symmetric_mxfp4_sapphireamx",
                                           nk_angulars_symmetric_mxfp4_sapphireamx);
        run_angulars_symmetric<nk_mxfp8e4m3_k>(env, "angulars_symmetric_mxfp8e4m3_sapphireamx",
                                               nk_angulars_symmetric_mxfp8e4m3_sapphireamx);
        run_angulars_symmetric<nk_mxfp8e5m2_k>(env, "angulars_symmetric_mxfp8e5m2_sapphireamx",
                                               nk_angulars_symmetric_mxfp8e5m2_sapphireamx);
        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_sapphireamx", nk_angulars_symmetric_i8_sapphireamx);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_sapphireamx", nk_angulars_symmetric_u8_sapphireamx);

        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_sapphireamx", nk_dots_pack_size_bf16_sapphireamx,
                                      nk_dots_pack_bf16_sapphireamx, nk_euclideans_packed_bf16_sapphireamx);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_sapphireamx", nk_dots_pack_size_e5m2_sapphireamx,
                                      nk_dots_pack_e5m2_sapphireamx, nk_euclideans_packed_e5m2_sapphireamx);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_sapphireamx", nk_dots_pack_size_e4m3_sapphireamx,
                                      nk_dots_pack_e4m3_sapphireamx, nk_euclideans_packed_e4m3_sapphireamx);
        run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_sapphireamx", nk_dots_pack_size_e3m2_sapphireamx,
                                      nk_dots_pack_e3m2_sapphireamx, nk_euclideans_packed_e3m2_sapphireamx);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_sapphireamx", nk_dots_pack_size_e2m3_sapphireamx,
                                      nk_dots_pack_e2m3_sapphireamx, nk_euclideans_packed_e2m3_sapphireamx);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_sapphireamx", nk_dots_pack_size_e2m1_sapphireamx,
                                      nk_dots_pack_e2m1_sapphireamx, nk_euclideans_packed_e2m1_sapphireamx);
        run_euclideans_packed<nk_nvfp4_k>(env, "euclideans_packed_nvfp4_sapphireamx",
                                          nk_dots_pack_size_nvfp4_sapphireamx, nk_dots_pack_nvfp4_sapphireamx,
                                          nk_euclideans_packed_nvfp4_sapphireamx);
        run_euclideans_packed<nk_mxfp4_k>(env, "euclideans_packed_mxfp4_sapphireamx",
                                          nk_dots_pack_size_mxfp4_sapphireamx, nk_dots_pack_mxfp4_sapphireamx,
                                          nk_euclideans_packed_mxfp4_sapphireamx);
        run_euclideans_packed<nk_mxfp8e4m3_k>(
            env, "euclideans_packed_mxfp8e4m3_sapphireamx", nk_dots_pack_size_mxfp8e4m3_sapphireamx,
            nk_dots_pack_mxfp8e4m3_sapphireamx, nk_euclideans_packed_mxfp8e4m3_sapphireamx);
        run_euclideans_packed<nk_mxfp8e5m2_k>(
            env, "euclideans_packed_mxfp8e5m2_sapphireamx", nk_dots_pack_size_mxfp8e5m2_sapphireamx,
            nk_dots_pack_mxfp8e5m2_sapphireamx, nk_euclideans_packed_mxfp8e5m2_sapphireamx);
        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_sapphireamx", nk_dots_pack_size_i8_sapphireamx,
                                    nk_dots_pack_i8_sapphireamx, nk_euclideans_packed_i8_sapphireamx);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_sapphireamx", nk_dots_pack_size_u8_sapphireamx,
                                    nk_dots_pack_u8_sapphireamx, nk_euclideans_packed_u8_sapphireamx);

        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_sapphireamx",
                                         nk_euclideans_symmetric_bf16_sapphireamx);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_sapphireamx",
                                         nk_euclideans_symmetric_e5m2_sapphireamx);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_sapphireamx",
                                         nk_euclideans_symmetric_e4m3_sapphireamx);
        run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_sapphireamx",
                                         nk_euclideans_symmetric_e3m2_sapphireamx);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_sapphireamx",
                                         nk_euclideans_symmetric_e2m3_sapphireamx);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_sapphireamx",
                                         nk_euclideans_symmetric_e2m1_sapphireamx);
        run_euclideans_symmetric<nk_nvfp4_k>(env, "euclideans_symmetric_nvfp4_sapphireamx",
                                             nk_euclideans_symmetric_nvfp4_sapphireamx);
        run_euclideans_symmetric<nk_mxfp4_k>(env, "euclideans_symmetric_mxfp4_sapphireamx",
                                             nk_euclideans_symmetric_mxfp4_sapphireamx);
        run_euclideans_symmetric<nk_mxfp8e4m3_k>(env, "euclideans_symmetric_mxfp8e4m3_sapphireamx",
                                                 nk_euclideans_symmetric_mxfp8e4m3_sapphireamx);
        run_euclideans_symmetric<nk_mxfp8e5m2_k>(env, "euclideans_symmetric_mxfp8e5m2_sapphireamx",
                                                 nk_euclideans_symmetric_mxfp8e5m2_sapphireamx);
        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_sapphireamx",
                                       nk_euclideans_symmetric_i8_sapphireamx);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_sapphireamx",
                                       nk_euclideans_symmetric_u8_sapphireamx);
    }

#endif

#if NUMKONG_TARGET_GRANITEAMX
    if (section(env, "Cross Granite AMX", nk_cap_graniteamx_k)) {
        run_dots_packed<f16_k>(env, "dots_packed_f16_graniteamx", nk_dots_pack_size_f16_graniteamx,
                               nk_dots_pack_f16_graniteamx, nk_dots_packed_f16_graniteamx);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_graniteamx", nk_dots_symmetric_f16_graniteamx);

        run_angulars_packed<f16_k>(env, "angulars_packed_f16_graniteamx", nk_dots_pack_size_f16_graniteamx,
                                   nk_dots_pack_f16_graniteamx, nk_angulars_packed_f16_graniteamx);
        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_graniteamx", nk_angulars_symmetric_f16_graniteamx);

        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_graniteamx", nk_dots_pack_size_f16_graniteamx,
                                     nk_dots_pack_f16_graniteamx, nk_euclideans_packed_f16_graniteamx);
        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_graniteamx",
                                        nk_euclideans_symmetric_f16_graniteamx);

        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_graniteamx", nk_dots_pack_size_e5m2_graniteamx,
                                nk_dots_pack_e5m2_graniteamx, nk_dots_packed_e5m2_graniteamx);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_graniteamx", nk_dots_symmetric_e5m2_graniteamx);

        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_graniteamx", nk_dots_pack_size_e5m2_graniteamx,
                                    nk_dots_pack_e5m2_graniteamx, nk_angulars_packed_e5m2_graniteamx);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_graniteamx",
                                       nk_angulars_symmetric_e5m2_graniteamx);

        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_graniteamx", nk_dots_pack_size_e5m2_graniteamx,
                                      nk_dots_pack_e5m2_graniteamx, nk_euclideans_packed_e5m2_graniteamx);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_graniteamx",
                                         nk_euclideans_symmetric_e5m2_graniteamx);
    }
#endif

#if NUMKONG_TARGET_DIAMONDAMX
    if (section(env, "Cross Diamond AMX", nk_cap_diamondamx_k)) {
        run_attention<e4m3_k>(env, "attention_packed_e4m3_diamondamx", nk_attention_pack_size_e4m3_diamondamx,
                              nk_attention_pack_e4m3_diamondamx, nk_attention_packed_e4m3_diamondamx);
    }
#endif
}

} // namespace ashvardanian::numkong::bench
