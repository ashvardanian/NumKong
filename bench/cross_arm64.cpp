/**
 *  @file bench/cross_arm64.cpp
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief Batch operation benchmarks, Arm64 ISA family.
 *
 *  Covers NEON, NEONBFDOT, NEONFHM, NEONSDOT, NEONFP8, SME, SMEBI32, SMEF64.
 */

#include "numkong/attention.h" // `nk_attention_pack_size_bf16_sme`
#include "numkong/dot.h"       // `nk_cap_neon_k`
#include "numkong/dots.h"     // `nk_dots_pack_size_f16_sme`
#include "numkong/sets.h"     // `nk_hammings_packed_u1_smebi32`
#include "numkong/spatials.h" // `nk_angulars_packed_workspace_nvfp4_sme`

#include "cross.hpp" // `run_dots_packed`

namespace ashvardanian::numkong::bench {

void bench_cross_arm64(bench_settings_t const &env) {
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

#if NUMKONG_TARGET_NEON
    if (section(env, "Cross NEON", nk_cap_neon_k)) {

        run_dots_packed<f64_k>(env, "dots_packed_f64_neon", nk_dots_pack_size_f64_neon, nk_dots_pack_f64_neon,
                               nk_dots_packed_f64_neon);
        run_dots_packed<f32_k>(env, "dots_packed_f32_neon", nk_dots_pack_size_f32_neon, nk_dots_pack_f32_neon,
                               nk_dots_packed_f32_neon);
        run_dots_packed<bf16_k>(env, "dots_packed_bf16_neon", nk_dots_pack_size_bf16_neon, nk_dots_pack_bf16_neon,
                                nk_dots_packed_bf16_neon);
        run_dots_packed_gradients<bf16_k>(env, "dots_packed_gradients_bf16_neon", nk_dots_packed_gradients_bf16_neon);
        run_dots_packed_gradients<f16_k>(env, "dots_packed_gradients_f16_neon", nk_dots_packed_gradients_f16_neon);
        run_dots_packed<u1_k>(env, "dots_packed_u1_neon", nk_dots_pack_size_u1_neon, nk_dots_pack_u1_neon,
                              nk_dots_packed_u1_neon);

        run_dots_symmetric<f64_k>(env, "dots_symmetric_f64_neon", nk_dots_symmetric_f64_neon);
        run_dots_symmetric<f32_k>(env, "dots_symmetric_f32_neon", nk_dots_symmetric_f32_neon);
        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_neon", nk_dots_symmetric_bf16_neon);
        run_dots_symmetric<u1_k>(env, "dots_symmetric_u1_neon", nk_dots_symmetric_u1_neon);

        run_angulars_packed<f64_k>(env, "angulars_packed_f64_neon", nk_dots_pack_size_f64_neon, nk_dots_pack_f64_neon,
                                   nk_angulars_packed_f64_neon);
        run_angulars_packed<f32_k>(env, "angulars_packed_f32_neon", nk_dots_pack_size_f32_neon, nk_dots_pack_f32_neon,
                                   nk_angulars_packed_f32_neon);
        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_neon", nk_dots_pack_size_bf16_neon,
                                    nk_dots_pack_bf16_neon, nk_angulars_packed_bf16_neon);

        run_angulars_symmetric<f64_k>(env, "angulars_symmetric_f64_neon", nk_angulars_symmetric_f64_neon);
        run_angulars_symmetric<f32_k>(env, "angulars_symmetric_f32_neon", nk_angulars_symmetric_f32_neon);
        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_neon", nk_angulars_symmetric_bf16_neon);

        run_euclideans_packed<f64_k>(env, "euclideans_packed_f64_neon", nk_dots_pack_size_f64_neon,
                                     nk_dots_pack_f64_neon, nk_euclideans_packed_f64_neon);
        run_euclideans_packed<f32_k>(env, "euclideans_packed_f32_neon", nk_dots_pack_size_f32_neon,
                                     nk_dots_pack_f32_neon, nk_euclideans_packed_f32_neon);
        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_neon", nk_dots_pack_size_bf16_neon,
                                      nk_dots_pack_bf16_neon, nk_euclideans_packed_bf16_neon);

        run_euclideans_symmetric<f64_k>(env, "euclideans_symmetric_f64_neon", nk_euclideans_symmetric_f64_neon);
        run_euclideans_symmetric<f32_k>(env, "euclideans_symmetric_f32_neon", nk_euclideans_symmetric_f32_neon);
        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_neon", nk_euclideans_symmetric_bf16_neon);

        run_hammings_packed<u1_k>(env, "hammings_packed_u1_neon", nk_dots_pack_size_u1_neon, nk_dots_pack_u1_neon,
                                  nk_hammings_packed_u1_neon);
        run_hammings_symmetric<u1_k>(env, "hammings_symmetric_u1_neon", nk_hammings_symmetric_u1_neon);

        run_jaccards_packed<u1_k>(env, "jaccards_packed_u1_neon", nk_dots_pack_size_u1_neon, nk_dots_pack_u1_neon,
                                  nk_jaccards_packed_u1_neon);
        run_jaccards_symmetric<u1_k>(env, "jaccards_symmetric_u1_neon", nk_jaccards_symmetric_u1_neon);

        run_dots_packed<f16_k>(env, "dots_packed_f16_neon", nk_dots_pack_size_f16_neon, nk_dots_pack_f16_neon,
                               nk_dots_packed_f16_neon);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_neon", nk_dots_symmetric_f16_neon);

        run_angulars_packed<f16_k>(env, "angulars_packed_f16_neon", nk_dots_pack_size_f16_neon, nk_dots_pack_f16_neon,
                                   nk_angulars_packed_f16_neon);
        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_neon", nk_angulars_symmetric_f16_neon);
        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_neon", nk_dots_pack_size_f16_neon,
                                     nk_dots_pack_f16_neon, nk_euclideans_packed_f16_neon);
        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_neon", nk_euclideans_symmetric_f16_neon);
        run_dots_packed<nk_nvfp4_k>(env, "dots_packed_nvfp4_neon", nk_dots_pack_size_nvfp4_neon,
                                    nk_dots_pack_nvfp4_neon,
                                    with_workspace(nk_dots_packed_nvfp4_neon, nk_dots_packed_workspace_nvfp4_neon));
        run_dots_symmetric<nk_nvfp4_k>(
            env, "dots_symmetric_nvfp4_neon",
            with_workspace(nk_dots_symmetric_nvfp4_neon, nk_dots_symmetric_workspace_nvfp4_neon));
        run_angulars_packed<nk_nvfp4_k>(
            env, "angulars_packed_nvfp4_neon", nk_dots_pack_size_nvfp4_neon, nk_dots_pack_nvfp4_neon,
            with_workspace(nk_angulars_packed_nvfp4_neon, nk_angulars_packed_workspace_nvfp4_neon));
        run_angulars_symmetric<nk_nvfp4_k>(
            env, "angulars_symmetric_nvfp4_neon",
            with_workspace(nk_angulars_symmetric_nvfp4_neon, nk_angulars_symmetric_workspace_nvfp4_neon));
        run_euclideans_packed<nk_nvfp4_k>(
            env, "euclideans_packed_nvfp4_neon", nk_dots_pack_size_nvfp4_neon, nk_dots_pack_nvfp4_neon,
            with_workspace(nk_euclideans_packed_nvfp4_neon, nk_euclideans_packed_workspace_nvfp4_neon));
        run_euclideans_symmetric<nk_nvfp4_k>(
            env, "euclideans_symmetric_nvfp4_neon",
            with_workspace(nk_euclideans_symmetric_nvfp4_neon, nk_euclideans_symmetric_workspace_nvfp4_neon));
        run_dots_packed<nk_mxfp4_k>(env, "dots_packed_mxfp4_neon", nk_dots_pack_size_mxfp4_neon,
                                    nk_dots_pack_mxfp4_neon,
                                    with_workspace(nk_dots_packed_mxfp4_neon, nk_dots_packed_workspace_mxfp4_neon));
        run_dots_symmetric<nk_mxfp4_k>(
            env, "dots_symmetric_mxfp4_neon",
            with_workspace(nk_dots_symmetric_mxfp4_neon, nk_dots_symmetric_workspace_mxfp4_neon));
        run_angulars_packed<nk_mxfp4_k>(
            env, "angulars_packed_mxfp4_neon", nk_dots_pack_size_mxfp4_neon, nk_dots_pack_mxfp4_neon,
            with_workspace(nk_angulars_packed_mxfp4_neon, nk_angulars_packed_workspace_mxfp4_neon));
        run_angulars_symmetric<nk_mxfp4_k>(
            env, "angulars_symmetric_mxfp4_neon",
            with_workspace(nk_angulars_symmetric_mxfp4_neon, nk_angulars_symmetric_workspace_mxfp4_neon));
        run_euclideans_packed<nk_mxfp4_k>(
            env, "euclideans_packed_mxfp4_neon", nk_dots_pack_size_mxfp4_neon, nk_dots_pack_mxfp4_neon,
            with_workspace(nk_euclideans_packed_mxfp4_neon, nk_euclideans_packed_workspace_mxfp4_neon));
        run_euclideans_symmetric<nk_mxfp4_k>(
            env, "euclideans_symmetric_mxfp4_neon",
            with_workspace(nk_euclideans_symmetric_mxfp4_neon, nk_euclideans_symmetric_workspace_mxfp4_neon));
        run_dots_packed<nk_mxfp6e2m3_k>(
            env, "dots_packed_mxfp6e2m3_neon", nk_dots_pack_size_mxfp6e2m3_neon, nk_dots_pack_mxfp6e2m3_neon,
            with_workspace(nk_dots_packed_mxfp6e2m3_neon, nk_dots_packed_workspace_mxfp6e2m3_neon));
        run_dots_symmetric<nk_mxfp6e2m3_k>(
            env, "dots_symmetric_mxfp6e2m3_neon",
            with_workspace(nk_dots_symmetric_mxfp6e2m3_neon, nk_dots_symmetric_workspace_mxfp6e2m3_neon));
        run_angulars_packed<nk_mxfp6e2m3_k>(
            env, "angulars_packed_mxfp6e2m3_neon", nk_dots_pack_size_mxfp6e2m3_neon, nk_dots_pack_mxfp6e2m3_neon,
            with_workspace(nk_angulars_packed_mxfp6e2m3_neon, nk_angulars_packed_workspace_mxfp6e2m3_neon));
        run_angulars_symmetric<nk_mxfp6e2m3_k>(
            env, "angulars_symmetric_mxfp6e2m3_neon",
            with_workspace(nk_angulars_symmetric_mxfp6e2m3_neon, nk_angulars_symmetric_workspace_mxfp6e2m3_neon));
        run_euclideans_packed<nk_mxfp6e2m3_k>(
            env, "euclideans_packed_mxfp6e2m3_neon", nk_dots_pack_size_mxfp6e2m3_neon, nk_dots_pack_mxfp6e2m3_neon,
            with_workspace(nk_euclideans_packed_mxfp6e2m3_neon, nk_euclideans_packed_workspace_mxfp6e2m3_neon));
        run_euclideans_symmetric<nk_mxfp6e2m3_k>(
            env, "euclideans_symmetric_mxfp6e2m3_neon",
            with_workspace(nk_euclideans_symmetric_mxfp6e2m3_neon, nk_euclideans_symmetric_workspace_mxfp6e2m3_neon));
        run_dots_packed<nk_mxfp6e3m2_k>(
            env, "dots_packed_mxfp6e3m2_neon", nk_dots_pack_size_mxfp6e3m2_neon, nk_dots_pack_mxfp6e3m2_neon,
            with_workspace(nk_dots_packed_mxfp6e3m2_neon, nk_dots_packed_workspace_mxfp6e3m2_neon));
        run_dots_symmetric<nk_mxfp6e3m2_k>(
            env, "dots_symmetric_mxfp6e3m2_neon",
            with_workspace(nk_dots_symmetric_mxfp6e3m2_neon, nk_dots_symmetric_workspace_mxfp6e3m2_neon));
        run_angulars_packed<nk_mxfp6e3m2_k>(
            env, "angulars_packed_mxfp6e3m2_neon", nk_dots_pack_size_mxfp6e3m2_neon, nk_dots_pack_mxfp6e3m2_neon,
            with_workspace(nk_angulars_packed_mxfp6e3m2_neon, nk_angulars_packed_workspace_mxfp6e3m2_neon));
        run_angulars_symmetric<nk_mxfp6e3m2_k>(
            env, "angulars_symmetric_mxfp6e3m2_neon",
            with_workspace(nk_angulars_symmetric_mxfp6e3m2_neon, nk_angulars_symmetric_workspace_mxfp6e3m2_neon));
        run_euclideans_packed<nk_mxfp6e3m2_k>(
            env, "euclideans_packed_mxfp6e3m2_neon", nk_dots_pack_size_mxfp6e3m2_neon, nk_dots_pack_mxfp6e3m2_neon,
            with_workspace(nk_euclideans_packed_mxfp6e3m2_neon, nk_euclideans_packed_workspace_mxfp6e3m2_neon));
        run_euclideans_symmetric<nk_mxfp6e3m2_k>(
            env, "euclideans_symmetric_mxfp6e3m2_neon",
            with_workspace(nk_euclideans_symmetric_mxfp6e3m2_neon, nk_euclideans_symmetric_workspace_mxfp6e3m2_neon));
        run_dots_packed<nk_mxfp8e4m3_k>(
            env, "dots_packed_mxfp8e4m3_neon", nk_dots_pack_size_mxfp8e4m3_neon, nk_dots_pack_mxfp8e4m3_neon,
            with_workspace(nk_dots_packed_mxfp8e4m3_neon, nk_dots_packed_workspace_mxfp8e4m3_neon));
        run_dots_symmetric<nk_mxfp8e4m3_k>(
            env, "dots_symmetric_mxfp8e4m3_neon",
            with_workspace(nk_dots_symmetric_mxfp8e4m3_neon, nk_dots_symmetric_workspace_mxfp8e4m3_neon));
        run_angulars_packed<nk_mxfp8e4m3_k>(
            env, "angulars_packed_mxfp8e4m3_neon", nk_dots_pack_size_mxfp8e4m3_neon, nk_dots_pack_mxfp8e4m3_neon,
            with_workspace(nk_angulars_packed_mxfp8e4m3_neon, nk_angulars_packed_workspace_mxfp8e4m3_neon));
        run_angulars_symmetric<nk_mxfp8e4m3_k>(
            env, "angulars_symmetric_mxfp8e4m3_neon",
            with_workspace(nk_angulars_symmetric_mxfp8e4m3_neon, nk_angulars_symmetric_workspace_mxfp8e4m3_neon));
        run_euclideans_packed<nk_mxfp8e4m3_k>(
            env, "euclideans_packed_mxfp8e4m3_neon", nk_dots_pack_size_mxfp8e4m3_neon, nk_dots_pack_mxfp8e4m3_neon,
            with_workspace(nk_euclideans_packed_mxfp8e4m3_neon, nk_euclideans_packed_workspace_mxfp8e4m3_neon));
        run_euclideans_symmetric<nk_mxfp8e4m3_k>(
            env, "euclideans_symmetric_mxfp8e4m3_neon",
            with_workspace(nk_euclideans_symmetric_mxfp8e4m3_neon, nk_euclideans_symmetric_workspace_mxfp8e4m3_neon));
        run_dots_packed<nk_mxfp8e5m2_k>(
            env, "dots_packed_mxfp8e5m2_neon", nk_dots_pack_size_mxfp8e5m2_neon, nk_dots_pack_mxfp8e5m2_neon,
            with_workspace(nk_dots_packed_mxfp8e5m2_neon, nk_dots_packed_workspace_mxfp8e5m2_neon));
        run_dots_symmetric<nk_mxfp8e5m2_k>(
            env, "dots_symmetric_mxfp8e5m2_neon",
            with_workspace(nk_dots_symmetric_mxfp8e5m2_neon, nk_dots_symmetric_workspace_mxfp8e5m2_neon));
        run_angulars_packed<nk_mxfp8e5m2_k>(
            env, "angulars_packed_mxfp8e5m2_neon", nk_dots_pack_size_mxfp8e5m2_neon, nk_dots_pack_mxfp8e5m2_neon,
            with_workspace(nk_angulars_packed_mxfp8e5m2_neon, nk_angulars_packed_workspace_mxfp8e5m2_neon));
        run_angulars_symmetric<nk_mxfp8e5m2_k>(
            env, "angulars_symmetric_mxfp8e5m2_neon",
            with_workspace(nk_angulars_symmetric_mxfp8e5m2_neon, nk_angulars_symmetric_workspace_mxfp8e5m2_neon));
        run_euclideans_packed<nk_mxfp8e5m2_k>(
            env, "euclideans_packed_mxfp8e5m2_neon", nk_dots_pack_size_mxfp8e5m2_neon, nk_dots_pack_mxfp8e5m2_neon,
            with_workspace(nk_euclideans_packed_mxfp8e5m2_neon, nk_euclideans_packed_workspace_mxfp8e5m2_neon));
        run_euclideans_symmetric<nk_mxfp8e5m2_k>(
            env, "euclideans_symmetric_mxfp8e5m2_neon",
            with_workspace(nk_euclideans_symmetric_mxfp8e5m2_neon, nk_euclideans_symmetric_workspace_mxfp8e5m2_neon));

        run_attention<bf16_k>(env, "attention_packed_bf16_neon", nk_attention_pack_size_bf16_neon,
                              nk_attention_pack_bf16_neon, nk_attention_packed_bf16_neon);
        run_attention<f16_k>(env, "attention_packed_f16_neon", nk_attention_pack_size_f16_neon,
                             nk_attention_pack_f16_neon, nk_attention_packed_f16_neon);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_neon", nk_attention_pack_size_e4m3_neon,
                              nk_attention_pack_e4m3_neon, nk_attention_packed_e4m3_neon);
        run_attention<i8_k>(env, "attention_packed_i8_neon", nk_attention_pack_size_i8_neon, nk_attention_pack_i8_neon,
                            nk_attention_packed_i8_neon);
        run_attention<nk_nvfp4_k>(env, "attention_packed_nvfp4_neon", nk_attention_pack_size_nvfp4_neon,
                                  nk_attention_pack_nvfp4_neon, nk_attention_packed_nvfp4_neon);
        run_attention<nk_mxfp4_k>(env, "attention_packed_mxfp4_neon", nk_attention_pack_size_mxfp4_neon,
                                  nk_attention_pack_mxfp4_neon, nk_attention_packed_mxfp4_neon);
        run_attention<nk_mxfp6e2m3_k>(env, "attention_packed_mxfp6e2m3_neon", nk_attention_pack_size_mxfp6e2m3_neon,
                                      nk_attention_pack_mxfp6e2m3_neon, nk_attention_packed_mxfp6e2m3_neon);
        run_attention<nk_mxfp6e3m2_k>(env, "attention_packed_mxfp6e3m2_neon", nk_attention_pack_size_mxfp6e3m2_neon,
                                      nk_attention_pack_mxfp6e3m2_neon, nk_attention_packed_mxfp6e3m2_neon);
        run_attention<nk_mxfp8e4m3_k>(env, "attention_packed_mxfp8e4m3_neon", nk_attention_pack_size_mxfp8e4m3_neon,
                                      nk_attention_pack_mxfp8e4m3_neon, nk_attention_packed_mxfp8e4m3_neon);
        run_attention<nk_mxfp8e5m2_k>(env, "attention_packed_mxfp8e5m2_neon", nk_attention_pack_size_mxfp8e5m2_neon,
                                      nk_attention_pack_mxfp8e5m2_neon, nk_attention_packed_mxfp8e5m2_neon);
        run_attention_rope<f32_k>(env, "attention_rope_f32_neon", nk_attention_rope_f32_neon);
        run_attention_rope<bf16_k>(env, "attention_rope_bf16_neon", nk_attention_rope_bf16_neon);
        run_attention_rope<e4m3_k>(env, "attention_rope_e4m3_neon", nk_attention_rope_e4m3_neon);
    }

#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONFHM
    if (section(env, "Cross NEON FHM", nk_cap_neonfhm_k)) {

        run_dots_packed<f16_k>(env, "dots_packed_f16_neonfhm", nk_dots_pack_size_f16_neonfhm, nk_dots_pack_f16_neonfhm,
                               nk_dots_packed_f16_neonfhm);
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_neonfhm", nk_dots_pack_size_e5m2_neonfhm,
                                nk_dots_pack_e5m2_neonfhm, nk_dots_packed_e5m2_neonfhm);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_neonfhm", nk_dots_pack_size_e4m3_neonfhm,
                                nk_dots_pack_e4m3_neonfhm, nk_dots_packed_e4m3_neonfhm);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_neonfhm", nk_dots_symmetric_f16_neonfhm);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_neonfhm", nk_dots_symmetric_e5m2_neonfhm);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_neonfhm", nk_dots_symmetric_e4m3_neonfhm);

        run_angulars_packed<f16_k>(env, "angulars_packed_f16_neonfhm", nk_dots_pack_size_f16_neonfhm,
                                   nk_dots_pack_f16_neonfhm, nk_angulars_packed_f16_neonfhm);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_neonfhm", nk_dots_pack_size_e5m2_neonfhm,
                                    nk_dots_pack_e5m2_neonfhm, nk_angulars_packed_e5m2_neonfhm);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_neonfhm", nk_dots_pack_size_e4m3_neonfhm,
                                    nk_dots_pack_e4m3_neonfhm, nk_angulars_packed_e4m3_neonfhm);

        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_neonfhm", nk_angulars_symmetric_f16_neonfhm);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_neonfhm", nk_angulars_symmetric_e5m2_neonfhm);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_neonfhm", nk_angulars_symmetric_e4m3_neonfhm);

        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_neonfhm", nk_dots_pack_size_f16_neonfhm,
                                     nk_dots_pack_f16_neonfhm, nk_euclideans_packed_f16_neonfhm);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_neonfhm", nk_dots_pack_size_e5m2_neonfhm,
                                      nk_dots_pack_e5m2_neonfhm, nk_euclideans_packed_e5m2_neonfhm);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_neonfhm", nk_dots_pack_size_e4m3_neonfhm,
                                      nk_dots_pack_e4m3_neonfhm, nk_euclideans_packed_e4m3_neonfhm);

        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_neonfhm", nk_euclideans_symmetric_f16_neonfhm);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_neonfhm",
                                         nk_euclideans_symmetric_e5m2_neonfhm);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_neonfhm",
                                         nk_euclideans_symmetric_e4m3_neonfhm);
        run_dots_packed<nk_mxfp8e4m3_k>(
            env, "dots_packed_mxfp8e4m3_neonfhm", nk_dots_pack_size_mxfp8e4m3_neonfhm, nk_dots_pack_mxfp8e4m3_neonfhm,
            with_workspace(nk_dots_packed_mxfp8e4m3_neonfhm, nk_dots_packed_workspace_mxfp8e4m3_neonfhm));
        run_dots_symmetric<nk_mxfp8e4m3_k>(
            env, "dots_symmetric_mxfp8e4m3_neonfhm",
            with_workspace(nk_dots_symmetric_mxfp8e4m3_neonfhm, nk_dots_symmetric_workspace_mxfp8e4m3_neonfhm));
        run_angulars_packed<nk_mxfp8e4m3_k>(
            env, "angulars_packed_mxfp8e4m3_neonfhm", nk_dots_pack_size_mxfp8e4m3_neonfhm,
            nk_dots_pack_mxfp8e4m3_neonfhm,
            with_workspace(nk_angulars_packed_mxfp8e4m3_neonfhm, nk_angulars_packed_workspace_mxfp8e4m3_neonfhm));
        run_angulars_symmetric<nk_mxfp8e4m3_k>(
            env, "angulars_symmetric_mxfp8e4m3_neonfhm",
            with_workspace(nk_angulars_symmetric_mxfp8e4m3_neonfhm, nk_angulars_symmetric_workspace_mxfp8e4m3_neonfhm));
        run_euclideans_packed<nk_mxfp8e4m3_k>(
            env, "euclideans_packed_mxfp8e4m3_neonfhm", nk_dots_pack_size_mxfp8e4m3_neonfhm,
            nk_dots_pack_mxfp8e4m3_neonfhm,
            with_workspace(nk_euclideans_packed_mxfp8e4m3_neonfhm, nk_euclideans_packed_workspace_mxfp8e4m3_neonfhm));
        run_euclideans_symmetric<nk_mxfp8e4m3_k>(env, "euclideans_symmetric_mxfp8e4m3_neonfhm",
                                                 with_workspace(nk_euclideans_symmetric_mxfp8e4m3_neonfhm,
                                                                nk_euclideans_symmetric_workspace_mxfp8e4m3_neonfhm));
        run_dots_packed<nk_mxfp8e5m2_k>(
            env, "dots_packed_mxfp8e5m2_neonfhm", nk_dots_pack_size_mxfp8e5m2_neonfhm, nk_dots_pack_mxfp8e5m2_neonfhm,
            with_workspace(nk_dots_packed_mxfp8e5m2_neonfhm, nk_dots_packed_workspace_mxfp8e5m2_neonfhm));
        run_dots_symmetric<nk_mxfp8e5m2_k>(
            env, "dots_symmetric_mxfp8e5m2_neonfhm",
            with_workspace(nk_dots_symmetric_mxfp8e5m2_neonfhm, nk_dots_symmetric_workspace_mxfp8e5m2_neonfhm));
        run_angulars_packed<nk_mxfp8e5m2_k>(
            env, "angulars_packed_mxfp8e5m2_neonfhm", nk_dots_pack_size_mxfp8e5m2_neonfhm,
            nk_dots_pack_mxfp8e5m2_neonfhm,
            with_workspace(nk_angulars_packed_mxfp8e5m2_neonfhm, nk_angulars_packed_workspace_mxfp8e5m2_neonfhm));
        run_angulars_symmetric<nk_mxfp8e5m2_k>(
            env, "angulars_symmetric_mxfp8e5m2_neonfhm",
            with_workspace(nk_angulars_symmetric_mxfp8e5m2_neonfhm, nk_angulars_symmetric_workspace_mxfp8e5m2_neonfhm));
        run_euclideans_packed<nk_mxfp8e5m2_k>(
            env, "euclideans_packed_mxfp8e5m2_neonfhm", nk_dots_pack_size_mxfp8e5m2_neonfhm,
            nk_dots_pack_mxfp8e5m2_neonfhm,
            with_workspace(nk_euclideans_packed_mxfp8e5m2_neonfhm, nk_euclideans_packed_workspace_mxfp8e5m2_neonfhm));
        run_euclideans_symmetric<nk_mxfp8e5m2_k>(env, "euclideans_symmetric_mxfp8e5m2_neonfhm",
                                                 with_workspace(nk_euclideans_symmetric_mxfp8e5m2_neonfhm,
                                                                nk_euclideans_symmetric_workspace_mxfp8e5m2_neonfhm));

        run_attention<f16_k>(env, "attention_packed_f16_neonfhm", nk_attention_pack_size_f16_neonfhm,
                             nk_attention_pack_f16_neonfhm, nk_attention_packed_f16_neonfhm);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_neonfhm", nk_attention_pack_size_e4m3_neonfhm,
                              nk_attention_pack_e4m3_neonfhm, nk_attention_packed_e4m3_neonfhm);
        run_attention<nk_nvfp4_k>(env, "attention_packed_nvfp4_neonfhm", nk_attention_pack_size_nvfp4_neonfhm,
                                  nk_attention_pack_nvfp4_neonfhm, nk_attention_packed_nvfp4_neonfhm);
    }
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONBFDOT
    if (section(env, "Cross NEON BF16", nk_cap_neonbfdot_k)) {
        run_dots_packed<bf16_k>(env, "dots_packed_bf16_neonbfdot", nk_dots_pack_size_bf16_neonbfdot,
                                nk_dots_pack_bf16_neonbfdot, nk_dots_packed_bf16_neonbfdot);
        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_neonbfdot", nk_dots_symmetric_bf16_neonbfdot);

        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_neonbfdot", nk_dots_pack_size_bf16_neonbfdot,
                                    nk_dots_pack_bf16_neonbfdot, nk_angulars_packed_bf16_neonbfdot);
        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_neonbfdot", nk_angulars_symmetric_bf16_neonbfdot);
        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_neonbfdot", nk_dots_pack_size_bf16_neonbfdot,
                                      nk_dots_pack_bf16_neonbfdot, nk_euclideans_packed_bf16_neonbfdot);
        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_neonbfdot",
                                         nk_euclideans_symmetric_bf16_neonbfdot);

        run_attention<bf16_k>(env, "attention_packed_bf16_neonbfdot", nk_attention_pack_size_bf16_neonbfdot,
                              nk_attention_pack_bf16_neonbfdot, nk_attention_packed_bf16_neonbfdot);
        run_attention<nk_mxfp4_k>(env, "attention_packed_mxfp4_neonbfdot", nk_attention_pack_size_mxfp4_neonbfdot,
                                  nk_attention_pack_mxfp4_neonbfdot, nk_attention_packed_mxfp4_neonbfdot);
        run_attention<nk_mxfp6e2m3_k>(env, "attention_packed_mxfp6e2m3_neonbfdot",
                                      nk_attention_pack_size_mxfp6e2m3_neonbfdot, nk_attention_pack_mxfp6e2m3_neonbfdot,
                                      nk_attention_packed_mxfp6e2m3_neonbfdot);
        run_attention<nk_mxfp6e3m2_k>(env, "attention_packed_mxfp6e3m2_neonbfdot",
                                      nk_attention_pack_size_mxfp6e3m2_neonbfdot, nk_attention_pack_mxfp6e3m2_neonbfdot,
                                      nk_attention_packed_mxfp6e3m2_neonbfdot);
        run_attention<nk_mxfp8e4m3_k>(env, "attention_packed_mxfp8e4m3_neonbfdot",
                                      nk_attention_pack_size_mxfp8e4m3_neonbfdot, nk_attention_pack_mxfp8e4m3_neonbfdot,
                                      nk_attention_packed_mxfp8e4m3_neonbfdot);
        run_attention<nk_mxfp8e5m2_k>(env, "attention_packed_mxfp8e5m2_neonbfdot",
                                      nk_attention_pack_size_mxfp8e5m2_neonbfdot, nk_attention_pack_mxfp8e5m2_neonbfdot,
                                      nk_attention_packed_mxfp8e5m2_neonbfdot);
    }
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONSDOT
    if (section(env, "Cross NEON I8", nk_cap_neonsdot_k)) {

        run_dots_packed<i8_k>(env, "dots_packed_i8_neonsdot", nk_dots_pack_size_i8_neonsdot, nk_dots_pack_i8_neonsdot,
                              nk_dots_packed_i8_neonsdot);
        run_dots_packed<i4_k>(env, "dots_packed_i4_neonsdot", nk_dots_pack_size_i4_neonsdot, nk_dots_pack_i4_neonsdot,
                              nk_dots_packed_i4_neonsdot);
        run_dots_packed<u8_k>(env, "dots_packed_u8_neonsdot", nk_dots_pack_size_u8_neonsdot, nk_dots_pack_u8_neonsdot,
                              nk_dots_packed_u8_neonsdot);
        run_dots_packed<u4_k>(env, "dots_packed_u4_neonsdot", nk_dots_pack_size_u4_neonsdot, nk_dots_pack_u4_neonsdot,
                              nk_dots_packed_u4_neonsdot);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_neonsdot", nk_dots_symmetric_i8_neonsdot);
        run_dots_symmetric<i4_k>(env, "dots_symmetric_i4_neonsdot", nk_dots_symmetric_i4_neonsdot);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_neonsdot", nk_dots_symmetric_u8_neonsdot);
        run_dots_symmetric<u4_k>(env, "dots_symmetric_u4_neonsdot", nk_dots_symmetric_u4_neonsdot);

        run_angulars_packed<i8_k>(env, "angulars_packed_i8_neonsdot", nk_dots_pack_size_i8_neonsdot,
                                  nk_dots_pack_i8_neonsdot, nk_angulars_packed_i8_neonsdot);
        run_angulars_packed<i4_k>(env, "angulars_packed_i4_neonsdot", nk_dots_pack_size_i4_neonsdot,
                                  nk_dots_pack_i4_neonsdot, nk_angulars_packed_i4_neonsdot);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_neonsdot", nk_dots_pack_size_u8_neonsdot,
                                  nk_dots_pack_u8_neonsdot, nk_angulars_packed_u8_neonsdot);
        run_angulars_packed<u4_k>(env, "angulars_packed_u4_neonsdot", nk_dots_pack_size_u4_neonsdot,
                                  nk_dots_pack_u4_neonsdot, nk_angulars_packed_u4_neonsdot);

        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_neonsdot", nk_angulars_symmetric_i8_neonsdot);
        run_angulars_symmetric<i4_k>(env, "angulars_symmetric_i4_neonsdot", nk_angulars_symmetric_i4_neonsdot);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_neonsdot", nk_angulars_symmetric_u8_neonsdot);
        run_angulars_symmetric<u4_k>(env, "angulars_symmetric_u4_neonsdot", nk_angulars_symmetric_u4_neonsdot);

        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_neonsdot", nk_dots_pack_size_i8_neonsdot,
                                    nk_dots_pack_i8_neonsdot, nk_euclideans_packed_i8_neonsdot);
        run_euclideans_packed<i4_k>(env, "euclideans_packed_i4_neonsdot", nk_dots_pack_size_i4_neonsdot,
                                    nk_dots_pack_i4_neonsdot, nk_euclideans_packed_i4_neonsdot);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_neonsdot", nk_dots_pack_size_u8_neonsdot,
                                    nk_dots_pack_u8_neonsdot, nk_euclideans_packed_u8_neonsdot);
        run_euclideans_packed<u4_k>(env, "euclideans_packed_u4_neonsdot", nk_dots_pack_size_u4_neonsdot,
                                    nk_dots_pack_u4_neonsdot, nk_euclideans_packed_u4_neonsdot);

        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_neonsdot", nk_euclideans_symmetric_i8_neonsdot);
        run_euclideans_symmetric<i4_k>(env, "euclideans_symmetric_i4_neonsdot", nk_euclideans_symmetric_i4_neonsdot);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_neonsdot", nk_euclideans_symmetric_u8_neonsdot);
        run_euclideans_symmetric<u4_k>(env, "euclideans_symmetric_u4_neonsdot", nk_euclideans_symmetric_u4_neonsdot);

        run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_neonsdot", nk_dots_pack_size_e3m2_neonsdot,
                                nk_dots_pack_e3m2_neonsdot, nk_dots_packed_e3m2_neonsdot);
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_neonsdot", nk_dots_pack_size_e2m3_neonsdot,
                                nk_dots_pack_e2m3_neonsdot, nk_dots_packed_e2m3_neonsdot);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_neonsdot", nk_dots_pack_size_e2m1_neonsdot,
                                nk_dots_pack_e2m1_neonsdot, nk_dots_packed_e2m1_neonsdot);
        run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_neonsdot", nk_dots_symmetric_e3m2_neonsdot);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_neonsdot", nk_dots_symmetric_e2m3_neonsdot);

        run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_neonsdot", nk_dots_pack_size_e3m2_neonsdot,
                                    nk_dots_pack_e3m2_neonsdot, nk_angulars_packed_e3m2_neonsdot);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_neonsdot", nk_dots_pack_size_e2m3_neonsdot,
                                    nk_dots_pack_e2m3_neonsdot, nk_angulars_packed_e2m3_neonsdot);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_neonsdot", nk_dots_pack_size_e2m1_neonsdot,
                                    nk_dots_pack_e2m1_neonsdot, nk_angulars_packed_e2m1_neonsdot);
        run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_neonsdot", nk_angulars_symmetric_e3m2_neonsdot);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_neonsdot", nk_angulars_symmetric_e2m3_neonsdot);

        run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_neonsdot", nk_dots_pack_size_e3m2_neonsdot,
                                      nk_dots_pack_e3m2_neonsdot, nk_euclideans_packed_e3m2_neonsdot);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_neonsdot", nk_dots_pack_size_e2m3_neonsdot,
                                      nk_dots_pack_e2m3_neonsdot, nk_euclideans_packed_e2m3_neonsdot);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_neonsdot", nk_dots_pack_size_e2m1_neonsdot,
                                      nk_dots_pack_e2m1_neonsdot, nk_euclideans_packed_e2m1_neonsdot);
        run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_neonsdot",
                                         nk_euclideans_symmetric_e3m2_neonsdot);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_neonsdot",
                                         nk_euclideans_symmetric_e2m3_neonsdot);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_neonsdot",
                                         nk_euclideans_symmetric_e2m1_neonsdot);
        run_dots_packed<nk_nvfp4_k>(
            env, "dots_packed_nvfp4_neonsdot", nk_dots_pack_size_nvfp4_neonsdot, nk_dots_pack_nvfp4_neonsdot,
            with_workspace(nk_dots_packed_nvfp4_neonsdot, nk_dots_packed_workspace_nvfp4_neonsdot));
        run_dots_symmetric<nk_nvfp4_k>(
            env, "dots_symmetric_nvfp4_neonsdot",
            with_workspace(nk_dots_symmetric_nvfp4_neonsdot, nk_dots_symmetric_workspace_nvfp4_neonsdot));
        run_angulars_packed<nk_nvfp4_k>(
            env, "angulars_packed_nvfp4_neonsdot", nk_dots_pack_size_nvfp4_neonsdot, nk_dots_pack_nvfp4_neonsdot,
            with_workspace(nk_angulars_packed_nvfp4_neonsdot, nk_angulars_packed_workspace_nvfp4_neonsdot));
        run_angulars_symmetric<nk_nvfp4_k>(
            env, "angulars_symmetric_nvfp4_neonsdot",
            with_workspace(nk_angulars_symmetric_nvfp4_neonsdot, nk_angulars_symmetric_workspace_nvfp4_neonsdot));
        run_euclideans_packed<nk_nvfp4_k>(
            env, "euclideans_packed_nvfp4_neonsdot", nk_dots_pack_size_nvfp4_neonsdot, nk_dots_pack_nvfp4_neonsdot,
            with_workspace(nk_euclideans_packed_nvfp4_neonsdot, nk_euclideans_packed_workspace_nvfp4_neonsdot));
        run_euclideans_symmetric<nk_nvfp4_k>(
            env, "euclideans_symmetric_nvfp4_neonsdot",
            with_workspace(nk_euclideans_symmetric_nvfp4_neonsdot, nk_euclideans_symmetric_workspace_nvfp4_neonsdot));
        run_dots_packed<nk_mxfp4_k>(
            env, "dots_packed_mxfp4_neonsdot", nk_dots_pack_size_mxfp4_neonsdot, nk_dots_pack_mxfp4_neonsdot,
            with_workspace(nk_dots_packed_mxfp4_neonsdot, nk_dots_packed_workspace_mxfp4_neonsdot));
        run_dots_symmetric<nk_mxfp4_k>(
            env, "dots_symmetric_mxfp4_neonsdot",
            with_workspace(nk_dots_symmetric_mxfp4_neonsdot, nk_dots_symmetric_workspace_mxfp4_neonsdot));
        run_angulars_packed<nk_mxfp4_k>(
            env, "angulars_packed_mxfp4_neonsdot", nk_dots_pack_size_mxfp4_neonsdot, nk_dots_pack_mxfp4_neonsdot,
            with_workspace(nk_angulars_packed_mxfp4_neonsdot, nk_angulars_packed_workspace_mxfp4_neonsdot));
        run_angulars_symmetric<nk_mxfp4_k>(
            env, "angulars_symmetric_mxfp4_neonsdot",
            with_workspace(nk_angulars_symmetric_mxfp4_neonsdot, nk_angulars_symmetric_workspace_mxfp4_neonsdot));
        run_euclideans_packed<nk_mxfp4_k>(
            env, "euclideans_packed_mxfp4_neonsdot", nk_dots_pack_size_mxfp4_neonsdot, nk_dots_pack_mxfp4_neonsdot,
            with_workspace(nk_euclideans_packed_mxfp4_neonsdot, nk_euclideans_packed_workspace_mxfp4_neonsdot));
        run_euclideans_symmetric<nk_mxfp4_k>(
            env, "euclideans_symmetric_mxfp4_neonsdot",
            with_workspace(nk_euclideans_symmetric_mxfp4_neonsdot, nk_euclideans_symmetric_workspace_mxfp4_neonsdot));
        run_dots_packed<nk_mxfp6e2m3_k>(
            env, "dots_packed_mxfp6e2m3_neonsdot", nk_dots_pack_size_mxfp6e2m3_neonsdot,
            nk_dots_pack_mxfp6e2m3_neonsdot,
            with_workspace(nk_dots_packed_mxfp6e2m3_neonsdot, nk_dots_packed_workspace_mxfp6e2m3_neonsdot));
        run_dots_symmetric<nk_mxfp6e2m3_k>(
            env, "dots_symmetric_mxfp6e2m3_neonsdot",
            with_workspace(nk_dots_symmetric_mxfp6e2m3_neonsdot, nk_dots_symmetric_workspace_mxfp6e2m3_neonsdot));
        run_angulars_packed<nk_mxfp6e2m3_k>(
            env, "angulars_packed_mxfp6e2m3_neonsdot", nk_dots_pack_size_mxfp6e2m3_neonsdot,
            nk_dots_pack_mxfp6e2m3_neonsdot,
            with_workspace(nk_angulars_packed_mxfp6e2m3_neonsdot, nk_angulars_packed_workspace_mxfp6e2m3_neonsdot));
        run_angulars_symmetric<nk_mxfp6e2m3_k>(env, "angulars_symmetric_mxfp6e2m3_neonsdot",
                                               with_workspace(nk_angulars_symmetric_mxfp6e2m3_neonsdot,
                                                              nk_angulars_symmetric_workspace_mxfp6e2m3_neonsdot));
        run_euclideans_packed<nk_mxfp6e2m3_k>(
            env, "euclideans_packed_mxfp6e2m3_neonsdot", nk_dots_pack_size_mxfp6e2m3_neonsdot,
            nk_dots_pack_mxfp6e2m3_neonsdot,
            with_workspace(nk_euclideans_packed_mxfp6e2m3_neonsdot, nk_euclideans_packed_workspace_mxfp6e2m3_neonsdot));
        run_euclideans_symmetric<nk_mxfp6e2m3_k>(env, "euclideans_symmetric_mxfp6e2m3_neonsdot",
                                                 with_workspace(nk_euclideans_symmetric_mxfp6e2m3_neonsdot,
                                                                nk_euclideans_symmetric_workspace_mxfp6e2m3_neonsdot));

        run_attention<i8_k>(env, "attention_packed_i8_neonsdot", nk_attention_pack_size_i8_neonsdot,
                            nk_attention_pack_i8_neonsdot, nk_attention_packed_i8_neonsdot);
    }
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_NEONFP8
    if (section(env, "Cross NEON FP8", nk_cap_neonfp8_k)) {
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_neonfp8", nk_dots_pack_size_e5m2_neonfp8,
                                nk_dots_pack_e5m2_neonfp8, nk_dots_packed_e5m2_neonfp8);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_neonfp8", nk_dots_pack_size_e4m3_neonfp8,
                                nk_dots_pack_e4m3_neonfp8, nk_dots_packed_e4m3_neonfp8);
        run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_neonfp8", nk_dots_pack_size_e3m2_neonfp8,
                                nk_dots_pack_e3m2_neonfp8, nk_dots_packed_e3m2_neonfp8);
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_neonfp8", nk_dots_pack_size_e2m3_neonfp8,
                                nk_dots_pack_e2m3_neonfp8, nk_dots_packed_e2m3_neonfp8);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_neonfp8", nk_dots_pack_size_e2m1_neonfp8,
                                nk_dots_pack_e2m1_neonfp8, nk_dots_packed_e2m1_neonfp8);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_neonfp8", nk_dots_symmetric_e5m2_neonfp8);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_neonfp8", nk_dots_symmetric_e4m3_neonfp8);
        run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_neonfp8", nk_dots_symmetric_e3m2_neonfp8);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_neonfp8", nk_dots_symmetric_e2m3_neonfp8);

        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_neonfp8", nk_dots_pack_size_e5m2_neonfp8,
                                    nk_dots_pack_e5m2_neonfp8, nk_angulars_packed_e5m2_neonfp8);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_neonfp8", nk_dots_pack_size_e4m3_neonfp8,
                                    nk_dots_pack_e4m3_neonfp8, nk_angulars_packed_e4m3_neonfp8);
        run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_neonfp8", nk_dots_pack_size_e3m2_neonfp8,
                                    nk_dots_pack_e3m2_neonfp8, nk_angulars_packed_e3m2_neonfp8);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_neonfp8", nk_dots_pack_size_e2m3_neonfp8,
                                    nk_dots_pack_e2m3_neonfp8, nk_angulars_packed_e2m3_neonfp8);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_neonfp8", nk_dots_pack_size_e2m1_neonfp8,
                                    nk_dots_pack_e2m1_neonfp8, nk_angulars_packed_e2m1_neonfp8);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_neonfp8", nk_angulars_symmetric_e5m2_neonfp8);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_neonfp8", nk_angulars_symmetric_e4m3_neonfp8);
        run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_neonfp8", nk_angulars_symmetric_e3m2_neonfp8);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_neonfp8", nk_angulars_symmetric_e2m3_neonfp8);

        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_neonfp8", nk_dots_pack_size_e5m2_neonfp8,
                                      nk_dots_pack_e5m2_neonfp8, nk_euclideans_packed_e5m2_neonfp8);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_neonfp8", nk_dots_pack_size_e4m3_neonfp8,
                                      nk_dots_pack_e4m3_neonfp8, nk_euclideans_packed_e4m3_neonfp8);
        run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_neonfp8", nk_dots_pack_size_e3m2_neonfp8,
                                      nk_dots_pack_e3m2_neonfp8, nk_euclideans_packed_e3m2_neonfp8);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_neonfp8", nk_dots_pack_size_e2m3_neonfp8,
                                      nk_dots_pack_e2m3_neonfp8, nk_euclideans_packed_e2m3_neonfp8);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_neonfp8", nk_dots_pack_size_e2m1_neonfp8,
                                      nk_dots_pack_e2m1_neonfp8, nk_euclideans_packed_e2m1_neonfp8);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_neonfp8",
                                         nk_euclideans_symmetric_e5m2_neonfp8);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_neonfp8",
                                         nk_euclideans_symmetric_e4m3_neonfp8);
        run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_neonfp8",
                                         nk_euclideans_symmetric_e3m2_neonfp8);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_neonfp8",
                                         nk_euclideans_symmetric_e2m3_neonfp8);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_neonfp8",
                                         nk_euclideans_symmetric_e2m1_neonfp8);
        run_dots_packed<nk_mxfp8e4m3_k>(
            env, "dots_packed_mxfp8e4m3_neonfp8", nk_dots_pack_size_mxfp8e4m3_neonfp8, nk_dots_pack_mxfp8e4m3_neonfp8,
            with_workspace(nk_dots_packed_mxfp8e4m3_neonfp8, nk_dots_packed_workspace_mxfp8e4m3_neonfp8));
        run_dots_symmetric<nk_mxfp8e4m3_k>(
            env, "dots_symmetric_mxfp8e4m3_neonfp8",
            with_workspace(nk_dots_symmetric_mxfp8e4m3_neonfp8, nk_dots_symmetric_workspace_mxfp8e4m3_neonfp8));
        run_dots_packed<nk_mxfp8e5m2_k>(
            env, "dots_packed_mxfp8e5m2_neonfp8", nk_dots_pack_size_mxfp8e5m2_neonfp8, nk_dots_pack_mxfp8e5m2_neonfp8,
            with_workspace(nk_dots_packed_mxfp8e5m2_neonfp8, nk_dots_packed_workspace_mxfp8e5m2_neonfp8));
        run_dots_symmetric<nk_mxfp8e5m2_k>(
            env, "dots_symmetric_mxfp8e5m2_neonfp8",
            with_workspace(nk_dots_symmetric_mxfp8e5m2_neonfp8, nk_dots_symmetric_workspace_mxfp8e5m2_neonfp8));
        run_dots_packed<nk_mxfp6e2m3_k>(
            env, "dots_packed_mxfp6e2m3_neonfp8", nk_dots_pack_size_mxfp6e2m3_neonfp8, nk_dots_pack_mxfp6e2m3_neonfp8,
            with_workspace(nk_dots_packed_mxfp6e2m3_neonfp8, nk_dots_packed_workspace_mxfp6e2m3_neonfp8));
        run_dots_symmetric<nk_mxfp6e2m3_k>(
            env, "dots_symmetric_mxfp6e2m3_neonfp8",
            with_workspace(nk_dots_symmetric_mxfp6e2m3_neonfp8, nk_dots_symmetric_workspace_mxfp6e2m3_neonfp8));
        run_dots_packed<nk_mxfp6e3m2_k>(
            env, "dots_packed_mxfp6e3m2_neonfp8", nk_dots_pack_size_mxfp6e3m2_neonfp8, nk_dots_pack_mxfp6e3m2_neonfp8,
            with_workspace(nk_dots_packed_mxfp6e3m2_neonfp8, nk_dots_packed_workspace_mxfp6e3m2_neonfp8));
        run_dots_symmetric<nk_mxfp6e3m2_k>(
            env, "dots_symmetric_mxfp6e3m2_neonfp8",
            with_workspace(nk_dots_symmetric_mxfp6e3m2_neonfp8, nk_dots_symmetric_workspace_mxfp6e3m2_neonfp8));
        run_angulars_packed<nk_mxfp8e4m3_k>(
            env, "angulars_packed_mxfp8e4m3_neonfp8", nk_dots_pack_size_mxfp8e4m3_neonfp8,
            nk_dots_pack_mxfp8e4m3_neonfp8,
            with_workspace(nk_angulars_packed_mxfp8e4m3_neonfp8, nk_angulars_packed_workspace_mxfp8e4m3_neonfp8));
        run_angulars_symmetric<nk_mxfp8e4m3_k>(
            env, "angulars_symmetric_mxfp8e4m3_neonfp8",
            with_workspace(nk_angulars_symmetric_mxfp8e4m3_neonfp8, nk_angulars_symmetric_workspace_mxfp8e4m3_neonfp8));
        run_euclideans_packed<nk_mxfp8e4m3_k>(
            env, "euclideans_packed_mxfp8e4m3_neonfp8", nk_dots_pack_size_mxfp8e4m3_neonfp8,
            nk_dots_pack_mxfp8e4m3_neonfp8,
            with_workspace(nk_euclideans_packed_mxfp8e4m3_neonfp8, nk_euclideans_packed_workspace_mxfp8e4m3_neonfp8));
        run_euclideans_symmetric<nk_mxfp8e4m3_k>(env, "euclideans_symmetric_mxfp8e4m3_neonfp8",
                                                 with_workspace(nk_euclideans_symmetric_mxfp8e4m3_neonfp8,
                                                                nk_euclideans_symmetric_workspace_mxfp8e4m3_neonfp8));
        run_angulars_packed<nk_mxfp8e5m2_k>(
            env, "angulars_packed_mxfp8e5m2_neonfp8", nk_dots_pack_size_mxfp8e5m2_neonfp8,
            nk_dots_pack_mxfp8e5m2_neonfp8,
            with_workspace(nk_angulars_packed_mxfp8e5m2_neonfp8, nk_angulars_packed_workspace_mxfp8e5m2_neonfp8));
        run_angulars_symmetric<nk_mxfp8e5m2_k>(
            env, "angulars_symmetric_mxfp8e5m2_neonfp8",
            with_workspace(nk_angulars_symmetric_mxfp8e5m2_neonfp8, nk_angulars_symmetric_workspace_mxfp8e5m2_neonfp8));
        run_euclideans_packed<nk_mxfp8e5m2_k>(
            env, "euclideans_packed_mxfp8e5m2_neonfp8", nk_dots_pack_size_mxfp8e5m2_neonfp8,
            nk_dots_pack_mxfp8e5m2_neonfp8,
            with_workspace(nk_euclideans_packed_mxfp8e5m2_neonfp8, nk_euclideans_packed_workspace_mxfp8e5m2_neonfp8));
        run_euclideans_symmetric<nk_mxfp8e5m2_k>(env, "euclideans_symmetric_mxfp8e5m2_neonfp8",
                                                 with_workspace(nk_euclideans_symmetric_mxfp8e5m2_neonfp8,
                                                                nk_euclideans_symmetric_workspace_mxfp8e5m2_neonfp8));
        run_angulars_packed<nk_mxfp6e2m3_k>(
            env, "angulars_packed_mxfp6e2m3_neonfp8", nk_dots_pack_size_mxfp6e2m3_neonfp8,
            nk_dots_pack_mxfp6e2m3_neonfp8,
            with_workspace(nk_angulars_packed_mxfp6e2m3_neonfp8, nk_angulars_packed_workspace_mxfp6e2m3_neonfp8));
        run_angulars_symmetric<nk_mxfp6e2m3_k>(
            env, "angulars_symmetric_mxfp6e2m3_neonfp8",
            with_workspace(nk_angulars_symmetric_mxfp6e2m3_neonfp8, nk_angulars_symmetric_workspace_mxfp6e2m3_neonfp8));
        run_euclideans_packed<nk_mxfp6e2m3_k>(
            env, "euclideans_packed_mxfp6e2m3_neonfp8", nk_dots_pack_size_mxfp6e2m3_neonfp8,
            nk_dots_pack_mxfp6e2m3_neonfp8,
            with_workspace(nk_euclideans_packed_mxfp6e2m3_neonfp8, nk_euclideans_packed_workspace_mxfp6e2m3_neonfp8));
        run_euclideans_symmetric<nk_mxfp6e2m3_k>(env, "euclideans_symmetric_mxfp6e2m3_neonfp8",
                                                 with_workspace(nk_euclideans_symmetric_mxfp6e2m3_neonfp8,
                                                                nk_euclideans_symmetric_workspace_mxfp6e2m3_neonfp8));
        run_angulars_packed<nk_mxfp6e3m2_k>(
            env, "angulars_packed_mxfp6e3m2_neonfp8", nk_dots_pack_size_mxfp6e3m2_neonfp8,
            nk_dots_pack_mxfp6e3m2_neonfp8,
            with_workspace(nk_angulars_packed_mxfp6e3m2_neonfp8, nk_angulars_packed_workspace_mxfp6e3m2_neonfp8));
        run_angulars_symmetric<nk_mxfp6e3m2_k>(
            env, "angulars_symmetric_mxfp6e3m2_neonfp8",
            with_workspace(nk_angulars_symmetric_mxfp6e3m2_neonfp8, nk_angulars_symmetric_workspace_mxfp6e3m2_neonfp8));
        run_euclideans_packed<nk_mxfp6e3m2_k>(
            env, "euclideans_packed_mxfp6e3m2_neonfp8", nk_dots_pack_size_mxfp6e3m2_neonfp8,
            nk_dots_pack_mxfp6e3m2_neonfp8,
            with_workspace(nk_euclideans_packed_mxfp6e3m2_neonfp8, nk_euclideans_packed_workspace_mxfp6e3m2_neonfp8));
        run_euclideans_symmetric<nk_mxfp6e3m2_k>(env, "euclideans_symmetric_mxfp6e3m2_neonfp8",
                                                 with_workspace(nk_euclideans_symmetric_mxfp6e3m2_neonfp8,
                                                                nk_euclideans_symmetric_workspace_mxfp6e3m2_neonfp8));
    }
#endif // NUMKONG_TARGET_NEONFP8

#if NUMKONG_TARGET_SME
    if (section(env, "Cross SME", nk_cap_sme_k)) {
        run_attention<bf16_k>(env, "attention_packed_bf16_sme", nk_attention_pack_size_bf16_sme,
                              nk_attention_pack_bf16_sme, nk_attention_packed_bf16_sme);
        run_attention<f16_k>(env, "attention_packed_f16_sme", nk_attention_pack_size_f16_sme, nk_attention_pack_f16_sme,
                             nk_attention_packed_f16_sme);
        run_attention<e4m3_k>(env, "attention_packed_e4m3_sme", nk_attention_pack_size_e4m3_sme,
                              nk_attention_pack_e4m3_sme, nk_attention_packed_e4m3_sme);
        run_attention<i8_k>(env, "attention_packed_i8_sme", nk_attention_pack_size_i8_sme, nk_attention_pack_i8_sme,
                            nk_attention_packed_i8_sme);
        run_attention<nk_nvfp4_k>(env, "attention_packed_nvfp4_sme", nk_attention_pack_size_nvfp4_sme,
                                  nk_attention_pack_nvfp4_sme, nk_attention_packed_nvfp4_sme);
        run_attention<nk_mxfp4_k>(env, "attention_packed_mxfp4_sme", nk_attention_pack_size_mxfp4_sme,
                                  nk_attention_pack_mxfp4_sme, nk_attention_packed_mxfp4_sme);
        run_attention<nk_mxfp6e2m3_k>(env, "attention_packed_mxfp6e2m3_sme", nk_attention_pack_size_mxfp6e2m3_sme,
                                      nk_attention_pack_mxfp6e2m3_sme, nk_attention_packed_mxfp6e2m3_sme);
        run_attention<nk_mxfp6e3m2_k>(env, "attention_packed_mxfp6e3m2_sme", nk_attention_pack_size_mxfp6e3m2_sme,
                                      nk_attention_pack_mxfp6e3m2_sme, nk_attention_packed_mxfp6e3m2_sme);
        run_attention<nk_mxfp8e4m3_k>(env, "attention_packed_mxfp8e4m3_sme", nk_attention_pack_size_mxfp8e4m3_sme,
                                      nk_attention_pack_mxfp8e4m3_sme, nk_attention_packed_mxfp8e4m3_sme);
        run_attention<nk_mxfp8e5m2_k>(env, "attention_packed_mxfp8e5m2_sme", nk_attention_pack_size_mxfp8e5m2_sme,
                                      nk_attention_pack_mxfp8e5m2_sme, nk_attention_packed_mxfp8e5m2_sme);

        run_dots_packed<bf16_k>(env, "dots_packed_bf16_sme", nk_dots_pack_size_bf16_sme, nk_dots_pack_bf16_sme,
                                nk_dots_packed_bf16_sme);
        run_dots_packed<f16_k>(env, "dots_packed_f16_sme", nk_dots_pack_size_f16_sme, nk_dots_pack_f16_sme,
                               nk_dots_packed_f16_sme);
        run_dots_packed<e5m2_k>(env, "dots_packed_e5m2_sme", nk_dots_pack_size_e5m2_sme, nk_dots_pack_e5m2_sme,
                                nk_dots_packed_e5m2_sme);
        run_dots_packed<e4m3_k>(env, "dots_packed_e4m3_sme", nk_dots_pack_size_e4m3_sme, nk_dots_pack_e4m3_sme,
                                nk_dots_packed_e4m3_sme);
        run_dots_packed<e3m2_k>(env, "dots_packed_e3m2_sme", nk_dots_pack_size_e3m2_sme, nk_dots_pack_e3m2_sme,
                                nk_dots_packed_e3m2_sme);
        run_dots_packed<e2m3_k>(env, "dots_packed_e2m3_sme", nk_dots_pack_size_e2m3_sme, nk_dots_pack_e2m3_sme,
                                nk_dots_packed_e2m3_sme);
        run_dots_packed<e2m1_k>(env, "dots_packed_e2m1_sme", nk_dots_pack_size_e2m1_sme, nk_dots_pack_e2m1_sme,
                                nk_dots_packed_e2m1_sme);
        run_dots_packed<i8_k>(env, "dots_packed_i8_sme", nk_dots_pack_size_i8_sme, nk_dots_pack_i8_sme,
                              nk_dots_packed_i8_sme);
        run_dots_packed<i4_k>(env, "dots_packed_i4_sme", nk_dots_pack_size_i4_sme, nk_dots_pack_i4_sme,
                              nk_dots_packed_i4_sme);
        run_dots_packed<u8_k>(env, "dots_packed_u8_sme", nk_dots_pack_size_u8_sme, nk_dots_pack_u8_sme,
                              nk_dots_packed_u8_sme);
        run_dots_packed<u4_k>(env, "dots_packed_u4_sme", nk_dots_pack_size_u4_sme, nk_dots_pack_u4_sme,
                              nk_dots_packed_u4_sme);

        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_sme", nk_dots_symmetric_bf16_sme);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_sme", nk_dots_symmetric_f16_sme);
        run_dots_symmetric<e5m2_k>(env, "dots_symmetric_e5m2_sme", nk_dots_symmetric_e5m2_sme);
        run_dots_symmetric<e4m3_k>(env, "dots_symmetric_e4m3_sme", nk_dots_symmetric_e4m3_sme);
        run_dots_symmetric<e3m2_k>(env, "dots_symmetric_e3m2_sme", nk_dots_symmetric_e3m2_sme);
        run_dots_symmetric<e2m3_k>(env, "dots_symmetric_e2m3_sme", nk_dots_symmetric_e2m3_sme);
        run_dots_symmetric<e2m1_k>(env, "dots_symmetric_e2m1_sme", nk_dots_symmetric_e2m1_sme);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_sme", nk_dots_symmetric_i8_sme);
        run_dots_symmetric<i4_k>(env, "dots_symmetric_i4_sme", nk_dots_symmetric_i4_sme);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_sme", nk_dots_symmetric_u8_sme);
        run_dots_symmetric<u4_k>(env, "dots_symmetric_u4_sme", nk_dots_symmetric_u4_sme);

        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_sme", nk_dots_pack_size_bf16_sme, nk_dots_pack_bf16_sme,
                                    nk_angulars_packed_bf16_sme);
        run_angulars_packed<f16_k>(env, "angulars_packed_f16_sme", nk_dots_pack_size_f16_sme, nk_dots_pack_f16_sme,
                                   nk_angulars_packed_f16_sme);
        run_angulars_packed<e5m2_k>(env, "angulars_packed_e5m2_sme", nk_dots_pack_size_e5m2_sme, nk_dots_pack_e5m2_sme,
                                    nk_angulars_packed_e5m2_sme);
        run_angulars_packed<e4m3_k>(env, "angulars_packed_e4m3_sme", nk_dots_pack_size_e4m3_sme, nk_dots_pack_e4m3_sme,
                                    nk_angulars_packed_e4m3_sme);
        run_angulars_packed<e3m2_k>(env, "angulars_packed_e3m2_sme", nk_dots_pack_size_e3m2_sme, nk_dots_pack_e3m2_sme,
                                    nk_angulars_packed_e3m2_sme);
        run_angulars_packed<e2m3_k>(env, "angulars_packed_e2m3_sme", nk_dots_pack_size_e2m3_sme, nk_dots_pack_e2m3_sme,
                                    nk_angulars_packed_e2m3_sme);
        run_angulars_packed<e2m1_k>(env, "angulars_packed_e2m1_sme", nk_dots_pack_size_e2m1_sme, nk_dots_pack_e2m1_sme,
                                    nk_angulars_packed_e2m1_sme);
        run_angulars_packed<i8_k>(env, "angulars_packed_i8_sme", nk_dots_pack_size_i8_sme, nk_dots_pack_i8_sme,
                                  nk_angulars_packed_i8_sme);
        run_angulars_packed<i4_k>(env, "angulars_packed_i4_sme", nk_dots_pack_size_i4_sme, nk_dots_pack_i4_sme,
                                  nk_angulars_packed_i4_sme);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_sme", nk_dots_pack_size_u8_sme, nk_dots_pack_u8_sme,
                                  nk_angulars_packed_u8_sme);
        run_angulars_packed<u4_k>(env, "angulars_packed_u4_sme", nk_dots_pack_size_u4_sme, nk_dots_pack_u4_sme,
                                  nk_angulars_packed_u4_sme);

        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_sme", nk_angulars_symmetric_bf16_sme);
        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_sme", nk_angulars_symmetric_f16_sme);
        run_angulars_symmetric<e5m2_k>(env, "angulars_symmetric_e5m2_sme", nk_angulars_symmetric_e5m2_sme);
        run_angulars_symmetric<e4m3_k>(env, "angulars_symmetric_e4m3_sme", nk_angulars_symmetric_e4m3_sme);
        run_angulars_symmetric<e3m2_k>(env, "angulars_symmetric_e3m2_sme", nk_angulars_symmetric_e3m2_sme);
        run_angulars_symmetric<e2m3_k>(env, "angulars_symmetric_e2m3_sme", nk_angulars_symmetric_e2m3_sme);
        run_angulars_symmetric<e2m1_k>(env, "angulars_symmetric_e2m1_sme", nk_angulars_symmetric_e2m1_sme);
        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_sme", nk_angulars_symmetric_i8_sme);
        run_angulars_symmetric<i4_k>(env, "angulars_symmetric_i4_sme", nk_angulars_symmetric_i4_sme);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_sme", nk_angulars_symmetric_u8_sme);
        run_angulars_symmetric<u4_k>(env, "angulars_symmetric_u4_sme", nk_angulars_symmetric_u4_sme);

        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_sme", nk_dots_pack_size_bf16_sme,
                                      nk_dots_pack_bf16_sme, nk_euclideans_packed_bf16_sme);
        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_sme", nk_dots_pack_size_f16_sme, nk_dots_pack_f16_sme,
                                     nk_euclideans_packed_f16_sme);
        run_euclideans_packed<e5m2_k>(env, "euclideans_packed_e5m2_sme", nk_dots_pack_size_e5m2_sme,
                                      nk_dots_pack_e5m2_sme, nk_euclideans_packed_e5m2_sme);
        run_euclideans_packed<e4m3_k>(env, "euclideans_packed_e4m3_sme", nk_dots_pack_size_e4m3_sme,
                                      nk_dots_pack_e4m3_sme, nk_euclideans_packed_e4m3_sme);
        run_euclideans_packed<e3m2_k>(env, "euclideans_packed_e3m2_sme", nk_dots_pack_size_e3m2_sme,
                                      nk_dots_pack_e3m2_sme, nk_euclideans_packed_e3m2_sme);
        run_euclideans_packed<e2m3_k>(env, "euclideans_packed_e2m3_sme", nk_dots_pack_size_e2m3_sme,
                                      nk_dots_pack_e2m3_sme, nk_euclideans_packed_e2m3_sme);
        run_euclideans_packed<e2m1_k>(env, "euclideans_packed_e2m1_sme", nk_dots_pack_size_e2m1_sme,
                                      nk_dots_pack_e2m1_sme, nk_euclideans_packed_e2m1_sme);
        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_sme", nk_dots_pack_size_i8_sme, nk_dots_pack_i8_sme,
                                    nk_euclideans_packed_i8_sme);
        run_euclideans_packed<i4_k>(env, "euclideans_packed_i4_sme", nk_dots_pack_size_i4_sme, nk_dots_pack_i4_sme,
                                    nk_euclideans_packed_i4_sme);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_sme", nk_dots_pack_size_u8_sme, nk_dots_pack_u8_sme,
                                    nk_euclideans_packed_u8_sme);
        run_euclideans_packed<u4_k>(env, "euclideans_packed_u4_sme", nk_dots_pack_size_u4_sme, nk_dots_pack_u4_sme,
                                    nk_euclideans_packed_u4_sme);

        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_sme", nk_euclideans_symmetric_bf16_sme);
        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_sme", nk_euclideans_symmetric_f16_sme);
        run_euclideans_symmetric<e5m2_k>(env, "euclideans_symmetric_e5m2_sme", nk_euclideans_symmetric_e5m2_sme);
        run_euclideans_symmetric<e4m3_k>(env, "euclideans_symmetric_e4m3_sme", nk_euclideans_symmetric_e4m3_sme);
        run_euclideans_symmetric<e3m2_k>(env, "euclideans_symmetric_e3m2_sme", nk_euclideans_symmetric_e3m2_sme);
        run_euclideans_symmetric<e2m3_k>(env, "euclideans_symmetric_e2m3_sme", nk_euclideans_symmetric_e2m3_sme);
        run_euclideans_symmetric<e2m1_k>(env, "euclideans_symmetric_e2m1_sme", nk_euclideans_symmetric_e2m1_sme);
        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_sme", nk_euclideans_symmetric_i8_sme);
        run_euclideans_symmetric<i4_k>(env, "euclideans_symmetric_i4_sme", nk_euclideans_symmetric_i4_sme);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_sme", nk_euclideans_symmetric_u8_sme);
        run_euclideans_symmetric<u4_k>(env, "euclideans_symmetric_u4_sme", nk_euclideans_symmetric_u4_sme);
        run_dots_packed<nk_nvfp4_k>(env, "dots_packed_nvfp4_sme", nk_dots_pack_size_nvfp4_sme, nk_dots_pack_nvfp4_sme,
                                    with_workspace(nk_dots_packed_nvfp4_sme, nk_dots_packed_workspace_nvfp4_sme));
        run_dots_symmetric<nk_nvfp4_k>(env, "dots_symmetric_nvfp4_sme", nk_dots_symmetric_nvfp4_sme);
        run_angulars_packed<nk_nvfp4_k>(
            env, "angulars_packed_nvfp4_sme", nk_dots_pack_size_nvfp4_sme, nk_dots_pack_nvfp4_sme,
            with_workspace(nk_angulars_packed_nvfp4_sme, nk_angulars_packed_workspace_nvfp4_sme));
        run_angulars_symmetric<nk_nvfp4_k>(env, "angulars_symmetric_nvfp4_sme", nk_angulars_symmetric_nvfp4_sme);
        run_euclideans_packed<nk_nvfp4_k>(
            env, "euclideans_packed_nvfp4_sme", nk_dots_pack_size_nvfp4_sme, nk_dots_pack_nvfp4_sme,
            with_workspace(nk_euclideans_packed_nvfp4_sme, nk_euclideans_packed_workspace_nvfp4_sme));
        run_euclideans_symmetric<nk_nvfp4_k>(env, "euclideans_symmetric_nvfp4_sme", nk_euclideans_symmetric_nvfp4_sme);
        run_dots_packed<nk_mxfp4_k>(env, "dots_packed_mxfp4_sme", nk_dots_pack_size_mxfp4_sme, nk_dots_pack_mxfp4_sme,
                                    nk_dots_packed_mxfp4_sme);
        run_dots_symmetric<nk_mxfp4_k>(env, "dots_symmetric_mxfp4_sme", nk_dots_symmetric_mxfp4_sme);
        run_angulars_packed<nk_mxfp4_k>(env, "angulars_packed_mxfp4_sme", nk_dots_pack_size_mxfp4_sme,
                                        nk_dots_pack_mxfp4_sme, nk_angulars_packed_mxfp4_sme);
        run_angulars_symmetric<nk_mxfp4_k>(env, "angulars_symmetric_mxfp4_sme", nk_angulars_symmetric_mxfp4_sme);
        run_euclideans_packed<nk_mxfp4_k>(env, "euclideans_packed_mxfp4_sme", nk_dots_pack_size_mxfp4_sme,
                                          nk_dots_pack_mxfp4_sme, nk_euclideans_packed_mxfp4_sme);
        run_euclideans_symmetric<nk_mxfp4_k>(env, "euclideans_symmetric_mxfp4_sme", nk_euclideans_symmetric_mxfp4_sme);
        run_dots_packed<nk_mxfp6e2m3_k>(env, "dots_packed_mxfp6e2m3_sme", nk_dots_pack_size_mxfp6e2m3_sme,
                                        nk_dots_pack_mxfp6e2m3_sme, nk_dots_packed_mxfp6e2m3_sme);
        run_dots_symmetric<nk_mxfp6e2m3_k>(env, "dots_symmetric_mxfp6e2m3_sme", nk_dots_symmetric_mxfp6e2m3_sme);
        run_angulars_packed<nk_mxfp6e2m3_k>(env, "angulars_packed_mxfp6e2m3_sme", nk_dots_pack_size_mxfp6e2m3_sme,
                                            nk_dots_pack_mxfp6e2m3_sme, nk_angulars_packed_mxfp6e2m3_sme);
        run_angulars_symmetric<nk_mxfp6e2m3_k>(env, "angulars_symmetric_mxfp6e2m3_sme",
                                               nk_angulars_symmetric_mxfp6e2m3_sme);
        run_euclideans_packed<nk_mxfp6e2m3_k>(env, "euclideans_packed_mxfp6e2m3_sme", nk_dots_pack_size_mxfp6e2m3_sme,
                                              nk_dots_pack_mxfp6e2m3_sme, nk_euclideans_packed_mxfp6e2m3_sme);
        run_euclideans_symmetric<nk_mxfp6e2m3_k>(env, "euclideans_symmetric_mxfp6e2m3_sme",
                                                 nk_euclideans_symmetric_mxfp6e2m3_sme);
        run_dots_packed<nk_mxfp6e3m2_k>(env, "dots_packed_mxfp6e3m2_sme", nk_dots_pack_size_mxfp6e3m2_sme,
                                        nk_dots_pack_mxfp6e3m2_sme, nk_dots_packed_mxfp6e3m2_sme);
        run_dots_symmetric<nk_mxfp6e3m2_k>(env, "dots_symmetric_mxfp6e3m2_sme", nk_dots_symmetric_mxfp6e3m2_sme);
        run_angulars_packed<nk_mxfp6e3m2_k>(env, "angulars_packed_mxfp6e3m2_sme", nk_dots_pack_size_mxfp6e3m2_sme,
                                            nk_dots_pack_mxfp6e3m2_sme, nk_angulars_packed_mxfp6e3m2_sme);
        run_angulars_symmetric<nk_mxfp6e3m2_k>(env, "angulars_symmetric_mxfp6e3m2_sme",
                                               nk_angulars_symmetric_mxfp6e3m2_sme);
        run_euclideans_packed<nk_mxfp6e3m2_k>(env, "euclideans_packed_mxfp6e3m2_sme", nk_dots_pack_size_mxfp6e3m2_sme,
                                              nk_dots_pack_mxfp6e3m2_sme, nk_euclideans_packed_mxfp6e3m2_sme);
        run_euclideans_symmetric<nk_mxfp6e3m2_k>(env, "euclideans_symmetric_mxfp6e3m2_sme",
                                                 nk_euclideans_symmetric_mxfp6e3m2_sme);
        run_dots_packed<nk_mxfp8e4m3_k>(env, "dots_packed_mxfp8e4m3_sme", nk_dots_pack_size_mxfp8e4m3_sme,
                                        nk_dots_pack_mxfp8e4m3_sme, nk_dots_packed_mxfp8e4m3_sme);
        run_dots_symmetric<nk_mxfp8e4m3_k>(env, "dots_symmetric_mxfp8e4m3_sme", nk_dots_symmetric_mxfp8e4m3_sme);
        run_angulars_packed<nk_mxfp8e4m3_k>(env, "angulars_packed_mxfp8e4m3_sme", nk_dots_pack_size_mxfp8e4m3_sme,
                                            nk_dots_pack_mxfp8e4m3_sme, nk_angulars_packed_mxfp8e4m3_sme);
        run_angulars_symmetric<nk_mxfp8e4m3_k>(env, "angulars_symmetric_mxfp8e4m3_sme",
                                               nk_angulars_symmetric_mxfp8e4m3_sme);
        run_euclideans_packed<nk_mxfp8e4m3_k>(env, "euclideans_packed_mxfp8e4m3_sme", nk_dots_pack_size_mxfp8e4m3_sme,
                                              nk_dots_pack_mxfp8e4m3_sme, nk_euclideans_packed_mxfp8e4m3_sme);
        run_euclideans_symmetric<nk_mxfp8e4m3_k>(env, "euclideans_symmetric_mxfp8e4m3_sme",
                                                 nk_euclideans_symmetric_mxfp8e4m3_sme);
        run_dots_packed<nk_mxfp8e5m2_k>(env, "dots_packed_mxfp8e5m2_sme", nk_dots_pack_size_mxfp8e5m2_sme,
                                        nk_dots_pack_mxfp8e5m2_sme, nk_dots_packed_mxfp8e5m2_sme);
        run_dots_symmetric<nk_mxfp8e5m2_k>(env, "dots_symmetric_mxfp8e5m2_sme", nk_dots_symmetric_mxfp8e5m2_sme);
        run_angulars_packed<nk_mxfp8e5m2_k>(env, "angulars_packed_mxfp8e5m2_sme", nk_dots_pack_size_mxfp8e5m2_sme,
                                            nk_dots_pack_mxfp8e5m2_sme, nk_angulars_packed_mxfp8e5m2_sme);
        run_angulars_symmetric<nk_mxfp8e5m2_k>(env, "angulars_symmetric_mxfp8e5m2_sme",
                                               nk_angulars_symmetric_mxfp8e5m2_sme);
        run_euclideans_packed<nk_mxfp8e5m2_k>(env, "euclideans_packed_mxfp8e5m2_sme", nk_dots_pack_size_mxfp8e5m2_sme,
                                              nk_dots_pack_mxfp8e5m2_sme, nk_euclideans_packed_mxfp8e5m2_sme);
        run_euclideans_symmetric<nk_mxfp8e5m2_k>(env, "euclideans_symmetric_mxfp8e5m2_sme",
                                                 nk_euclideans_symmetric_mxfp8e5m2_sme);
    }
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_SMEBI32
    if (section(env, "Cross SME BI32", nk_cap_smebi32_k)) {
        run_dots_packed<u1_k>(env, "dots_packed_u1_smebi32", nk_dots_pack_size_u1_smebi32, nk_dots_pack_u1_smebi32,
                              nk_dots_packed_u1_smebi32);
        run_dots_symmetric<u1_k>(env, "dots_symmetric_u1_smebi32", nk_dots_symmetric_u1_smebi32);

        run_hammings_packed<u1_k>(env, "hammings_packed_u1_smebi32", nk_dots_pack_size_u1_smebi32,
                                  nk_dots_pack_u1_smebi32, nk_hammings_packed_u1_smebi32);
        run_hammings_symmetric<u1_k>(env, "hammings_symmetric_u1_smebi32", nk_hammings_symmetric_u1_smebi32);

        run_jaccards_packed<u1_k>(env, "jaccards_packed_u1_smebi32", nk_dots_pack_size_u1_smebi32,
                                  nk_dots_pack_u1_smebi32, nk_jaccards_packed_u1_smebi32);
        run_jaccards_symmetric<u1_k>(env, "jaccards_symmetric_u1_smebi32", nk_jaccards_symmetric_u1_smebi32);
    }
#endif // NUMKONG_TARGET_SMEBI32

#if NUMKONG_TARGET_SMEF64
    if (section(env, "Cross SME F64", nk_cap_smef64_k)) {
        run_dots_packed<f64_k>(env, "dots_packed_f64_smef64", nk_dots_pack_size_f64_smef64, nk_dots_pack_f64_smef64,
                               nk_dots_packed_f64_smef64);
        run_dots_packed<f32_k>(env, "dots_packed_f32_smef64", nk_dots_pack_size_f32_smef64, nk_dots_pack_f32_smef64,
                               nk_dots_packed_f32_smef64);

        run_dots_symmetric<f64_k>(env, "dots_symmetric_f64_smef64", nk_dots_symmetric_f64_smef64);
        run_dots_symmetric<f32_k>(env, "dots_symmetric_f32_smef64", nk_dots_symmetric_f32_smef64);

        run_angulars_packed<f64_k>(env, "angulars_packed_f64_smef64", nk_dots_pack_size_f64_smef64,
                                   nk_dots_pack_f64_smef64, nk_angulars_packed_f64_smef64);
        run_angulars_packed<f32_k>(env, "angulars_packed_f32_smef64", nk_dots_pack_size_f32_smef64,
                                   nk_dots_pack_f32_smef64, nk_angulars_packed_f32_smef64);

        run_angulars_symmetric<f64_k>(env, "angulars_symmetric_f64_smef64", nk_angulars_symmetric_f64_smef64);
        run_angulars_symmetric<f32_k>(env, "angulars_symmetric_f32_smef64", nk_angulars_symmetric_f32_smef64);

        run_euclideans_packed<f64_k>(env, "euclideans_packed_f64_smef64", nk_dots_pack_size_f64_smef64,
                                     nk_dots_pack_f64_smef64, nk_euclideans_packed_f64_smef64);
        run_euclideans_packed<f32_k>(env, "euclideans_packed_f32_smef64", nk_dots_pack_size_f32_smef64,
                                     nk_dots_pack_f32_smef64, nk_euclideans_packed_f32_smef64);

        run_euclideans_symmetric<f64_k>(env, "euclideans_symmetric_f64_smef64", nk_euclideans_symmetric_f64_smef64);
        run_euclideans_symmetric<f32_k>(env, "euclideans_symmetric_f32_smef64", nk_euclideans_symmetric_f32_smef64);
    }
#endif // NUMKONG_TARGET_SMEF64
}

} // namespace ashvardanian::numkong::bench
