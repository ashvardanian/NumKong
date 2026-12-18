/**
 *  @file bench/cross_loongarch64.cpp
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief Batch operation benchmarks, LoongArch ISA family, LASX 256-bit.
 *
 *  Covers LoongSON Advanced SIMD Extension, LASX.
 */

#include "numkong/dot.h"      // `nk_cap_loongsonasx_k`
#include "numkong/dots.h"     // `nk_dots_pack_size_f32_loongsonasx`
#include "numkong/sets.h"     // `nk_hammings_packed_u1_loongsonasx`
#include "numkong/spatials.h" // `nk_angulars_packed_f32_loongsonasx`

#include "cross.hpp" // `run_dots_packed`

namespace ashvardanian::numkong::bench {

void bench_cross_loongarch64(bench_settings_t const &env) {
    constexpr nk_dtype_t f64_k = nk_f64_k;
    constexpr nk_dtype_t f32_k = nk_f32_k;
    constexpr nk_dtype_t bf16_k = nk_bf16_k;
    constexpr nk_dtype_t f16_k = nk_f16_k;
    constexpr nk_dtype_t i8_k = nk_i8_k;
    constexpr nk_dtype_t u8_k = nk_u8_k;
    constexpr nk_dtype_t u1_k = nk_u1_k;

#if NUMKONG_TARGET_LOONGSONASX
    if (section(env, "Cross LoongArch LASX", nk_cap_loongsonasx_k)) {

        // Dots: packed
        run_dots_packed<f64_k>(env, "dots_packed_f64_loongsonasx", nk_dots_pack_size_f64_loongsonasx,
                               nk_dots_pack_f64_loongsonasx, nk_dots_packed_f64_loongsonasx);
        run_dots_packed<f32_k>(env, "dots_packed_f32_loongsonasx", nk_dots_pack_size_f32_loongsonasx,
                               nk_dots_pack_f32_loongsonasx, nk_dots_packed_f32_loongsonasx);
        run_dots_packed<bf16_k>(env, "dots_packed_bf16_loongsonasx", nk_dots_pack_size_bf16_loongsonasx,
                                nk_dots_pack_bf16_loongsonasx, nk_dots_packed_bf16_loongsonasx);
        run_dots_packed<f16_k>(env, "dots_packed_f16_loongsonasx", nk_dots_pack_size_f16_loongsonasx,
                               nk_dots_pack_f16_loongsonasx, nk_dots_packed_f16_loongsonasx);
        run_dots_packed<i8_k>(env, "dots_packed_i8_loongsonasx", nk_dots_pack_size_i8_loongsonasx,
                              nk_dots_pack_i8_loongsonasx, nk_dots_packed_i8_loongsonasx);
        run_dots_packed<u8_k>(env, "dots_packed_u8_loongsonasx", nk_dots_pack_size_u8_loongsonasx,
                              nk_dots_pack_u8_loongsonasx, nk_dots_packed_u8_loongsonasx);
        run_dots_packed<u1_k>(env, "dots_packed_u1_loongsonasx", nk_dots_pack_size_u1_loongsonasx,
                              nk_dots_pack_u1_loongsonasx, nk_dots_packed_u1_loongsonasx);

        // Dots: symmetric
        run_dots_symmetric<f64_k>(env, "dots_symmetric_f64_loongsonasx", nk_dots_symmetric_f64_loongsonasx);
        run_dots_symmetric<f32_k>(env, "dots_symmetric_f32_loongsonasx", nk_dots_symmetric_f32_loongsonasx);
        run_dots_symmetric<bf16_k>(env, "dots_symmetric_bf16_loongsonasx", nk_dots_symmetric_bf16_loongsonasx);
        run_dots_symmetric<f16_k>(env, "dots_symmetric_f16_loongsonasx", nk_dots_symmetric_f16_loongsonasx);
        run_dots_symmetric<i8_k>(env, "dots_symmetric_i8_loongsonasx", nk_dots_symmetric_i8_loongsonasx);
        run_dots_symmetric<u8_k>(env, "dots_symmetric_u8_loongsonasx", nk_dots_symmetric_u8_loongsonasx);
        run_dots_symmetric<u1_k>(env, "dots_symmetric_u1_loongsonasx", nk_dots_symmetric_u1_loongsonasx);

        // Angulars: packed
        run_angulars_packed<f64_k>(env, "angulars_packed_f64_loongsonasx", nk_dots_pack_size_f64_loongsonasx,
                                   nk_dots_pack_f64_loongsonasx, nk_angulars_packed_f64_loongsonasx);
        run_angulars_packed<f32_k>(env, "angulars_packed_f32_loongsonasx", nk_dots_pack_size_f32_loongsonasx,
                                   nk_dots_pack_f32_loongsonasx, nk_angulars_packed_f32_loongsonasx);
        run_angulars_packed<bf16_k>(env, "angulars_packed_bf16_loongsonasx", nk_dots_pack_size_bf16_loongsonasx,
                                    nk_dots_pack_bf16_loongsonasx, nk_angulars_packed_bf16_loongsonasx);
        run_angulars_packed<f16_k>(env, "angulars_packed_f16_loongsonasx", nk_dots_pack_size_f16_loongsonasx,
                                   nk_dots_pack_f16_loongsonasx, nk_angulars_packed_f16_loongsonasx);
        run_angulars_packed<i8_k>(env, "angulars_packed_i8_loongsonasx", nk_dots_pack_size_i8_loongsonasx,
                                  nk_dots_pack_i8_loongsonasx, nk_angulars_packed_i8_loongsonasx);
        run_angulars_packed<u8_k>(env, "angulars_packed_u8_loongsonasx", nk_dots_pack_size_u8_loongsonasx,
                                  nk_dots_pack_u8_loongsonasx, nk_angulars_packed_u8_loongsonasx);

        // Angulars: symmetric
        run_angulars_symmetric<f64_k>(env, "angulars_symmetric_f64_loongsonasx", nk_angulars_symmetric_f64_loongsonasx);
        run_angulars_symmetric<f32_k>(env, "angulars_symmetric_f32_loongsonasx", nk_angulars_symmetric_f32_loongsonasx);
        run_angulars_symmetric<bf16_k>(env, "angulars_symmetric_bf16_loongsonasx",
                                       nk_angulars_symmetric_bf16_loongsonasx);
        run_angulars_symmetric<f16_k>(env, "angulars_symmetric_f16_loongsonasx", nk_angulars_symmetric_f16_loongsonasx);
        run_angulars_symmetric<i8_k>(env, "angulars_symmetric_i8_loongsonasx", nk_angulars_symmetric_i8_loongsonasx);
        run_angulars_symmetric<u8_k>(env, "angulars_symmetric_u8_loongsonasx", nk_angulars_symmetric_u8_loongsonasx);

        // Euclideans: packed
        run_euclideans_packed<f64_k>(env, "euclideans_packed_f64_loongsonasx", nk_dots_pack_size_f64_loongsonasx,
                                     nk_dots_pack_f64_loongsonasx, nk_euclideans_packed_f64_loongsonasx);
        run_euclideans_packed<f32_k>(env, "euclideans_packed_f32_loongsonasx", nk_dots_pack_size_f32_loongsonasx,
                                     nk_dots_pack_f32_loongsonasx, nk_euclideans_packed_f32_loongsonasx);
        run_euclideans_packed<bf16_k>(env, "euclideans_packed_bf16_loongsonasx", nk_dots_pack_size_bf16_loongsonasx,
                                      nk_dots_pack_bf16_loongsonasx, nk_euclideans_packed_bf16_loongsonasx);
        run_euclideans_packed<f16_k>(env, "euclideans_packed_f16_loongsonasx", nk_dots_pack_size_f16_loongsonasx,
                                     nk_dots_pack_f16_loongsonasx, nk_euclideans_packed_f16_loongsonasx);
        run_euclideans_packed<i8_k>(env, "euclideans_packed_i8_loongsonasx", nk_dots_pack_size_i8_loongsonasx,
                                    nk_dots_pack_i8_loongsonasx, nk_euclideans_packed_i8_loongsonasx);
        run_euclideans_packed<u8_k>(env, "euclideans_packed_u8_loongsonasx", nk_dots_pack_size_u8_loongsonasx,
                                    nk_dots_pack_u8_loongsonasx, nk_euclideans_packed_u8_loongsonasx);

        // Euclideans: symmetric
        run_euclideans_symmetric<f64_k>(env, "euclideans_symmetric_f64_loongsonasx",
                                        nk_euclideans_symmetric_f64_loongsonasx);
        run_euclideans_symmetric<f32_k>(env, "euclideans_symmetric_f32_loongsonasx",
                                        nk_euclideans_symmetric_f32_loongsonasx);
        run_euclideans_symmetric<bf16_k>(env, "euclideans_symmetric_bf16_loongsonasx",
                                         nk_euclideans_symmetric_bf16_loongsonasx);
        run_euclideans_symmetric<f16_k>(env, "euclideans_symmetric_f16_loongsonasx",
                                        nk_euclideans_symmetric_f16_loongsonasx);
        run_euclideans_symmetric<i8_k>(env, "euclideans_symmetric_i8_loongsonasx",
                                       nk_euclideans_symmetric_i8_loongsonasx);
        run_euclideans_symmetric<u8_k>(env, "euclideans_symmetric_u8_loongsonasx",
                                       nk_euclideans_symmetric_u8_loongsonasx);

        // Sets
        run_hammings_packed<u1_k>(env, "hammings_packed_u1_loongsonasx", nk_dots_pack_size_u1_loongsonasx,
                                  nk_dots_pack_u1_loongsonasx, nk_hammings_packed_u1_loongsonasx);
        run_hammings_symmetric<u1_k>(env, "hammings_symmetric_u1_loongsonasx", nk_hammings_symmetric_u1_loongsonasx);
        run_jaccards_packed<u1_k>(env, "jaccards_packed_u1_loongsonasx", nk_dots_pack_size_u1_loongsonasx,
                                  nk_dots_pack_u1_loongsonasx, nk_jaccards_packed_u1_loongsonasx);
        run_jaccards_symmetric<u1_k>(env, "jaccards_symmetric_u1_loongsonasx", nk_jaccards_symmetric_u1_loongsonasx);
    }

#endif // NUMKONG_TARGET_LOONGSONASX
}

} // namespace ashvardanian::numkong::bench
