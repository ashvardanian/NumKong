/**
 *  @file probes/skylake.c
 *  @author Ash Vardanian
 *  @date March 24, 2026
 *  @brief Whether the toolchain builds the Skylake kernels, AVX-512F/BW/DQ/VL.
 */
#define NUMKONG_HEADER_ONLY         1
#define NUMKONG_ARCH_X8664_SKYLAKE_ 1
#include "numkong/types.h"       // `nk_f64_t`
#include <numkong/dot/skylake.h> // `nk_dot_f64_skylake`

int main(void) {
    nk_f64_t a[64], b[64];
    nk_f64_t dot = 0;
    for (int i = 0; i != 64; ++i) a[i] = 1, b[i] = 2;
    nk_dot_f64_skylake(a, b, 64, &dot, 0);
    return dot != 128;
}
