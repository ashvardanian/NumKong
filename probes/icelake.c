/**
 *  @file probes/icelake.c
 *  @author Ash Vardanian
 *  @date March 24, 2026
 *  @brief Whether the toolchain builds the Ice Lake kernels, AVX-512F/BW/DQ/VL plus VNNI,
 *      VBMI and VPOPCNTDQ.
 */
#define NUMKONG_HEADER_ONLY         1
#define NUMKONG_ARCH_X8664_ICELAKE_ 1
#include "numkong/types.h"       // `nk_i8_t`
#include <numkong/dot/icelake.h> // `nk_dot_i8_icelake`

int main(void) {
    nk_i8_t a[64], b[64];
    nk_i32_t dot = 0;
    for (int i = 0; i != 64; ++i) a[i] = 1, b[i] = 2;
    nk_dot_i8_icelake(a, b, 64, &dot, 0);
    return dot != 128;
}
