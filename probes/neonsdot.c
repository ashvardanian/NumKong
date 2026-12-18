/**
 *  @file probes/neonsdot.c
 *  @author Ash Vardanian
 *  @date March 24, 2026
 *  @brief Whether the toolchain builds the NEON SDOT kernels, the ARMv8.2-A dot product.
 */
#define NUMKONG_HEADER_ONLY          1
#define NUMKONG_ARCH_ARM64_NEONSDOT_ 1
#include "numkong/types.h"        // `nk_i8_t`
#include <numkong/dot/neonsdot.h> // `nk_dot_i8_neonsdot`

int main(void) {
    nk_i8_t a[64], b[64];
    nk_i32_t dot = 0;
    for (int i = 0; i != 64; ++i) a[i] = 1, b[i] = 2;
    nk_dot_i8_neonsdot(a, b, 64, &dot, 0);
    return dot != 128;
}
