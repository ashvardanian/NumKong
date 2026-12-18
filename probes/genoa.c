/**
 *  @file probes/genoa.c
 *  @author Ash Vardanian
 *  @date March 24, 2026
 *  @brief Whether the toolchain builds the Genoa kernels, AVX-512F/BW/DQ/VL plus BF16.
 */
#define NUMKONG_HEADER_ONLY       1
#define NUMKONG_ARCH_X8664_GENOA_ 1
#include "numkong/types.h"     // `nk_f32_t`
#include "numkong/dot/genoa.h" // `nk_dot_bf16_genoa`
#include "numkong/attention/genoa.h" // `nk_f32_t`

int main(void) {
    nk_bf16_t a[64] = {0}, b[64] = {0};
    nk_f32_t dot = 1;
    nk_dot_bf16_genoa(a, b, 64, &dot, 0);
    return dot != 0;
}
