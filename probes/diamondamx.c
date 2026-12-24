/**
 *  @file probes/diamondamx.c
 *  @author Ash Vardanian
 *  @date July 7, 2026
 *  @brief Whether the toolchain builds the Diamond Rapids AMX kernels, AMX-FP8 plus AMX-AVX512.
 */
#define NUMKONG_HEADER_ONLY            1
#define NUMKONG_ARCH_X8664_DIAMONDAMX_ 1
#include "numkong/types.h"        // `nk_f32_t`
#include "numkong/capabilities.h" // `syscall`, `SYS_arch_prctl`

#include "numkong/attention/diamondamx.h" // `nk_attention_packed_e4m3_diamondamx`

int main(void) {
#if NUMKONG_OS_LINUX_
    syscall(SYS_arch_prctl, 0x1023, 18); // ARCH_REQ_XCOMP_PERM for XTILEDATA, as `nk_configure_thread_cpu` asks
#endif
    static nk_e4m3_t tokens[16 * 64];
    static nk_b512_vec_t packed[1024];
    static nk_f32_t output[16 * 64];
    nk_u32_t offsets[2] = {0, 16}, lengths[1] = {16};
    nk_workspace_t workspace = {0};
    nk_attention_pack_size_e4m3_diamondamx(1, 64, 16, 1, &workspace);
    if (workspace.device.fastest_bytes > sizeof(packed)) return 1;
    nk_attention_pack_e4m3_diamondamx(1, 64, offsets, lengths, 1, tokens, 64, tokens, 64, packed, 0, 1, 0);
    return nk_attention_packed_e4m3_diamondamx(1, 1, 64, offsets, 1, 0.125f, NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX, tokens,
                                               64, packed, output, 64 * sizeof(nk_f32_t), 0, 0, 1, 0, 0,
                                               0) != nk_success_k;
}
