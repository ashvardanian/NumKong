/**
 *  @file include/numkong/alignments/rvv.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments and dynamic time warping for RISC-V Vector CPUs.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/serial.h
 *
 *  Each row's stage, the part of the dynamic programs every column computes on its own, runs as
 *  many columns a step as one register of @c f64 holds, and every lane rounds as the serial stage
 *  does, so both programs hold to serial's error bound.
 */
#ifndef NUMKONG_ALIGNMENTS_RVV_H
#define NUMKONG_ALIGNMENTS_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/types.h"
#include "numkong/alignments/serial.h" // `nk_warping_sweep_f64_serial_`, `nk_alignment_sweep_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_RVV // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/** @copydoc nk_alignments_add_f64_serial_ */
NUMKONG_INLINE vfloat64m1_t nk_alignments_add_f64_rvv_(vfloat64m1_t sum_f64m1, vfloat64m1_t *compensation_f64m1,
                                                       vfloat64m1_t addend_f64m1, int compensated,
                                                       nk_size_t vector_length) {
    vfloat64m1_t const running_sum_f64m1 = __riscv_vfadd_vv_f64m1(sum_f64m1, addend_f64m1, vector_length);
    if (!compensated) return running_sum_f64m1;
    vfloat64m1_t const recovered_addend_f64m1 = __riscv_vfsub_vv_f64m1(running_sum_f64m1, sum_f64m1, vector_length);
    vfloat64m1_t const error_f64m1 = __riscv_vfadd_vv_f64m1(
        __riscv_vfsub_vv_f64m1(
            sum_f64m1, __riscv_vfsub_vv_f64m1(running_sum_f64m1, recovered_addend_f64m1, vector_length), vector_length),
        __riscv_vfsub_vv_f64m1(addend_f64m1, recovered_addend_f64m1, vector_length), vector_length);
    // Finite lanes read from their exponent bits, which fast-math flags can't fold
    vbool64_t const finite_b64 = __riscv_vmsltu_vx_u64m1_b64(
        __riscv_vand_vx_u64m1(__riscv_vreinterpret_v_f64m1_u64m1(running_sum_f64m1), 0x7FFFFFFFFFFFFFFFull,
                              vector_length),
        0x7FF0000000000000ull, vector_length);
    *compensation_f64m1 = __riscv_vmerge_vvm_f64m1(
        __riscv_vfmv_v_f_f64m1(0.0, vector_length),
        __riscv_vfadd_vv_f64m1(*compensation_f64m1, error_f64m1, vector_length), finite_b64, vector_length);
    return running_sum_f64m1;
}

/** @copydoc nk_warping_stage_f64_serial_ */
NUMKONG_INLINE void nk_warping_stage_f64_rvv_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row, nk_size_t begin,
                                              nk_size_t end) {
    int const parity = (int)(row & 1);
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin, vector_length; column < end; column += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(end - column);
        vfloat64m1_t const diagonal_f64m1 = __riscv_vle64_v_f64m1(previous + column, vector_length);
        vfloat64m1_t const diagonal_compensation_f64m1 = __riscv_vle64_v_f64m1(previous_compensations + column,
                                                                               vector_length);
        vfloat64m1_t const up_f64m1 = __riscv_vle64_v_f64m1(previous + column + 1, vector_length);
        vfloat64m1_t const up_compensation_f64m1 = __riscv_vle64_v_f64m1(previous_compensations + column + 1,
                                                                         vector_length);
        vbool64_t const takes_diagonal_b64 = __riscv_vmfle_vv_f64m1_b64(
            __riscv_vfadd_vv_f64m1(diagonal_f64m1, diagonal_compensation_f64m1, vector_length),
            __riscv_vfadd_vv_f64m1(up_f64m1, up_compensation_f64m1, vector_length), vector_length);
        __riscv_vse64_v_f64m1(grid->staged + column - begin,
                              __riscv_vmerge_vvm_f64m1(up_f64m1, diagonal_f64m1, takes_diagonal_b64, vector_length),
                              vector_length);
        __riscv_vse64_v_f64m1(grid->staged_compensations + column - begin,
                              __riscv_vmerge_vvm_f64m1(up_compensation_f64m1, diagonal_compensation_f64m1,
                                                       takes_diagonal_b64, vector_length),
                              vector_length);
        __riscv_vse8_v_u8mf8(steps + column,
                             __riscv_vmerge_vxm_u8mf8(__riscv_vmv_v_x_u8mf8(nk_alignments_up_k, vector_length),
                                                      nk_alignments_diagonal_k, takes_diagonal_b64, vector_length),
                             vector_length);
    }
}

/** @copydoc nk_alignment_stage_f64_serial_ */
NUMKONG_INLINE void nk_alignment_stage_f64_rvv_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row, nk_size_t begin,
                                                nk_size_t end, nk_f64_t gap_open, nk_f64_t gap_extend) {
    int const parity = (int)(row & 1), compensated = grid->compensated;
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_f64_t const *previous_gaps = grid->gaps[parity ^ 1];
    nk_f64_t const *previous_gap_compensations = grid->gap_compensations[parity ^ 1];
    nk_f64_t *current_gaps = grid->gaps[parity], *current_gap_compensations = grid->gap_compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin, vector_length; column < end; column += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(end - column);
        vfloat64m1_t const open_f64m1 = __riscv_vfmv_v_f_f64m1(-gap_open, vector_length);
        vfloat64m1_t const extend_f64m1 = __riscv_vfmv_v_f_f64m1(-gap_extend, vector_length);
        vfloat64m1_t open_compensation_f64m1 = __riscv_vle64_v_f64m1(previous_compensations + column + 1,
                                                                     vector_length);
        vfloat64m1_t extend_compensation_f64m1 = __riscv_vle64_v_f64m1(previous_gap_compensations + column + 1,
                                                                       vector_length);
        vfloat64m1_t const up_open_f64m1 = nk_alignments_add_f64_rvv_(
            __riscv_vle64_v_f64m1(previous + column + 1, vector_length), &open_compensation_f64m1, open_f64m1,
            compensated, vector_length);
        vfloat64m1_t const up_extend_f64m1 = nk_alignments_add_f64_rvv_(
            __riscv_vle64_v_f64m1(previous_gaps + column + 1, vector_length), &extend_compensation_f64m1, extend_f64m1,
            compensated, vector_length);
        vbool64_t const opens_b64 = __riscv_vmfge_vv_f64m1_b64(
            __riscv_vfadd_vv_f64m1(up_open_f64m1, open_compensation_f64m1, vector_length),
            __riscv_vfadd_vv_f64m1(up_extend_f64m1, extend_compensation_f64m1, vector_length), vector_length);
        __riscv_vse64_v_f64m1(current_gaps + column + 1,
                              __riscv_vmerge_vvm_f64m1(up_extend_f64m1, up_open_f64m1, opens_b64, vector_length),
                              vector_length);
        __riscv_vse64_v_f64m1(
            current_gap_compensations + column + 1,
            __riscv_vmerge_vvm_f64m1(extend_compensation_f64m1, open_compensation_f64m1, opens_b64, vector_length),
            vector_length);
        __riscv_vse8_v_u8mf8(steps + column,
                             __riscv_vmerge_vxm_u8mf8(__riscv_vmv_v_x_u8mf8(nk_alignments_up_extends_k, vector_length),
                                                      0, opens_b64, vector_length),
                             vector_length);
        vfloat64m1_t const neighbour_f64m1 = __riscv_vle64_v_f64m1(previous + column, vector_length);
        vfloat64m1_t const neighbour_compensation_f64m1 = __riscv_vle64_v_f64m1(previous_compensations + column,
                                                                                vector_length);
        vfloat64m1_t diagonal_compensation_f64m1 = neighbour_compensation_f64m1;
        vfloat64m1_t const diagonal_f64m1 = nk_alignments_add_f64_rvv_(
            neighbour_f64m1, &diagonal_compensation_f64m1,
            __riscv_vle64_v_f64m1(grid->scores + column - begin, vector_length), compensated, vector_length);
        vbool64_t const unreached_b64 = __riscv_vmfeq_vf_f64m1_b64(neighbour_f64m1, -NUMKONG_F64_INF, vector_length);
        __riscv_vse64_v_f64m1(grid->staged + column - begin,
                              __riscv_vfmerge_vfm_f64m1(diagonal_f64m1, -NUMKONG_F64_INF, unreached_b64, vector_length),
                              vector_length);
        __riscv_vse64_v_f64m1(grid->staged_compensations + column - begin,
                              __riscv_vmerge_vvm_f64m1(diagonal_compensation_f64m1, neighbour_compensation_f64m1,
                                                       unreached_b64, vector_length),
                              vector_length);
    }
}

/** Folds @p addend_f64m1 into the running sums and compensations of the first @p vector_length
 *  lanes, leaving the lanes past them undisturbed. */
NUMKONG_INLINE void nk_superposition_accumulate_rvv_(vfloat64m1_t *sum_f64m1, vfloat64m1_t *compensation_f64m1,
                                                     vfloat64m1_t addend_f64m1, int compensated,
                                                     nk_size_t vector_length) {
    vfloat64m1_t next_compensation_f64m1 = *compensation_f64m1;
    vfloat64m1_t const next_sum_f64m1 = nk_alignments_add_f64_rvv_(*sum_f64m1, &next_compensation_f64m1, addend_f64m1,
                                                                   compensated, vector_length);
    *sum_f64m1 = __riscv_vmv_v_v_f64m1_tu(*sum_f64m1, next_sum_f64m1, vector_length);
    *compensation_f64m1 = __riscv_vmv_v_v_f64m1_tu(*compensation_f64m1, next_compensation_f64m1, vector_length);
}

/** Meets the lanes of one running sum and its compensations, folding the upper half of the lanes
 *  onto the lower half by compensated adds until one lane holds them all. */
NUMKONG_INLINE nk_f64_t nk_superposition_reduce_rvv_(vfloat64m1_t sum_f64m1, vfloat64m1_t compensation_f64m1,
                                                     int compensated) {
    nk_size_t const lanes = __riscv_vsetvlmax_e64m1();
    for (nk_size_t half = lanes / 2; half; half >>= 1) {
        vfloat64m1_t const upper_sum_f64m1 = __riscv_vslidedown_vx_f64m1(sum_f64m1, half, lanes);
        compensation_f64m1 = __riscv_vfadd_vv_f64m1(compensation_f64m1,
                                                    __riscv_vslidedown_vx_f64m1(compensation_f64m1, half, lanes), half);
        sum_f64m1 = nk_alignments_add_f64_rvv_(sum_f64m1, &compensation_f64m1, upper_sum_f64m1, compensated, half);
    }
    return nk_f64_compensated_sum_(__riscv_vfmv_f_s_f64m1_f64(sum_f64m1),
                                   __riscv_vfmv_f_s_f64m1_f64(compensation_f64m1));
}

/** Gathers coordinate @p axis of the points @p indices name in @p chain , times @p rebase . */
NUMKONG_INLINE vfloat64m1_t nk_superposition_gather_rvv_(nk_alignments_chain_serial_t const *chain,
                                                         nk_u32_t const *indices, int axis, nk_f64_t rebase,
                                                         nk_size_t vector_length) {
    vuint64m1_t const index_lanes_u64m1 = __riscv_vzext_vf2_u64m1(__riscv_vle32_v_u32mf2(indices, vector_length),
                                                                  vector_length);
    vuint64m1_t const elements_u64m1 = __riscv_vadd_vx_u64m1(
        __riscv_vmul_vx_u64m1(index_lanes_u64m1, chain->point_step, vector_length), (nk_u64_t)axis * chain->axis_step,
        vector_length);
    vfloat64m1_t const values_f64m1 =
        chain->wide
            ? __riscv_vluxei64_v_f64m1((nk_f64_t const *)chain->points,
                                       __riscv_vsll_vx_u64m1(elements_u64m1, 3, vector_length), vector_length)
            : __riscv_vfwcvt_f_f_v_f64m1(
                  __riscv_vluxei64_v_f32mf2((nk_f32_t const *)chain->points,
                                            __riscv_vsll_vx_u64m1(elements_u64m1, 2, vector_length), vector_length),
                  vector_length);
    return __riscv_vfmul_vf_f64m1(values_f64m1, rebase, vector_length);
}

/** @copydoc nk_superposition_coordinates_serial_ */
NUMKONG_INLINE void nk_superposition_coordinates_rvv_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    int const compensated = pass->compensated;
    nk_size_t const pairs = pass->pairs;
    nk_size_t const lanes = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t const zero_f64m1 = __riscv_vfmv_v_f_f64m1(0, lanes);
    vfloat64m1_t a_x_sum_f64m1 = zero_f64m1, a_y_sum_f64m1 = zero_f64m1, a_z_sum_f64m1 = zero_f64m1;
    vfloat64m1_t b_x_sum_f64m1 = zero_f64m1, b_y_sum_f64m1 = zero_f64m1, b_z_sum_f64m1 = zero_f64m1;
    vfloat64m1_t a_x_compensation_f64m1 = zero_f64m1, a_y_compensation_f64m1 = zero_f64m1,
                 a_z_compensation_f64m1 = zero_f64m1;
    vfloat64m1_t b_x_compensation_f64m1 = zero_f64m1, b_y_compensation_f64m1 = zero_f64m1,
                 b_z_compensation_f64m1 = zero_f64m1;
    for (nk_size_t pair = 0, vector_length; pair < pairs; pair += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(pairs - pair);
        nk_u32_t const *a_indices = pass->pairs_a + pair, *b_indices = pass->pairs_b + pair;
        vfloat64m1_t a_x_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 0, pass->a_rebase, vector_length);
        vfloat64m1_t a_y_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 1, pass->a_rebase, vector_length);
        vfloat64m1_t a_z_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 2, pass->a_rebase, vector_length);
        vfloat64m1_t b_x_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 0, pass->b_rebase, vector_length);
        vfloat64m1_t b_y_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 1, pass->b_rebase, vector_length);
        vfloat64m1_t b_z_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 2, pass->b_rebase, vector_length);

        nk_superposition_accumulate_rvv_(&a_x_sum_f64m1, &a_x_compensation_f64m1, a_x_f64m1, compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&a_y_sum_f64m1, &a_y_compensation_f64m1, a_y_f64m1, compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&a_z_sum_f64m1, &a_z_compensation_f64m1, a_z_f64m1, compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&b_x_sum_f64m1, &b_x_compensation_f64m1, b_x_f64m1, compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&b_y_sum_f64m1, &b_y_compensation_f64m1, b_y_f64m1, compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&b_z_sum_f64m1, &b_z_compensation_f64m1, b_z_f64m1, compensated,
                                         vector_length);
    }
    sums[0] = nk_superposition_reduce_rvv_(a_x_sum_f64m1, a_x_compensation_f64m1, compensated);
    sums[1] = nk_superposition_reduce_rvv_(a_y_sum_f64m1, a_y_compensation_f64m1, compensated);
    sums[2] = nk_superposition_reduce_rvv_(a_z_sum_f64m1, a_z_compensation_f64m1, compensated);
    sums[3] = nk_superposition_reduce_rvv_(b_x_sum_f64m1, b_x_compensation_f64m1, compensated);
    sums[4] = nk_superposition_reduce_rvv_(b_y_sum_f64m1, b_y_compensation_f64m1, compensated);
    sums[5] = nk_superposition_reduce_rvv_(b_z_sum_f64m1, b_z_compensation_f64m1, compensated);
}

/** @copydoc nk_superposition_products_serial_ */
NUMKONG_INLINE void nk_superposition_products_rvv_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    int const compensated = pass->compensated;
    nk_size_t const pairs = pass->pairs;
    nk_size_t const lanes = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t const zero_f64m1 = __riscv_vfmv_v_f_f64m1(0, lanes);
    vfloat64m1_t xx_sum_f64m1 = zero_f64m1, xy_sum_f64m1 = zero_f64m1, xz_sum_f64m1 = zero_f64m1;
    vfloat64m1_t yx_sum_f64m1 = zero_f64m1, yy_sum_f64m1 = zero_f64m1, yz_sum_f64m1 = zero_f64m1;
    vfloat64m1_t zx_sum_f64m1 = zero_f64m1, zy_sum_f64m1 = zero_f64m1, zz_sum_f64m1 = zero_f64m1;
    vfloat64m1_t xx_compensation_f64m1 = zero_f64m1, xy_compensation_f64m1 = zero_f64m1,
                 xz_compensation_f64m1 = zero_f64m1;
    vfloat64m1_t yx_compensation_f64m1 = zero_f64m1, yy_compensation_f64m1 = zero_f64m1,
                 yz_compensation_f64m1 = zero_f64m1;
    vfloat64m1_t zx_compensation_f64m1 = zero_f64m1, zy_compensation_f64m1 = zero_f64m1,
                 zz_compensation_f64m1 = zero_f64m1;
    for (nk_size_t pair = 0, vector_length; pair < pairs; pair += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(pairs - pair);
        nk_u32_t const *a_indices = pass->pairs_a + pair, *b_indices = pass->pairs_b + pair;
        vfloat64m1_t a_x_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 0, pass->a_rebase, vector_length);
        vfloat64m1_t a_y_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 1, pass->a_rebase, vector_length);
        vfloat64m1_t a_z_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 2, pass->a_rebase, vector_length);
        vfloat64m1_t b_x_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 0, pass->b_rebase, vector_length);
        vfloat64m1_t b_y_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 1, pass->b_rebase, vector_length);
        vfloat64m1_t b_z_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 2, pass->b_rebase, vector_length);
        a_x_f64m1 = __riscv_vfsub_vf_f64m1(a_x_f64m1, pass->a_centroid[0], vector_length);
        a_y_f64m1 = __riscv_vfsub_vf_f64m1(a_y_f64m1, pass->a_centroid[1], vector_length);
        a_z_f64m1 = __riscv_vfsub_vf_f64m1(a_z_f64m1, pass->a_centroid[2], vector_length);
        b_x_f64m1 = __riscv_vfsub_vf_f64m1(b_x_f64m1, pass->b_centroid[0], vector_length);
        b_y_f64m1 = __riscv_vfsub_vf_f64m1(b_y_f64m1, pass->b_centroid[1], vector_length);
        b_z_f64m1 = __riscv_vfsub_vf_f64m1(b_z_f64m1, pass->b_centroid[2], vector_length);

        nk_superposition_accumulate_rvv_(&xx_sum_f64m1, &xx_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_x_f64m1, b_x_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&xy_sum_f64m1, &xy_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_x_f64m1, b_y_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&xz_sum_f64m1, &xz_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_x_f64m1, b_z_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&yx_sum_f64m1, &yx_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_y_f64m1, b_x_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&yy_sum_f64m1, &yy_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_y_f64m1, b_y_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&yz_sum_f64m1, &yz_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_y_f64m1, b_z_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&zx_sum_f64m1, &zx_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_z_f64m1, b_x_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&zy_sum_f64m1, &zy_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_z_f64m1, b_y_f64m1, vector_length), compensated,
                                         vector_length);
        nk_superposition_accumulate_rvv_(&zz_sum_f64m1, &zz_compensation_f64m1,
                                         __riscv_vfmul_vv_f64m1(a_z_f64m1, b_z_f64m1, vector_length), compensated,
                                         vector_length);
    }
    sums[0] = nk_superposition_reduce_rvv_(xx_sum_f64m1, xx_compensation_f64m1, compensated);
    sums[1] = nk_superposition_reduce_rvv_(xy_sum_f64m1, xy_compensation_f64m1, compensated);
    sums[2] = nk_superposition_reduce_rvv_(xz_sum_f64m1, xz_compensation_f64m1, compensated);
    sums[3] = nk_superposition_reduce_rvv_(yx_sum_f64m1, yx_compensation_f64m1, compensated);
    sums[4] = nk_superposition_reduce_rvv_(yy_sum_f64m1, yy_compensation_f64m1, compensated);
    sums[5] = nk_superposition_reduce_rvv_(yz_sum_f64m1, yz_compensation_f64m1, compensated);
    sums[6] = nk_superposition_reduce_rvv_(zx_sum_f64m1, zx_compensation_f64m1, compensated);
    sums[7] = nk_superposition_reduce_rvv_(zy_sum_f64m1, zy_compensation_f64m1, compensated);
    sums[8] = nk_superposition_reduce_rvv_(zz_sum_f64m1, zz_compensation_f64m1, compensated);
}

/** @copydoc nk_superposition_residuals_serial_ */
NUMKONG_INLINE nk_f64_t nk_superposition_residuals_rvv_(nk_superposition_pass_t const *pass) {
    int const compensated = pass->compensated;
    nk_size_t const pairs = pass->pairs;
    nk_size_t const lanes = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t squares_sum_f64m1 = __riscv_vfmv_v_f_f64m1(0, lanes);
    vfloat64m1_t squares_compensation_f64m1 = squares_sum_f64m1;
    for (nk_size_t pair = 0, vector_length; pair < pairs; pair += vector_length) {
        vector_length = __riscv_vsetvl_e64m1(pairs - pair);
        nk_u32_t const *a_indices = pass->pairs_a + pair, *b_indices = pass->pairs_b + pair;
        vfloat64m1_t a_x_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 0, pass->a_rebase, vector_length);
        vfloat64m1_t a_y_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 1, pass->a_rebase, vector_length);
        vfloat64m1_t a_z_f64m1 = nk_superposition_gather_rvv_(&pass->a, a_indices, 2, pass->a_rebase, vector_length);
        vfloat64m1_t b_x_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 0, pass->b_rebase, vector_length);
        vfloat64m1_t b_y_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 1, pass->b_rebase, vector_length);
        vfloat64m1_t b_z_f64m1 = nk_superposition_gather_rvv_(&pass->b, b_indices, 2, pass->b_rebase, vector_length);
        a_x_f64m1 = __riscv_vfsub_vf_f64m1(a_x_f64m1, pass->a_centroid[0], vector_length);
        a_y_f64m1 = __riscv_vfsub_vf_f64m1(a_y_f64m1, pass->a_centroid[1], vector_length);
        a_z_f64m1 = __riscv_vfsub_vf_f64m1(a_z_f64m1, pass->a_centroid[2], vector_length);
        b_x_f64m1 = __riscv_vfsub_vf_f64m1(b_x_f64m1, pass->b_centroid[0], vector_length);
        b_y_f64m1 = __riscv_vfsub_vf_f64m1(b_y_f64m1, pass->b_centroid[1], vector_length);
        b_z_f64m1 = __riscv_vfsub_vf_f64m1(b_z_f64m1, pass->b_centroid[2], vector_length);
        a_x_f64m1 = __riscv_vfmul_vf_f64m1(a_x_f64m1, pass->a_to_common, vector_length);
        a_y_f64m1 = __riscv_vfmul_vf_f64m1(a_y_f64m1, pass->a_to_common, vector_length);
        a_z_f64m1 = __riscv_vfmul_vf_f64m1(a_z_f64m1, pass->a_to_common, vector_length);
        b_x_f64m1 = __riscv_vfmul_vf_f64m1(b_x_f64m1, pass->b_to_common, vector_length);
        b_y_f64m1 = __riscv_vfmul_vf_f64m1(b_y_f64m1, pass->b_to_common, vector_length);
        b_z_f64m1 = __riscv_vfmul_vf_f64m1(b_z_f64m1, pass->b_to_common, vector_length);
        nk_f64_t const *rotation = pass->rotation;
        for (int axis = 0; axis != 3; ++axis) {
            vfloat64m1_t moved_f64m1 = __riscv_vfmul_vf_f64m1(a_x_f64m1, rotation[axis * 3], vector_length);
            moved_f64m1 = __riscv_vfadd_vv_f64m1(
                moved_f64m1, __riscv_vfmul_vf_f64m1(a_y_f64m1, rotation[axis * 3 + 1], vector_length), vector_length);
            moved_f64m1 = __riscv_vfadd_vv_f64m1(
                moved_f64m1, __riscv_vfmul_vf_f64m1(a_z_f64m1, rotation[axis * 3 + 2], vector_length), vector_length);
            vfloat64m1_t const delta_f64m1 = __riscv_vfsub_vv_f64m1(moved_f64m1,
                                                                    axis == 0   ? b_x_f64m1
                                                                    : axis == 1 ? b_y_f64m1
                                                                                : b_z_f64m1,
                                                                    vector_length);
            nk_superposition_accumulate_rvv_(&squares_sum_f64m1, &squares_compensation_f64m1,
                                             __riscv_vfmul_vv_f64m1(delta_f64m1, delta_f64m1, vector_length),
                                             compensated, vector_length);
        }
    }
    return nk_superposition_reduce_rvv_(squares_sum_f64m1, squares_compensation_f64m1, compensated);
}

/** @copydoc nk_superposition_chains_serial_ */
NUMKONG_INLINE void nk_superposition_chains_rvv_(nk_alignments_chain_serial_t const *a,
                                                 nk_alignments_chain_serial_t const *b, nk_u32_t const *pairs_a,
                                                 nk_u32_t const *pairs_b, nk_size_t pairs, int compensated,
                                                 nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    nk_superposition_pass_t pass;
    nk_f64_t sums[9];
    if (!nk_superposition_open_serial_(&pass, a, b, pairs_a, pairs_b, pairs, compensated, rotation, translation, rmsd))
        return;
    nk_superposition_coordinates_rvv_(&pass, sums);
    nk_superposition_centroids_serial_(&pass, sums);
    if (pairs >= 3) {
        nk_superposition_products_rvv_(&pass, sums);
        nk_superposition_rotation_serial_(sums, rotation);
    }
    nk_superposition_translation_serial_(&pass, rotation, translation);
    *rmsd = nk_superposition_rmsd_serial_(&pass, nk_superposition_residuals_rvv_(&pass));
}

#if NUMKONG_FAMILY_ALIGNMENTS
NUMKONG_API nk_status_t nk_superposition_f64_rvv(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                 nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                 nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                 nk_f64_t *rmsd, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 1}, b = {b_points, 3, 1, 1};
    nk_superposition_chains_rvv_(&a, &b, pairs_a, pairs_b, pairs, 1, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_superposition_f32_rvv(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                 nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                 nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                 nk_f64_t *rmsd, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_serial_(a_count, b_count, pairs_a, pairs_b, pairs))
        return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 0}, b = {b_points, 3, 1, 0};
    nk_superposition_chains_rvv_(&a, &b, pairs_a, pairs_b, pairs, 0, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_f64_rvv(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                             nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                             nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                             nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                             nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                             nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_alignment_best_f64_serial_t best;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_alignment_start_f64_serial_(similarities, rows, columns, similarities_stride, band_begins, band_ends,
                                        gap_open, gap_extend, path_capacity, path_count, result, workspace,
                                        workspace_bytes, &rebase, &grid, &best, &status))
        return status;
    nk_f64_t const open = gap_open * rebase, extend = gap_extend * rebase;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f64_serial_(&grid, similarities, row, similarities_stride, begin, end, rebase);
        nk_alignment_row_open_f64_serial_(&grid, row, begin, end);
        nk_alignment_stage_f64_rvv_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_rvv(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                             nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                             nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                             nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                             nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                             nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_alignment_best_f64_serial_t best;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_alignment_start_f32_serial_(similarities, rows, columns, similarities_stride, band_begins, band_ends,
                                        gap_open, gap_extend, path_capacity, path_count, result, workspace,
                                        workspace_bytes, &rebase, &grid, &best, &status))
        return status;
    nk_f64_t const open = gap_open * rebase, extend = gap_extend * rebase;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f32_serial_(&grid, similarities, row, similarities_stride, begin, end, rebase);
        nk_alignment_row_open_f64_serial_(&grid, row, begin, end);
        nk_alignment_stage_f64_rvv_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finish_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f64_rvv(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                           nk_size_t costs_stride, nk_u32_t const *band_begins,
                                           nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                           nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                           void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_warping_start_f64_serial_(costs, rows, columns, costs_stride, band_begins, band_ends, path_capacity,
                                      path_count, result, workspace, workspace_bytes, &rebase, &grid, &status))
        return status;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f64_serial_(&grid, costs, row, costs_stride, begin, end, rebase);
        nk_warping_row_open_f64_serial_(&grid, row, begin, end);
        nk_warping_stage_f64_rvv_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f32_rvv(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                           nk_size_t costs_stride, nk_u32_t const *band_begins,
                                           nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                           nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                           void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    nk_alignments_grid_f64_serial_t grid;
    nk_f64_t rebase;
    nk_status_t status;
    if (!nk_warping_start_f32_serial_(costs, rows, columns, costs_stride, band_begins, band_ends, path_capacity,
                                      path_count, result, workspace, workspace_bytes, &rebase, &grid, &status))
        return status;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_size_t const begin = band_begins ? band_begins[row] : 0, end = band_ends ? band_ends[row] : columns;
        nk_alignments_load_f32_serial_(&grid, costs, row, costs_stride, begin, end, rebase);
        nk_warping_row_open_f64_serial_(&grid, row, begin, end);
        nk_warping_stage_f64_rvv_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finish_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ALIGNMENTS

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_RVV

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVV_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_ALIGNMENTS_RVV_H
