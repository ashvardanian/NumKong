/**
 *  @file include/numkong/alignments/simt.cuh
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments, dynamic time warping and superpositions on the SIMT cores of CUDA and ROCm
 *      devices, shared by the @c cuda and @c rocm exports.
 *
 *  @sa c/numkong/alignments.h
 *  @sa include/numkong/alignments/serial.h
 *
 *  One warp of @c nk_alignments_lanes_simt_k lanes runs each call over the caller's scratch, so
 *  kernels of their own call the vendors' warp entries per pair, flip or round, and the exports
 *  just launch one. Each vendor defines its warp barrier before including this file.
 *  The dynamic programs sweep bands of as many rows as lanes, lane t taking row t of its band one
 *  column behind lane t − 1, so every cell reads its upper and diagonal neighbours from the
 *  previous lane's last two steps in the scratch and its left one from its own. A band hands its
 *  last row to the next through two rows of the workspace, and lane 0 walks the step bytes back
 *  afterwards. Each cell runs the arithmetic of @c serial.h in the same order, so both programs
 *  hold to its error bound. A device cannot read bands or pair indices for the host to refuse
 *  them, so invalid ones give NaN.
 *
 *  Superposition gives each lane a stride of the pairs and lane 0 the sums of the lanes, so it
 *  differs from @c serial.h only in the order of its sums.
 */
#ifndef NUMKONG_ALIGNMENTS_SIMT_CUH
#define NUMKONG_ALIGNMENTS_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/types.h"

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Serial Arithmetic

/** Reciprocal square root as @c nk_rsqrt_f64_serial_ seeds and refines it, each Newton step's
 *  products and difference rounding on their own as they do there. */
NUMKONG_DEVICE nk_f64_t nk_rsqrt_f64_simt_(nk_f64_t number) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    nk_u64_t bits = (nk_u64_t)__double_as_longlong(number);
    nk_u64_t const result_mask = (nk_u64_t)0 - (bits != 0x7FF0000000000000ULL);
    int const subnormal = bits - 1 < 0x000FFFFFFFFFFFFFULL;
    number = (number == NUMKONG_F64_INF ? 1.0 : number) * (subnormal ? 0x1p54 : 1.0);
    bits = 0x5FE6EB50C7B537A9ULL - ((nk_u64_t)__double_as_longlong(number) >> 1);
    nk_f64_t y = __longlong_as_double((long long)bits);
    for (int refinement = 0; refinement != 4; ++refinement) {
        nk_f64_t const half_number_y_squared = __dmul_rn(__dmul_rn(__dmul_rn(0.5, number), y), y);
        y = __dmul_rn(y, __dsub_rn(1.5, half_number_y_squared));
    }
    bits = (nk_u64_t)__double_as_longlong(subnormal ? 0x1p27 : 1.0) & result_mask;
    return y * __longlong_as_double((long long)bits);
}

/** Square root as @c nk_sqrt_f64_serial_ rounds it, mapping NaN to NaN and -0 to +0. */
NUMKONG_DEVICE nk_f64_t nk_sqrt_f64_simt_(nk_f64_t number) {
    nk_f64_t const positive = !(number <= 0) ? number : 0;
    nk_f64_t const finite = number > 0 && number < NUMKONG_F64_INF ? number : 1.0;
    return positive * nk_rsqrt_f64_simt_(finite);
}

/** Reciprocal square root as @c nk_rsqrt_f32_serial_ seeds and refines it. */
NUMKONG_DEVICE nk_f32_t nk_rsqrt_f32_simt_(nk_f32_t number) {
    nk_u32_t bits = (nk_u32_t)__float_as_uint(number);
    nk_u32_t const result_mask = (nk_u32_t)0 - (bits != 0x7F800000u);
    int const subnormal = bits - 1 < 0x007FFFFFu;
    number = (number == NUMKONG_F32_INF ? 1.0f : number) * (subnormal ? 0x1p24f : 1.0f);
    bits = 0x5F375A86u - (__float_as_uint(number) >> 1);
    nk_f32_t y = __uint_as_float(bits), half_number_y_squared;
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    half_number_y_squared = 0.5f * number * y * y;
    y = y * (1.5f - half_number_y_squared);
    bits = __float_as_uint(subnormal ? 0x1p12f : 1.0f) & result_mask;
    return y * __uint_as_float(bits);
}

NUMKONG_DEVICE nk_f32_t nk_sqrt_f32_simt_(nk_f32_t number) {
    nk_f32_t const positive = number < 0 ? 0 : number;
    nk_f32_t const finite = number > 0 && number < NUMKONG_F32_INF ? number : 1.0f;
    return positive * nk_rsqrt_f32_simt_(finite);
}

/** Adds @p a × @p b into the Dot2 pair, as @c nk_dot2_f64_serial_ does. */
NUMKONG_DEVICE void nk_dot2_f64_simt_(nk_f64_t *sum, nk_f64_t *compensation, nk_f64_t a, nk_f64_t b) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` is a plain product, which would fuse with this sum
    nk_f64_t const product = __dmul_rn(a, b);
    nk_f64_t const product_error = __fma_rn(a, b, -product);
    nk_f64_t const running_sum = *sum + product;
    nk_f64_t const recovered_addend = running_sum - *sum;
    nk_f64_t const sum_error = (*sum - (running_sum - recovered_addend)) + (product - recovered_addend);
    *sum = running_sum;
    *compensation += sum_error + product_error;
}

NUMKONG_DEVICE nk_f64_t nk_sum_three_products_f64_simt_(nk_f64_t left_0, nk_f64_t right_0, nk_f64_t left_1,
                                                        nk_f64_t right_1, nk_f64_t left_2, nk_f64_t right_2) {
    nk_f64_t sum = 0, compensation = 0;
    nk_dot2_f64_simt_(&sum, &compensation, left_0, right_0);
    nk_dot2_f64_simt_(&sum, &compensation, left_1, right_1);
    nk_dot2_f64_simt_(&sum, &compensation, left_2, right_2);
    return sum + compensation;
}

NUMKONG_DEVICE nk_f32_t nk_sum_three_products_f32_simt_(nk_f32_t left_0, nk_f32_t right_0, nk_f32_t left_1,
                                                        nk_f32_t right_1, nk_f32_t left_2, nk_f32_t right_2) {
    return left_0 * right_0 + left_1 * right_1 + left_2 * right_2;
}

NUMKONG_DEVICE nk_f64_t nk_sum_two_products_f64_simt_(nk_f64_t left_0, nk_f64_t right_0, nk_f64_t left_1,
                                                      nk_f64_t right_1) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    return __dmul_rn(left_0, right_0) + __dmul_rn(left_1, right_1);
}

NUMKONG_DEVICE nk_f32_t nk_sum_two_products_f32_simt_(nk_f32_t left_0, nk_f32_t right_0, nk_f32_t left_1,
                                                      nk_f32_t right_1) {
    return __fmul_rn(left_0, right_0) + __fmul_rn(left_1, right_1);
}

#pragma endregion Serial Arithmetic

#pragma region SVD F64

NUMKONG_DEVICE void nk_approximate_givens_quaternion_f64_simt_(nk_f64_t a11, nk_f64_t a12, nk_f64_t a22,
                                                               nk_f64_t *cos_half, nk_f64_t *sin_half) {
    *cos_half = 2 * (a11 - a22), *sin_half = a12;
    int const use_givens = 5.828427124746190 * (*sin_half) * (*sin_half) < (*cos_half) * (*cos_half);
    nk_f64_t const w = nk_rsqrt_f64_simt_(nk_sum_two_products_f64_simt_(*cos_half, *cos_half, *sin_half, *sin_half));
    *cos_half = use_givens ? w * (*cos_half) : 0.9238795325112867;
    *sin_half = use_givens ? w * (*sin_half) : 0.3826834323650898;
}

NUMKONG_DEVICE void nk_jacobi_conjugation_f64_simt_(int index_x, int index_y, int index_z, nk_f64_t *s11, nk_f64_t *s21,
                                                    nk_f64_t *s22, nk_f64_t *s31, nk_f64_t *s32, nk_f64_t *s33,
                                                    nk_f64_t *quaternion) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    nk_f64_t cos_half, sin_half;
    nk_approximate_givens_quaternion_f64_simt_(*s11, *s21, *s22, &cos_half, &sin_half);
    nk_f64_t const scale = nk_sum_two_products_f64_simt_(cos_half, cos_half, sin_half, sin_half);
    nk_f64_t const cos_theta = nk_sum_two_products_f64_simt_(cos_half, cos_half, -sin_half, sin_half) / scale;
    nk_f64_t const sin_theta = (2 * sin_half * cos_half) / scale;
    nk_f64_t s11_old = *s11, s21_old = *s21, s22_old = *s22;
    nk_f64_t s31_old = *s31, s32_old = *s32, s33_old = *s33;
    nk_f64_t const left_11 = nk_sum_two_products_f64_simt_(cos_theta, s11_old, sin_theta, s21_old);
    nk_f64_t const left_12 = nk_sum_two_products_f64_simt_(cos_theta, s21_old, sin_theta, s22_old);
    nk_f64_t const left_21 = nk_sum_two_products_f64_simt_(-sin_theta, s11_old, cos_theta, s21_old);
    nk_f64_t const left_22 = nk_sum_two_products_f64_simt_(-sin_theta, s21_old, cos_theta, s22_old);
    *s11 = nk_sum_two_products_f64_simt_(cos_theta, left_11, sin_theta, left_12);
    *s21 = nk_sum_two_products_f64_simt_(cos_theta, left_21, sin_theta, left_22);
    *s22 = nk_sum_two_products_f64_simt_(-sin_theta, left_21, cos_theta, left_22);
    *s31 = nk_sum_two_products_f64_simt_(cos_theta, s31_old, sin_theta, s32_old);
    *s32 = nk_sum_two_products_f64_simt_(-sin_theta, s31_old, cos_theta, s32_old);
    *s33 = s33_old;
    nk_f64_t quaternion_sines[3];
    quaternion_sines[0] = __dmul_rn(quaternion[0], sin_half);
    quaternion_sines[1] = __dmul_rn(quaternion[1], sin_half);
    quaternion_sines[2] = __dmul_rn(quaternion[2], sin_half);
    sin_half = __dmul_rn(sin_half, quaternion[3]);
    quaternion[0] = __dmul_rn(quaternion[0], cos_half), quaternion[1] = __dmul_rn(quaternion[1], cos_half);
    quaternion[2] = __dmul_rn(quaternion[2], cos_half), quaternion[3] = __dmul_rn(quaternion[3], cos_half);
    quaternion[index_z] += sin_half, quaternion[3] -= quaternion_sines[index_z];
    quaternion[index_x] += quaternion_sines[index_y], quaternion[index_y] -= quaternion_sines[index_x];
    s11_old = *s22, s21_old = *s32, s22_old = *s33;
    s31_old = *s21, s32_old = *s31, s33_old = *s11;
    *s11 = s11_old, *s21 = s21_old, *s22 = s22_old;
    *s31 = s31_old, *s32 = s32_old, *s33 = s33_old;
}

NUMKONG_DEVICE void nk_quaternion_to_mat3x3_f64_simt_(nk_f64_t const *quaternion, nk_f64_t *matrix) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    nk_f64_t const w = quaternion[3], x = quaternion[0], y = quaternion[1], z = quaternion[2];
    nk_f64_t const xx = __dmul_rn(x, x), yy = __dmul_rn(y, y), zz = __dmul_rn(z, z);
    nk_f64_t const xz = __dmul_rn(x, z), xy = __dmul_rn(x, y), yz = __dmul_rn(y, z);
    nk_f64_t const wx = __dmul_rn(w, x), wy = __dmul_rn(w, y), wz = __dmul_rn(w, z);
    matrix[0] = 1 - 2 * (yy + zz), matrix[1] = 2 * (xy - wz), matrix[2] = 2 * (xz + wy);
    matrix[3] = 2 * (xy + wz), matrix[4] = 1 - 2 * (xx + zz), matrix[5] = 2 * (yz - wx);
    matrix[6] = 2 * (xz - wy), matrix[7] = 2 * (yz + wx), matrix[8] = 1 - 2 * (xx + yy);
}

NUMKONG_DEVICE void nk_jacobi_eigenanalysis_f64_simt_(nk_f64_t *s11, nk_f64_t *s21, nk_f64_t *s22, nk_f64_t *s31,
                                                      nk_f64_t *s32, nk_f64_t *s33, nk_f64_t *quaternion) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;
    for (int iteration = 0; iteration < 16; iteration++) {
        nk_jacobi_conjugation_f64_simt_(0, 1, 2, s11, s21, s22, s31, s32, s33, quaternion);
        nk_jacobi_conjugation_f64_simt_(1, 2, 0, s11, s21, s22, s31, s32, s33, quaternion);
        nk_jacobi_conjugation_f64_simt_(2, 0, 1, s11, s21, s22, s31, s32, s33, quaternion);
        nk_f64_t const off_diagonal = __dadd_rn(__dadd_rn(__dmul_rn(*s21, *s21), __dmul_rn(*s31, *s31)),
                                                __dmul_rn(*s32, *s32));
        nk_f64_t const diagonal = __dadd_rn(__dadd_rn(__dmul_rn(*s11, *s11), __dmul_rn(*s22, *s22)),
                                            __dmul_rn(*s33, *s33));
        if (off_diagonal <= 0x1p-53 * 0x1p-53 * diagonal) break;
    }
    nk_f64_t const norm = nk_rsqrt_f64_simt_(
        nk_sum_two_products_f64_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f64_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= norm, quaternion[1] *= norm, quaternion[2] *= norm, quaternion[3] *= norm;
}

NUMKONG_DEVICE void nk_qr_givens_quaternion_f64_simt_(nk_f64_t a1, nk_f64_t a2, nk_f64_t *cos_half,
                                                      nk_f64_t *sin_half) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    nk_f64_t const epsilon = 1e-12;
    nk_f64_t const squares = __dadd_rn(__dmul_rn(a1, a1), __dmul_rn(a2, a2));
    nk_f64_t rho = __dmul_rn(squares, nk_rsqrt_f64_simt_(squares));
    rho = squares > epsilon ? rho : 0;
    *sin_half = rho > epsilon ? a2 : 0;
    nk_f64_t const absolute_a1 = a1 < 0 ? -a1 : a1;
    *cos_half = absolute_a1 + (rho > epsilon ? rho : epsilon);
    if (a1 < 0) {
        nk_f64_t const swapped = *sin_half;
        *sin_half = *cos_half, *cos_half = swapped;
    }
    nk_f64_t const w = nk_rsqrt_f64_simt_(__dadd_rn(__dmul_rn(*cos_half, *cos_half), __dmul_rn(*sin_half, *sin_half)));
    *cos_half = __dmul_rn(*cos_half, w), *sin_half = __dmul_rn(*sin_half, w);
}

NUMKONG_DEVICE void nk_negating_swap_f64_simt_(int condition, nk_f64_t *x, nk_f64_t *y) {
    nk_f64_t const negated = -*x;
    *x = condition ? *y : *x;
    *y = condition ? negated : *y;
}

NUMKONG_DEVICE void nk_sort_singular_values_f64_simt_(nk_f64_t *b, nk_f64_t *v) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    nk_f64_t norm_0 = __dadd_rn(__dadd_rn(__dmul_rn(b[0], b[0]), __dmul_rn(b[3], b[3])), __dmul_rn(b[6], b[6]));
    nk_f64_t norm_1 = __dadd_rn(__dadd_rn(__dmul_rn(b[1], b[1]), __dmul_rn(b[4], b[4])), __dmul_rn(b[7], b[7]));
    nk_f64_t norm_2 = __dadd_rn(__dadd_rn(__dmul_rn(b[2], b[2]), __dmul_rn(b[5], b[5])), __dmul_rn(b[8], b[8]));
    int swap = norm_0 < norm_1;
    for (int row = 0; row != 9; row += 3)
        nk_negating_swap_f64_simt_(swap, &b[row], &b[row + 1]), nk_negating_swap_f64_simt_(swap, &v[row], &v[row + 1]);
    if (swap) {
        nk_f64_t const kept = norm_0;
        norm_0 = norm_1, norm_1 = kept;
    }
    swap = norm_0 < norm_2;
    for (int row = 0; row != 9; row += 3)
        nk_negating_swap_f64_simt_(swap, &b[row], &b[row + 2]), nk_negating_swap_f64_simt_(swap, &v[row], &v[row + 2]);
    if (swap) {
        nk_f64_t const kept = norm_0;
        norm_0 = norm_2, norm_2 = kept;
    }
    swap = norm_1 < norm_2;
    for (int row = 0; row != 9; row += 3)
        nk_negating_swap_f64_simt_(swap, &b[row + 1], &b[row + 2]),
            nk_negating_swap_f64_simt_(swap, &v[row + 1], &v[row + 2]);
}

NUMKONG_DEVICE void nk_qr_orthogonal_factor_f64_simt_(nk_f64_t const *input, nk_f64_t *q) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    nk_f64_t cos_half_1, sin_half_1, cos_half_2, sin_half_2, cos_half_3, sin_half_3, cos_theta, sin_theta;
    // Sums and differences of products round on their own, as they do in serial
    nk_qr_givens_quaternion_f64_simt_(input[0], input[3], &cos_half_1, &sin_half_1);
    cos_theta = __dsub_rn(1, 2 * sin_half_1 * sin_half_1);
    sin_theta = 2 * cos_half_1 * sin_half_1;
    nk_f64_t const rotated_1 = __dadd_rn(cos_theta * input[1], sin_theta * input[4]);
    nk_f64_t const rotated_4 = __dadd_rn(-sin_theta * input[1], cos_theta * input[4]);
    nk_f64_t const rotated_7 = input[7];
    nk_qr_givens_quaternion_f64_simt_(__dadd_rn(input[0] * cos_theta, sin_theta * input[3]), input[6], &cos_half_2,
                                      &sin_half_2);
    cos_theta = __dsub_rn(1, 2 * sin_half_2 * sin_half_2);
    sin_theta = 2 * cos_half_2 * sin_half_2;
    nk_f64_t const remaining_7 = __dadd_rn(-sin_theta * rotated_1, cos_theta * rotated_7);
    nk_qr_givens_quaternion_f64_simt_(rotated_4, remaining_7, &cos_half_3, &sin_half_3);
    nk_f64_t const sin_half_1_squared = sin_half_1 * sin_half_1;
    nk_f64_t const sin_half_2_squared = sin_half_2 * sin_half_2;
    nk_f64_t const sin_half_3_squared = sin_half_3 * sin_half_3;
    q[0] = (-1 + 2 * sin_half_1_squared) * (-1 + 2 * sin_half_2_squared);
    q[1] = __dadd_rn(4 * cos_half_2 * cos_half_3 * (-1 + 2 * sin_half_1_squared) * sin_half_2 * sin_half_3,
                     2 * cos_half_1 * sin_half_1 * (-1 + 2 * sin_half_3_squared));
    q[2] = __dsub_rn(4 * cos_half_1 * cos_half_3 * sin_half_1 * sin_half_3,
                     2 * cos_half_2 * (-1 + 2 * sin_half_1_squared) * sin_half_2 * (-1 + 2 * sin_half_3_squared));
    q[3] = 2 * cos_half_1 * sin_half_1 * (1 - 2 * sin_half_2_squared);
    q[4] = __dadd_rn(-8 * cos_half_1 * cos_half_2 * cos_half_3 * sin_half_1 * sin_half_2 * sin_half_3,
                     (-1 + 2 * sin_half_1_squared) * (-1 + 2 * sin_half_3_squared));
    q[5] = __dadd_rn(-2 * cos_half_3 * sin_half_3,
                     4 * sin_half_1 *
                         __dadd_rn(cos_half_3 * sin_half_1 * sin_half_3,
                                   cos_half_1 * cos_half_2 * sin_half_2 * (-1 + 2 * sin_half_3_squared)));
    q[6] = 2 * cos_half_2 * sin_half_2;
    q[7] = 2 * cos_half_3 * (1 - 2 * sin_half_2_squared) * sin_half_3;
    q[8] = (-1 + 2 * sin_half_2_squared) * (-1 + 2 * sin_half_3_squared);
}

/** The McAdams SVD of @c nk_svd3x3_f64_serial_ : left factor, singular values on the diagonal
 *  positions, and right factor of the row-major @p a . */
NUMKONG_DEVICE void nk_svd3x3_f64_simt_(nk_f64_t const *input, nk_f64_t *svd_left, nk_f64_t *svd_diagonal,
                                        nk_f64_t *svd_right) {
    // Past 2²⁵³ Jacobi's squares of Aᵀ × A overflow, so A shrinks by a power of two, as in serial
    nk_f64_t scaled[9], largest = 0, shrink = 1;
    for (int cell = 0; cell != 9; ++cell) {
        nk_f64_t const magnitude = input[cell] < 0 ? -input[cell] : input[cell];
        largest = magnitude > largest ? magnitude : largest;
    }
    while (largest * shrink > 0x1p253) shrink *= 0x1p-16;
    nk_f64_t const *a = input;
    if (shrink != 1) {
        for (int cell = 0; cell != 9; ++cell) scaled[cell] = input[cell] * shrink;
        a = scaled;
    }
    nk_f64_t ata[9], quaternion[4], product[9];
    for (int row = 0; row != 3; ++row)
        for (int column = row; column != 3; ++column)
            ata[row * 3 + column] = nk_sum_three_products_f64_simt_(a[row], a[column], a[3 + row], a[3 + column],
                                                                    a[6 + row], a[6 + column]);
    ata[3] = ata[1], ata[6] = ata[2], ata[7] = ata[5];
    nk_jacobi_eigenanalysis_f64_simt_(&ata[0], &ata[1], &ata[4], &ata[2], &ata[5], &ata[8], quaternion);
    nk_quaternion_to_mat3x3_f64_simt_(quaternion, svd_right);
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            product[row * 3 + column] = nk_sum_three_products_f64_simt_(a[row * 3], svd_right[column], a[row * 3 + 1],
                                                                        svd_right[3 + column], a[row * 3 + 2],
                                                                        svd_right[6 + column]);
    nk_sort_singular_values_f64_simt_(product, svd_right);
    nk_f64_t const squared_0 = nk_sum_three_products_f64_simt_(product[0], product[0], product[3], product[3],
                                                               product[6], product[6]);
    nk_f64_t const squared_1 = nk_sum_three_products_f64_simt_(product[1], product[1], product[4], product[4],
                                                               product[7], product[7]);
    nk_f64_t const squared_2 = nk_sum_three_products_f64_simt_(product[2], product[2], product[5], product[5],
                                                               product[8], product[8]);
    nk_qr_orthogonal_factor_f64_simt_(product, svd_left);
    svd_diagonal[0] = nk_sqrt_f64_simt_(squared_0) / shrink;
    svd_diagonal[4] = nk_sqrt_f64_simt_(squared_1) / shrink;
    svd_diagonal[8] = nk_sqrt_f64_simt_(squared_2) / shrink;
}

NUMKONG_DEVICE nk_f64_t nk_det3x3_f64_simt_(nk_f64_t const *m) {
#pragma clang fp contract(off) // HIP's `__dmul_rn` would fuse with a following sum
    return __dadd_rn(__dsub_rn(m[0] * __dsub_rn(m[4] * m[8], m[5] * m[7]), m[1] * __dsub_rn(m[3] * m[8], m[5] * m[6])),
                     m[2] * __dsub_rn(m[3] * m[7], m[4] * m[6]));
}

/** V × Uᵀ from the SVD factors, as @c nk_rotation_from_svd_f64_serial_ sums it. */
NUMKONG_DEVICE void nk_rotation_from_svd_f64_simt_(nk_f64_t const *svd_left, nk_f64_t const *svd_right,
                                                   nk_f64_t *rotation) {
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            rotation[row * 3 + column] = nk_sum_three_products_f64_simt_(
                svd_right[row * 3], svd_left[column * 3], svd_right[row * 3 + 1], svd_left[column * 3 + 1],
                svd_right[row * 3 + 2], svd_left[column * 3 + 2]);
}

#pragma endregion SVD F64

#pragma region SVD F32

NUMKONG_DEVICE void nk_approximate_givens_quaternion_f32_simt_(nk_f32_t a11, nk_f32_t a12, nk_f32_t a22,
                                                               nk_f32_t *cos_half, nk_f32_t *sin_half) {
    *cos_half = 2 * (a11 - a22), *sin_half = a12;
    int const use_givens = 5.828427124f * (*sin_half) * (*sin_half) < (*cos_half) * (*cos_half);
    nk_f32_t const w = nk_rsqrt_f32_simt_(nk_sum_two_products_f32_simt_(*cos_half, *cos_half, *sin_half, *sin_half));
    *cos_half = use_givens ? w * (*cos_half) : 0.923879532f;
    *sin_half = use_givens ? w * (*sin_half) : 0.3826834323f;
}

NUMKONG_DEVICE void nk_jacobi_conjugation_f32_simt_(int index_x, int index_y, int index_z, nk_f32_t *s11, nk_f32_t *s21,
                                                    nk_f32_t *s22, nk_f32_t *s31, nk_f32_t *s32, nk_f32_t *s33,
                                                    nk_f32_t *quaternion) {
    nk_f32_t cos_half, sin_half;
    nk_approximate_givens_quaternion_f32_simt_(*s11, *s21, *s22, &cos_half, &sin_half);
    nk_f32_t const scale = nk_sum_two_products_f32_simt_(cos_half, cos_half, sin_half, sin_half);
    nk_f32_t const cos_theta = nk_sum_two_products_f32_simt_(cos_half, cos_half, -sin_half, sin_half) / scale;
    nk_f32_t const sin_theta = (2 * sin_half * cos_half) / scale;
    nk_f32_t s11_old = *s11, s21_old = *s21, s22_old = *s22;
    nk_f32_t s31_old = *s31, s32_old = *s32, s33_old = *s33;
    nk_f32_t const left_11 = nk_sum_two_products_f32_simt_(cos_theta, s11_old, sin_theta, s21_old);
    nk_f32_t const left_12 = nk_sum_two_products_f32_simt_(cos_theta, s21_old, sin_theta, s22_old);
    nk_f32_t const left_21 = nk_sum_two_products_f32_simt_(-sin_theta, s11_old, cos_theta, s21_old);
    nk_f32_t const left_22 = nk_sum_two_products_f32_simt_(-sin_theta, s21_old, cos_theta, s22_old);
    *s11 = nk_sum_two_products_f32_simt_(cos_theta, left_11, sin_theta, left_12);
    *s21 = nk_sum_two_products_f32_simt_(cos_theta, left_21, sin_theta, left_22);
    *s22 = nk_sum_two_products_f32_simt_(-sin_theta, left_21, cos_theta, left_22);
    *s31 = nk_sum_two_products_f32_simt_(cos_theta, s31_old, sin_theta, s32_old);
    *s32 = nk_sum_two_products_f32_simt_(-sin_theta, s31_old, cos_theta, s32_old);
    *s33 = s33_old;
    nk_f32_t quaternion_sines[3];
    quaternion_sines[0] = quaternion[0] * sin_half;
    quaternion_sines[1] = quaternion[1] * sin_half;
    quaternion_sines[2] = quaternion[2] * sin_half;
    sin_half *= quaternion[3];
    quaternion[0] *= cos_half, quaternion[1] *= cos_half;
    quaternion[2] *= cos_half, quaternion[3] *= cos_half;
    quaternion[index_z] += sin_half, quaternion[3] -= quaternion_sines[index_z];
    quaternion[index_x] += quaternion_sines[index_y], quaternion[index_y] -= quaternion_sines[index_x];
    s11_old = *s22, s21_old = *s32, s22_old = *s33;
    s31_old = *s21, s32_old = *s31, s33_old = *s11;
    *s11 = s11_old, *s21 = s21_old, *s22 = s22_old;
    *s31 = s31_old, *s32 = s32_old, *s33 = s33_old;
}

NUMKONG_DEVICE void nk_quaternion_to_mat3x3_f32_simt_(nk_f32_t const *quaternion, nk_f32_t *matrix) {
    nk_f32_t const w = quaternion[3], x = quaternion[0], y = quaternion[1], z = quaternion[2];
    nk_f32_t const xx = x * x, yy = y * y, zz = z * z, xz = x * z, xy = x * y, yz = y * z;
    nk_f32_t const wx = w * x, wy = w * y, wz = w * z;
    matrix[0] = 1 - 2 * (yy + zz), matrix[1] = 2 * (xy - wz), matrix[2] = 2 * (xz + wy);
    matrix[3] = 2 * (xy + wz), matrix[4] = 1 - 2 * (xx + zz), matrix[5] = 2 * (yz - wx);
    matrix[6] = 2 * (xz - wy), matrix[7] = 2 * (yz + wx), matrix[8] = 1 - 2 * (xx + yy);
}

NUMKONG_DEVICE void nk_jacobi_eigenanalysis_f32_simt_(nk_f32_t *s11, nk_f32_t *s21, nk_f32_t *s22, nk_f32_t *s31,
                                                      nk_f32_t *s32, nk_f32_t *s33, nk_f32_t *quaternion) {
    quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;
    for (int iteration = 0; iteration < 16; iteration++) {
        nk_jacobi_conjugation_f32_simt_(0, 1, 2, s11, s21, s22, s31, s32, s33, quaternion);
        nk_jacobi_conjugation_f32_simt_(1, 2, 0, s11, s21, s22, s31, s32, s33, quaternion);
        nk_jacobi_conjugation_f32_simt_(2, 0, 1, s11, s21, s22, s31, s32, s33, quaternion);
        nk_f32_t const off_diagonal = *s21 * *s21 + *s31 * *s31 + *s32 * *s32;
        nk_f32_t const diagonal = *s11 * *s11 + *s22 * *s22 + *s33 * *s33;
        if (off_diagonal <= 0x1p-24f * 0x1p-24f * diagonal) break;
    }
    nk_f32_t const norm = nk_rsqrt_f32_simt_(
        nk_sum_two_products_f32_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= norm, quaternion[1] *= norm, quaternion[2] *= norm, quaternion[3] *= norm;
}

NUMKONG_DEVICE void nk_qr_givens_quaternion_f32_simt_(nk_f32_t a1, nk_f32_t a2, nk_f32_t *cos_half,
                                                      nk_f32_t *sin_half) {
    nk_f32_t const epsilon = 1e-6f;
    nk_f32_t const squares = a1 * a1 + a2 * a2;
    nk_f32_t rho = squares * nk_rsqrt_f32_simt_(squares);
    rho = squares > epsilon ? rho : 0;
    *sin_half = rho > epsilon ? a2 : 0;
    nk_f32_t const absolute_a1 = a1 < 0 ? -a1 : a1;
    *cos_half = absolute_a1 + (rho > epsilon ? rho : epsilon);
    if (a1 < 0) {
        nk_f32_t const swapped = *sin_half;
        *sin_half = *cos_half, *cos_half = swapped;
    }
    nk_f32_t const w = nk_rsqrt_f32_simt_((*cos_half) * (*cos_half) + (*sin_half) * (*sin_half));
    *cos_half *= w, *sin_half *= w;
}

NUMKONG_DEVICE void nk_negating_swap_f32_simt_(int condition, nk_f32_t *x, nk_f32_t *y) {
    nk_f32_t const negated = -*x;
    *x = condition ? *y : *x;
    *y = condition ? negated : *y;
}

NUMKONG_DEVICE void nk_sort_singular_values_f32_simt_(nk_f32_t *b, nk_f32_t *v) {
    nk_f32_t norm_0 = b[0] * b[0] + b[3] * b[3] + b[6] * b[6];
    nk_f32_t norm_1 = b[1] * b[1] + b[4] * b[4] + b[7] * b[7];
    nk_f32_t norm_2 = b[2] * b[2] + b[5] * b[5] + b[8] * b[8];
    int swap = norm_0 < norm_1;
    for (int row = 0; row != 9; row += 3)
        nk_negating_swap_f32_simt_(swap, &b[row], &b[row + 1]), nk_negating_swap_f32_simt_(swap, &v[row], &v[row + 1]);
    if (swap) {
        nk_f32_t const kept = norm_0;
        norm_0 = norm_1, norm_1 = kept;
    }
    swap = norm_0 < norm_2;
    for (int row = 0; row != 9; row += 3)
        nk_negating_swap_f32_simt_(swap, &b[row], &b[row + 2]), nk_negating_swap_f32_simt_(swap, &v[row], &v[row + 2]);
    if (swap) {
        nk_f32_t const kept = norm_0;
        norm_0 = norm_2, norm_2 = kept;
    }
    swap = norm_1 < norm_2;
    for (int row = 0; row != 9; row += 3)
        nk_negating_swap_f32_simt_(swap, &b[row + 1], &b[row + 2]),
            nk_negating_swap_f32_simt_(swap, &v[row + 1], &v[row + 2]);
}

NUMKONG_DEVICE void nk_qr_orthogonal_factor_f32_simt_(nk_f32_t const *input, nk_f32_t *q) {
    nk_f32_t cos_half_1, sin_half_1, cos_half_2, sin_half_2, cos_half_3, sin_half_3, cos_theta, sin_theta;
    nk_qr_givens_quaternion_f32_simt_(input[0], input[3], &cos_half_1, &sin_half_1);
    cos_theta = 1 - 2 * sin_half_1 * sin_half_1;
    sin_theta = 2 * cos_half_1 * sin_half_1;
    nk_f32_t const rotated_1 = cos_theta * input[1] + sin_theta * input[4];
    nk_f32_t const rotated_4 = -sin_theta * input[1] + cos_theta * input[4];
    nk_f32_t const rotated_7 = input[7];
    nk_qr_givens_quaternion_f32_simt_(input[0] * cos_theta + sin_theta * input[3], input[6], &cos_half_2, &sin_half_2);
    cos_theta = 1 - 2 * sin_half_2 * sin_half_2;
    sin_theta = 2 * cos_half_2 * sin_half_2;
    nk_f32_t const remaining_7 = -sin_theta * rotated_1 + cos_theta * rotated_7;
    nk_qr_givens_quaternion_f32_simt_(rotated_4, remaining_7, &cos_half_3, &sin_half_3);
    nk_f32_t const sin_half_1_squared = sin_half_1 * sin_half_1;
    nk_f32_t const sin_half_2_squared = sin_half_2 * sin_half_2;
    nk_f32_t const sin_half_3_squared = sin_half_3 * sin_half_3;
    q[0] = (-1 + 2 * sin_half_1_squared) * (-1 + 2 * sin_half_2_squared);
    q[1] = 4 * cos_half_2 * cos_half_3 * (-1 + 2 * sin_half_1_squared) * sin_half_2 * sin_half_3 +
           2 * cos_half_1 * sin_half_1 * (-1 + 2 * sin_half_3_squared);
    q[2] = 4 * cos_half_1 * cos_half_3 * sin_half_1 * sin_half_3 -
           2 * cos_half_2 * (-1 + 2 * sin_half_1_squared) * sin_half_2 * (-1 + 2 * sin_half_3_squared);
    q[3] = 2 * cos_half_1 * sin_half_1 * (1 - 2 * sin_half_2_squared);
    q[4] = -8 * cos_half_1 * cos_half_2 * cos_half_3 * sin_half_1 * sin_half_2 * sin_half_3 +
           (-1 + 2 * sin_half_1_squared) * (-1 + 2 * sin_half_3_squared);
    q[5] = -2 * cos_half_3 * sin_half_3 + 4 * sin_half_1 *
                                              (cos_half_3 * sin_half_1 * sin_half_3 +
                                               cos_half_1 * cos_half_2 * sin_half_2 * (-1 + 2 * sin_half_3_squared));
    q[6] = 2 * cos_half_2 * sin_half_2;
    q[7] = 2 * cos_half_3 * (1 - 2 * sin_half_2_squared) * sin_half_3;
    q[8] = (-1 + 2 * sin_half_2_squared) * (-1 + 2 * sin_half_3_squared);
}

/** The McAdams SVD of @c nk_svd3x3_f32_serial_ : left factor, singular values on the diagonal
 *  positions, and right factor of the row-major @p a . */
NUMKONG_DEVICE void nk_svd3x3_f32_simt_(nk_f32_t const *input, nk_f32_t *svd_left, nk_f32_t *svd_diagonal,
                                        nk_f32_t *svd_right) {
    // Past 2²⁹ Jacobi's squares of Aᵀ × A overflow, so A shrinks by a power of two, as in serial
    nk_f32_t scaled[9], largest = 0, shrink = 1;
    for (int cell = 0; cell != 9; ++cell) {
        nk_f32_t const magnitude = input[cell] < 0 ? -input[cell] : input[cell];
        largest = magnitude > largest ? magnitude : largest;
    }
    while (largest * shrink > 0x1p29f) shrink *= 0x1p-16f;
    nk_f32_t const *a = input;
    if (shrink != 1) {
        for (int cell = 0; cell != 9; ++cell) scaled[cell] = input[cell] * shrink;
        a = scaled;
    }
    nk_f32_t ata[9], quaternion[4], product[9];
    for (int row = 0; row != 3; ++row)
        for (int column = row; column != 3; ++column)
            ata[row * 3 + column] = nk_sum_three_products_f32_simt_(a[row], a[column], a[3 + row], a[3 + column],
                                                                    a[6 + row], a[6 + column]);
    ata[3] = ata[1], ata[6] = ata[2], ata[7] = ata[5];
    nk_jacobi_eigenanalysis_f32_simt_(&ata[0], &ata[1], &ata[4], &ata[2], &ata[5], &ata[8], quaternion);
    nk_quaternion_to_mat3x3_f32_simt_(quaternion, svd_right);
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            product[row * 3 + column] = nk_sum_three_products_f32_simt_(a[row * 3], svd_right[column], a[row * 3 + 1],
                                                                        svd_right[3 + column], a[row * 3 + 2],
                                                                        svd_right[6 + column]);
    nk_sort_singular_values_f32_simt_(product, svd_right);
    nk_f32_t const squared_0 = product[0] * product[0] + product[3] * product[3] + product[6] * product[6];
    nk_f32_t const squared_1 = product[1] * product[1] + product[4] * product[4] + product[7] * product[7];
    nk_f32_t const squared_2 = product[2] * product[2] + product[5] * product[5] + product[8] * product[8];
    nk_qr_orthogonal_factor_f32_simt_(product, svd_left);
    svd_diagonal[0] = nk_sqrt_f32_simt_(squared_0) / shrink;
    svd_diagonal[4] = nk_sqrt_f32_simt_(squared_1) / shrink;
    svd_diagonal[8] = nk_sqrt_f32_simt_(squared_2) / shrink;
}

NUMKONG_DEVICE nk_f32_t nk_det3x3_f32_simt_(nk_f32_t const *m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

NUMKONG_DEVICE void nk_rotation_from_svd_f32_simt_(nk_f32_t const *svd_left, nk_f32_t const *svd_right,
                                                   nk_f32_t *rotation) {
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            rotation[row * 3 + column] = nk_sum_three_products_f32_simt_(
                svd_right[row * 3], svd_left[column * 3], svd_right[row * 3 + 1], svd_left[column * 3 + 1],
                svd_right[row * 3 + 2], svd_left[column * 3 + 2]);
}

#pragma endregion SVD F32

#pragma region Dynamic Programs

/** The warp barrier of the vendor including this file, which also orders the lanes' writes to
 *  the scratch. */
NUMKONG_DEVICE void nk_alignments_warp_sync_simt_(void) {
#if defined(__HIP__)
    nk_alignments_warp_sync_rocm_();
#else
    nk_alignments_warp_sync_cuda_();
#endif
}

enum {

    /** Threads of the one block each call runs on. */
    nk_alignments_lanes_simt_k = 32,

    /** The f64 shared values a block takes: two parities of each lane's value, upper gap and their
     *  compensations, or a lane's 9 sums and their compensations for the reductions. */
    nk_alignments_shared_values_simt_k = 18 * 32,

    /** The step a cell records when it comes from its diagonal, as @c serial.h numbers it. */
    nk_alignments_diagonal_simt_k = 1,

    /** The step a cell records when it comes from the cell above it. */
    nk_alignments_up_simt_k = 2,

    /** The step a cell records when it comes from the cell on its left. */
    nk_alignments_left_simt_k = 3,

    /** The bit a cell sets when its row gap extends the one on its left. */
    nk_alignments_left_extends_simt_k = 4,

    /** The bit a cell sets when its column gap extends the one above it. */
    nk_alignments_up_extends_simt_k = 8,
};

/** One alignment or warping call, as its entry takes it. */
typedef struct nk_alignments_problem_simt_t {
    void const *matrix;
    nk_size_t rows, columns, stride;
    nk_u32_t const *band_begins, *band_ends;
    nk_u32_t *path_rows, *path_columns;
    nk_size_t *path_count;
    void *workspace;
    nk_f64_t gap_open, gap_extend;
    int warping, wide;

    /** For warping over two chains instead of a matrix: their points, @c [rows,3] and
     *  @c [columns,3] of @c f64 , each cost the squared distance from a row point to the column
     *  point moved by @c fit , a row-major rotation then a shift, with @c compensated choosing the
     *  sums in place of @c wide . */
    nk_f64_t const *row_points, *column_points;
    nk_f64_t fit[12];
    int chains, compensated;
} nk_alignments_problem_simt_t;

/** A value of the programs with the compensation of its sum, zero unless compensated. */
typedef struct nk_alignments_value_simt_t {
    nk_f64_t sum, compensation;
} nk_alignments_value_simt_t;

/** The bytes of a warp's exchange area, which opens every scratch and is all superposition
 *  takes. */
NUMKONG_CONSTEXPR nk_size_t nk_alignments_exchange_bytes_simt_(void) {
    return nk_alignments_shared_values_simt_k * sizeof(nk_f64_t);
}

/** The scratch of a program, each part on a 64-byte boundary: the exchange area, two carried rows
 *  each of values, upper gaps and their compensations, the last column and last row of values,
 *  and the step bytes. */
NUMKONG_CONSTEXPR nk_size_t nk_alignments_workspace_bytes_simt_(nk_size_t rows, nk_size_t columns) {
    nk_size_t const carry_bytes = nk_size_round_up_to_multiple_((columns + 1) * sizeof(nk_f64_t), 64);
    return nk_alignments_exchange_bytes_simt_() + 8 * carry_bytes +
           nk_size_round_up_to_multiple_(rows * sizeof(nk_f64_t), 64) +
           nk_size_round_up_to_multiple_(columns * sizeof(nk_f64_t), 64) +
           nk_size_round_up_to_multiple_(rows * columns, 64);
}

/** A quiet NaN, built from its bits as device code cannot call the host's builtin. */
NUMKONG_DEVICE nk_f64_t nk_alignments_nan_simt_(void) { return __longlong_as_double(0x7FF8000000000000LL); }

/** @copydoc nk_alignments_finite_f64_serial_ */
NUMKONG_DEVICE int nk_alignments_finite_f64_simt_(nk_f64_t x) {
    return ((nk_u64_t)__double_as_longlong(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/** @copydoc nk_alignments_nan_f64_serial_ */
NUMKONG_DEVICE int nk_alignments_nan_f64_simt_(nk_f64_t x) {
    return ((nk_u64_t)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
}

/** @copydoc nk_alignments_add_serial_ */
NUMKONG_DEVICE nk_f64_t nk_alignments_add_simt_(nk_f64_t sum, nk_f64_t *compensation, nk_f64_t addend,
                                                int compensated) {
    nk_f64_t const running_sum = sum + addend;
    if (!compensated) return running_sum;
    nk_f64_t const recovered_addend = running_sum - sum;
    nk_f64_t const error = (sum - (running_sum - recovered_addend)) + (addend - recovered_addend);
    *compensation = nk_alignments_finite_f64_simt_(running_sum) ? *compensation + error : 0;
    return running_sum;
}

/** @p base plus @p addend , the compensation carried along. */
NUMKONG_DEVICE nk_alignments_value_simt_t nk_alignments_plus_simt_(nk_alignments_value_simt_t base, nk_f64_t addend,
                                                                   int compensated) {
    nk_alignments_value_simt_t result;
    result.compensation = base.compensation;
    result.sum = nk_alignments_add_simt_(base.sum, &result.compensation, addend, compensated);
    return result;
}

/** @copydoc nk_f64_compensated_sum_ */
NUMKONG_DEVICE nk_f64_t nk_alignments_total_simt_(nk_alignments_value_simt_t value) {
    nk_f64_t const total = value.sum + value.compensation;
    return nk_alignments_nan_f64_simt_(total) ? value.sum : total;
}

/** @copydoc nk_alignments_rebase_serial_ */
NUMKONG_DEVICE nk_f64_t nk_alignments_rebase_simt_(nk_f64_t largest_magnitude) {
    nk_u64_t bits = (nk_u64_t)__double_as_longlong(largest_magnitude);
    int exponent = (int)((bits >> 52) & 0x7FF);
    if (!(largest_magnitude > 0) || exponent == 0x7FF) return 1;
    if (exponent == 0) exponent = 1;
    int const inverse = 2046 - exponent;
    bits = inverse > 0 ? (nk_u64_t)inverse << 52 : 1ull << 51;
    return __longlong_as_double((long long)bits);
}

/** The cell at @p row and @p column of an @c f64 or @c f32 matrix. */
NUMKONG_DEVICE nk_f64_t nk_alignments_cell_simt_(nk_alignments_problem_simt_t const *problem, nk_size_t row,
                                                 nk_size_t column) {
    if (problem->chains) {
        nk_f64_t const *row_point = problem->row_points + row * 3, *column_point = problem->column_points + column * 3;
        nk_f64_t const *fit = problem->fit;
        nk_f64_t squares = 0;
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const delta = row_point[axis] -
                                   (fit[axis * 3] * column_point[0] + fit[axis * 3 + 1] * column_point[1] +
                                    fit[axis * 3 + 2] * column_point[2] + fit[9 + axis]);
            squares += delta * delta;
        }
        return squares;
    }
    nk_byte_t const *row_bytes = (nk_byte_t const *)problem->matrix + row * problem->stride;
    nk_f64_t const *wide_row = (nk_f64_t const *)row_bytes;
    nk_f32_t const *narrow_row = (nk_f32_t const *)row_bytes;
    return problem->wide ? wide_row[column] : (nk_f64_t)narrow_row[column];
}

/** @copydoc nk_warping_trace_serial_ */
NUMKONG_DEVICE nk_size_t nk_warping_trace_simt_(nk_u8_t const *steps, nk_size_t columns, nk_size_t row,
                                                nk_size_t column, nk_u32_t *path_rows, nk_u32_t *path_columns) {
    nk_size_t count = 0;
    for (nk_size_t row_next = row + 1, column_next = column + 1; row_next && column_next;) {
        nk_u8_t const step = steps[(row_next - 1) * columns + column_next - 1];
        path_rows[count] = (nk_u32_t)(row_next - 1), path_columns[count] = (nk_u32_t)(column_next - 1), ++count;
        if (step != nk_alignments_left_simt_k) --row_next;
        if (step != nk_alignments_up_simt_k) --column_next;
        if (row_next == 1 && column_next == 1) {
            path_rows[count] = 0, path_columns[count] = 0, ++count;
            break;
        }
    }
    for (nk_size_t front = 0, back = count; front + 1 < back; ++front, --back) {
        nk_u32_t const front_row = path_rows[front], front_column = path_columns[front];
        path_rows[front] = path_rows[back - 1], path_columns[front] = path_columns[back - 1];
        path_rows[back - 1] = front_row, path_columns[back - 1] = front_column;
    }
    return count;
}

/** @copydoc nk_alignment_trace_serial_ */
NUMKONG_DEVICE nk_size_t nk_alignment_trace_simt_(nk_u8_t const *steps, nk_size_t columns, nk_size_t row,
                                                  nk_size_t column, nk_u32_t *path_rows, nk_u32_t *path_columns) {
    nk_size_t count = 0;
    int state = nk_alignments_diagonal_simt_k;
    for (nk_size_t row_next = row + 1, column_next = column + 1; row_next && column_next;) {
        nk_u8_t const step = steps[(row_next - 1) * columns + column_next - 1];
        if (state == nk_alignments_diagonal_simt_k) state = step & 3;
        if (state == nk_alignments_diagonal_simt_k) {
            path_rows[count] = (nk_u32_t)(row_next - 1), path_columns[count] = (nk_u32_t)(column_next - 1), ++count;
            --row_next, --column_next;
        }
        else if (state == nk_alignments_left_simt_k) {
            if (!(step & nk_alignments_left_extends_simt_k)) state = nk_alignments_diagonal_simt_k;
            --column_next;
        }
        else {
            if (!(step & nk_alignments_up_extends_simt_k)) state = nk_alignments_diagonal_simt_k;
            --row_next;
        }
    }
    for (nk_size_t front = 0, back = count; front + 1 < back; ++front, --back) {
        nk_u32_t const front_row = path_rows[front], front_column = path_columns[front];
        path_rows[front] = path_rows[back - 1], path_columns[front] = path_columns[back - 1];
        path_rows[back - 1] = front_row, path_columns[back - 1] = front_column;
    }
    return count;
}

/** The NaN, band and largest-magnitude scan every lane joins, returning 1 when the program may run
 *  and leaving its rebasing power of two in @p rebase . */
NUMKONG_DEVICE int nk_alignments_scan_simt_(nk_alignments_problem_simt_t const *problem, nk_f64_t *shared,
                                            unsigned lane, nk_f64_t *rebase) {
    unsigned const lanes = nk_alignments_lanes_simt_k;
    nk_size_t const rows = problem->rows, columns = problem->columns;
    // Chains come from finite packs, whose bounded coordinates need no rebasing
    if (problem->chains) {
        *rebase = 1;
        return 1;
    }
    nk_f64_t largest = 0;
    nk_f64_t refused = nk_alignments_nan_f64_simt_(problem->gap_open) ||
                       nk_alignments_nan_f64_simt_(problem->gap_extend);
    for (nk_size_t cell = lane; cell < rows * columns; cell += lanes) {
        nk_f64_t const value = nk_alignments_cell_simt_(problem, cell / columns, cell % columns);
        nk_f64_t const magnitude = value < 0 ? -value : value;
        if (nk_alignments_nan_f64_simt_(value)) refused = 1;
        else if (magnitude > largest && magnitude < NUMKONG_F64_INF) largest = magnitude;
    }
    if (problem->band_begins)
        for (nk_size_t row = lane; row < rows; row += lanes)
            if (problem->band_begins[row] > problem->band_ends[row] || problem->band_ends[row] > columns) refused = 1;
    shared[lane] = largest, shared[lanes + lane] = refused;
    nk_alignments_warp_sync_simt_();
    if (lane == 0) {
        for (unsigned other = 1; other != lanes; ++other)
            largest = shared[other] > largest ? shared[other] : largest, refused += shared[lanes + other];
        shared[0] = largest, shared[lanes] = refused;
    }
    nk_alignments_warp_sync_simt_();
    *rebase = nk_alignments_rebase_simt_(shared[0]);
    int const runs = shared[lanes] == 0;
    nk_alignments_warp_sync_simt_();
    return runs;
}

/** Whether @p left sums to no less than @p right . */
NUMKONG_DEVICE int nk_alignments_at_least_simt_(nk_alignments_value_simt_t left, nk_alignments_value_simt_t right) {
    return left.sum + left.compensation >= right.sum + right.compensation;
}

/** One warping cell from its three neighbours, as @c nk_warping_row_serial_ chooses and adds. */
NUMKONG_DEVICE nk_alignments_value_simt_t nk_warping_cell_simt_(nk_f64_t score, nk_alignments_value_simt_t diagonal,
                                                                nk_alignments_value_simt_t left,
                                                                nk_alignments_value_simt_t up, int compensated,
                                                                nk_u8_t *step) {
    nk_alignments_value_simt_t chosen;
    if (nk_alignments_at_least_simt_(left, diagonal) && nk_alignments_at_least_simt_(up, diagonal))
        chosen = diagonal, *step = nk_alignments_diagonal_simt_k;
    else if (nk_alignments_at_least_simt_(up, left)) chosen = left, *step = nk_alignments_left_simt_k;
    else chosen = up, *step = nk_alignments_up_simt_k;
    return nk_alignments_plus_simt_(chosen, score, compensated);
}

/** One alignment cell by Gotoh's three states, as @c nk_alignment_row_serial_ chooses and adds,
 *  updating the row's gap @p left_gap and leaving the column's gap in @p up_gap . */
NUMKONG_DEVICE nk_alignments_value_simt_t nk_alignment_cell_simt_(
    nk_alignments_problem_simt_t const *problem, nk_f64_t score, nk_alignments_value_simt_t diagonal,
    nk_alignments_value_simt_t left, nk_alignments_value_simt_t *left_gap, nk_alignments_value_simt_t up,
    nk_alignments_value_simt_t above_gap, nk_alignments_value_simt_t *up_gap, nk_u8_t *step) {
    int const compensated = problem->wide;
    *step = 0;
    nk_alignments_value_simt_t const left_open = nk_alignments_plus_simt_(left, -problem->gap_open, compensated);
    nk_alignments_value_simt_t const left_extend = nk_alignments_plus_simt_(*left_gap, -problem->gap_extend,
                                                                            compensated);
    if (nk_alignments_at_least_simt_(left_open, left_extend)) *left_gap = left_open;
    else *left_gap = left_extend, *step |= nk_alignments_left_extends_simt_k;
    nk_alignments_value_simt_t const up_open = nk_alignments_plus_simt_(up, -problem->gap_open, compensated);
    nk_alignments_value_simt_t const up_extend = nk_alignments_plus_simt_(above_gap, -problem->gap_extend, compensated);
    if (nk_alignments_at_least_simt_(up_open, up_extend)) *up_gap = up_open;
    else *up_gap = up_extend, *step |= nk_alignments_up_extends_simt_k;
    nk_alignments_value_simt_t matched = diagonal;
    if (diagonal.sum != -NUMKONG_F64_INF) matched = nk_alignments_plus_simt_(diagonal, score, compensated);
    if (nk_alignments_at_least_simt_(matched, *left_gap) && nk_alignments_at_least_simt_(matched, *up_gap)) {
        *step |= nk_alignments_diagonal_simt_k;
        return matched;
    }
    if (nk_alignments_at_least_simt_(*left_gap, *up_gap)) {
        *step |= nk_alignments_left_simt_k;
        return *left_gap;
    }
    *step |= nk_alignments_up_simt_k;
    return *up_gap;
}

/** Runs one alignment or warping call on a warp's @c nk_alignments_lanes_simt_k lanes, each
 *  passing its @p lane , over the scratch @p problem names. Returns the result on every lane, and
 *  lane 0 writes the path and its count. */
NUMKONG_DEVICE nk_f64_t nk_alignments_warp_simt_(nk_alignments_problem_simt_t const *problem, unsigned lane) {
    nk_f64_t *shared = (nk_f64_t *)problem->workspace;
    unsigned const lanes = nk_alignments_lanes_simt_k;
    nk_size_t const rows = problem->rows, columns = problem->columns;
    int const warping = problem->warping, compensated = problem->chains ? problem->compensated : problem->wide;
    nk_f64_t rebase;
    if (!nk_alignments_scan_simt_(problem, shared, lane, &rebase)) {
        if (lane == 0) *problem->path_count = 0;
        return nk_alignments_nan_simt_();
    }
    if (!rows || !columns) {
        if (lane == 0) *problem->path_count = 0;
        return warping ? NUMKONG_F64_INF : 0;
    }
    nk_alignments_value_simt_t const outside = {warping ? NUMKONG_F64_INF : -NUMKONG_F64_INF, 0};
    nk_alignments_value_simt_t const virtual_column = {warping ? NUMKONG_F64_INF : 0, 0};
    nk_alignments_value_simt_t const no_gap = {-NUMKONG_F64_INF, 0};
    nk_size_t const carry_stride = nk_size_round_up_to_multiple_((columns + 1) * sizeof(nk_f64_t), 64) /
                                   sizeof(nk_f64_t);
    // Carried rows by parity: values, their compensations, upper gaps, their compensations
    nk_f64_t *carries = shared + nk_alignments_shared_values_simt_k;
    nk_f64_t *last_column = carries + 8 * carry_stride;
    nk_f64_t *last_row = last_column + nk_size_round_up_to_multiple_(rows * sizeof(nk_f64_t), 64) / sizeof(nk_f64_t);
    nk_u8_t *steps = (nk_u8_t *)(last_row +
                                 nk_size_round_up_to_multiple_(columns * sizeof(nk_f64_t), 64) / sizeof(nk_f64_t));
    // The virtual row above the first: zeros for an alignment, the anchor alone for warping
    for (nk_size_t index = lane; index <= columns; index += lanes) {
        carries[index] = warping ? (index ? NUMKONG_F64_INF : 0) : 0, carries[2 * carry_stride + index] = 0;
        carries[4 * carry_stride + index] = -NUMKONG_F64_INF, carries[6 * carry_stride + index] = 0;
    }
    nk_alignments_problem_simt_t rebased = *problem;
    rebased.gap_open = problem->gap_open * rebase, rebased.gap_extend = problem->gap_extend * rebase;
    nk_alignments_warp_sync_simt_();
    for (nk_size_t band = 0; band * lanes < rows; ++band) {
        nk_size_t const row = band * lanes + lane;
        nk_size_t const read = band & 1, write = read ^ 1;
        nk_size_t const begin = row < rows && problem->band_begins ? problem->band_begins[row] : 0;
        nk_size_t const end = row < rows ? (problem->band_ends ? problem->band_ends[row] : columns) : 0;
        nk_alignments_value_simt_t left = virtual_column, left_gap = no_gap, up_before = virtual_column;
        for (nk_size_t sweep = 0; sweep != columns + lanes; ++sweep) {
            // Lane t reaches column sweep − t − 1, the first sweep handing out the virtual column
            long long const column = (long long)sweep - (long long)lane - 1;
            unsigned const parity = (unsigned)(sweep & 1);
            // Load neighbours of live columns alone, never an unwritten exchange or a dead carry
            nk_alignments_value_simt_t up = outside, above_gap = no_gap, diagonal = up_before;
            if (lane == 0 && column >= 0 && (nk_size_t)column < columns) {
                nk_size_t const index = (nk_size_t)column;
                up.sum = carries[read * carry_stride + index + 1];
                up.compensation = carries[(2 + read) * carry_stride + index + 1];
                above_gap.sum = carries[(4 + read) * carry_stride + index + 1];
                above_gap.compensation = carries[(6 + read) * carry_stride + index + 1];
                diagonal.sum = carries[read * carry_stride + index];
                diagonal.compensation = carries[(2 + read) * carry_stride + index];
            }
            else if (lane != 0 && column >= -1 && column < (long long)columns) {
                unsigned const slot = (parity ^ 1) * lanes + lane - 1;
                up.sum = shared[slot], up.compensation = shared[2 * lanes + slot];
                above_gap.sum = shared[4 * lanes + slot], above_gap.compensation = shared[6 * lanes + slot];
            }
            nk_size_t const cell = (nk_size_t)column;
            int const reached = row < rows && column >= 0 && cell < columns;
            nk_alignments_value_simt_t value = outside, up_gap = no_gap;
            if (column == -1) value = virtual_column, left_gap = no_gap;
            else if (reached && cell >= begin && cell < end) {
                nk_u8_t step;
                nk_f64_t const score = nk_alignments_cell_simt_(problem, row, cell) * rebase;
                value = warping ? nk_warping_cell_simt_(score, diagonal, left, up, compensated, &step)
                                : nk_alignment_cell_simt_(&rebased, score, diagonal, left, &left_gap, up, above_gap,
                                                          &up_gap, &step);
                steps[row * columns + cell] = step;
            }
            else if (reached) left_gap = no_gap;
            if (reached && cell + 1 == columns) last_column[row] = nk_alignments_total_simt_(value);
            if (reached && row + 1 == rows) last_row[cell] = nk_alignments_total_simt_(value);
            if (lane + 1 == lanes && column >= -1 && column < (long long)columns) {
                nk_size_t const index = (nk_size_t)(column + 1);
                carries[write * carry_stride + index] = value.sum;
                carries[(2 + write) * carry_stride + index] = value.compensation;
                carries[(4 + write) * carry_stride + index] = up_gap.sum;
                carries[(6 + write) * carry_stride + index] = up_gap.compensation;
            }
            unsigned const slot = parity * lanes + lane;
            shared[slot] = value.sum, shared[2 * lanes + slot] = value.compensation;
            shared[4 * lanes + slot] = up_gap.sum, shared[6 * lanes + slot] = up_gap.compensation;
            if (column >= -1) left = value;
            up_before = up;
            nk_alignments_warp_sync_simt_();
        }
    }
    // Lane 0 walks the path while every lane reads the result from the last column and row
    if (warping) {
        nk_f64_t const total = last_column[rows - 1];
        if (lane == 0)
            *problem->path_count = total == NUMKONG_F64_INF || nk_alignments_nan_f64_simt_(total)
                                       ? 0
                                       : nk_warping_trace_simt_(steps, columns, rows - 1, columns - 1,
                                                                problem->path_rows, problem->path_columns);
        nk_alignments_warp_sync_simt_();
        return total / rebase;
    }
    nk_f64_t best = 0;
    nk_size_t best_row = rows, best_column = columns;
    for (nk_size_t row = 0; row != rows; ++row)
        if (last_column[row] > best) best = last_column[row], best_row = row, best_column = columns - 1;
    for (nk_size_t column = 0; column != columns; ++column)
        if (last_row[column] > best) best = last_row[column], best_row = rows - 1, best_column = column;
    if (lane == 0)
        *problem->path_count = best_row == rows ? 0
                                                : nk_alignment_trace_simt_(steps, columns, best_row, best_column,
                                                                           problem->path_rows, problem->path_columns);
    nk_alignments_warp_sync_simt_();
    return best / rebase;
}

#pragma endregion Dynamic Programs

#pragma region Superposition

/** One superposition call, as its entry takes it. */
typedef struct nk_superposition_problem_simt_t {
    void const *a_points, *b_points;
    nk_size_t a_count, b_count, pairs;
    nk_u32_t const *pairs_a, *pairs_b;
    nk_f64_t *rotation, *translation, *rmsd;
    int wide, compensated;
} nk_superposition_problem_simt_t;

NUMKONG_DEVICE nk_f64_t nk_superposition_coordinate_simt_(void const *points, int wide, nk_size_t index, int axis) {
    nk_f64_t const *wide_points = (nk_f64_t const *)points;
    nk_f32_t const *narrow_points = (nk_f32_t const *)points;
    return wide ? wide_points[index * 3 + axis] : (nk_f64_t)narrow_points[index * 3 + axis];
}

/** Sums @p count values of every lane in the exchange area @p shared , lane after lane with their
 *  compensations, and hands the totals back to every lane in @p sums . */
NUMKONG_DEVICE void nk_superposition_reduce_simt_(nk_f64_t *shared, nk_f64_t const *values,
                                                  nk_f64_t const *compensations, int count, int compensated,
                                                  unsigned lane, nk_f64_t *sums) {
    unsigned const lanes = nk_alignments_lanes_simt_k;
    for (int entry = 0; entry != count; ++entry)
        shared[entry * lanes + lane] = values[entry], shared[(9 + entry) * lanes + lane] = compensations[entry];
    nk_alignments_warp_sync_simt_();
    if (lane == 0)
        for (int entry = 0; entry != count; ++entry) {
            nk_f64_t sum = 0, compensation = 0;
            for (unsigned other = 0; other != lanes; ++other) {
                sum = nk_alignments_add_simt_(sum, &compensation, shared[entry * lanes + other], compensated);
                compensation += shared[(9 + entry) * lanes + other];
            }
            nk_f64_t const total = sum + compensation;
            shared[entry * lanes] = nk_alignments_nan_f64_simt_(total) ? sum : total;
        }
    nk_alignments_warp_sync_simt_();
    for (int entry = 0; entry != count; ++entry) sums[entry] = shared[entry * lanes];
    nk_alignments_warp_sync_simt_();
}

/** Runs one superposition call on a warp's lanes over @c nk_alignments_exchange_bytes_simt_ bytes
 *  of @p scratch , as @c nk_superposition_chains_serial_ fits it, lane 0 writing the outputs. */
NUMKONG_DEVICE void nk_superposition_warp_simt_(nk_superposition_problem_simt_t const *problem, void *scratch,
                                                unsigned lane) {
    nk_f64_t *shared = (nk_f64_t *)scratch;
    unsigned const lanes = nk_alignments_lanes_simt_k;
    int const wide = problem->wide, compensated = problem->compensated;
    nk_size_t const pairs = problem->pairs;
    nk_f64_t partial[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, errors[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, sums[9];
    // A non-finite matched point or an index past its chain leaves the fit undefined
    for (nk_size_t pair = lane; pair < pairs; pair += lanes) {
        nk_u32_t const a_index = problem->pairs_a[pair], b_index = problem->pairs_b[pair];
        if (a_index >= problem->a_count || b_index >= problem->b_count) {
            partial[2] = 1;
            continue;
        }
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const a_value = nk_superposition_coordinate_simt_(problem->a_points, wide, a_index, axis);
            nk_f64_t const b_value = nk_superposition_coordinate_simt_(problem->b_points, wide, b_index, axis);
            if (!nk_alignments_finite_f64_simt_(a_value) || !nk_alignments_finite_f64_simt_(b_value)) partial[2] = 1;
            else {
                nk_f64_t const a_magnitude = a_value < 0 ? -a_value : a_value;
                nk_f64_t const b_magnitude = b_value < 0 ? -b_value : b_value;
                partial[0] = a_magnitude > partial[0] ? a_magnitude : partial[0];
                partial[1] = b_magnitude > partial[1] ? b_magnitude : partial[1];
            }
        }
    }
    for (int entry = 0; entry != 3; ++entry) shared[entry * lanes + lane] = partial[entry];
    nk_alignments_warp_sync_simt_();
    if (lane == 0)
        for (unsigned other = 1; other != lanes; ++other) {
            shared[0] = shared[other] > shared[0] ? shared[other] : shared[0];
            shared[lanes] = shared[lanes + other] > shared[lanes] ? shared[lanes + other] : shared[lanes];
            shared[2 * lanes] += shared[2 * lanes + other];
        }
    nk_alignments_warp_sync_simt_();
    nk_f64_t const a_largest = shared[0], b_largest = shared[lanes], undefined = shared[2 * lanes];
    nk_alignments_warp_sync_simt_();
    if (undefined != 0) {
        if (lane == 0) {
            for (int cell = 0; cell != 9; ++cell) problem->rotation[cell] = nk_alignments_nan_simt_();
            for (int axis = 0; axis != 3; ++axis) problem->translation[axis] = nk_alignments_nan_simt_();
            *problem->rmsd = nk_alignments_nan_simt_();
        }
        return;
    }
    nk_f64_t rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (!pairs) {
        if (lane == 0) {
            for (int cell = 0; cell != 9; ++cell) problem->rotation[cell] = rotation[cell];
            for (int axis = 0; axis != 3; ++axis) problem->translation[axis] = 0;
            *problem->rmsd = 0;
        }
        return;
    }
    nk_f64_t const a_rebase = nk_alignments_rebase_simt_(a_largest), b_rebase = nk_alignments_rebase_simt_(b_largest);
    nk_f64_t const common_rebase = a_rebase < b_rebase ? a_rebase : b_rebase;
    for (int entry = 0; entry != 9; ++entry) partial[entry] = 0, errors[entry] = 0;
    for (nk_size_t pair = lane; pair < pairs; pair += lanes)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const a_value = nk_superposition_coordinate_simt_(problem->a_points, wide, problem->pairs_a[pair],
                                                                       axis);
            nk_f64_t const b_value = nk_superposition_coordinate_simt_(problem->b_points, wide, problem->pairs_b[pair],
                                                                       axis);
            partial[axis] = nk_alignments_add_simt_(partial[axis], &errors[axis], a_value * a_rebase, compensated);
            partial[3 + axis] = nk_alignments_add_simt_(partial[3 + axis], &errors[3 + axis], b_value * b_rebase,
                                                        compensated);
        }
    nk_superposition_reduce_simt_(shared, partial, errors, 6, compensated, lane, sums);
    nk_f64_t a_centroid[3], b_centroid[3];
    for (int axis = 0; axis != 3; ++axis)
        a_centroid[axis] = sums[axis] / (nk_f64_t)pairs, b_centroid[axis] = sums[3 + axis] / (nk_f64_t)pairs;
    if (pairs >= 3) {
        for (int entry = 0; entry != 9; ++entry) partial[entry] = 0, errors[entry] = 0;
        for (nk_size_t pair = lane; pair < pairs; pair += lanes) {
            nk_f64_t a_point[3], b_point[3];
            for (int axis = 0; axis != 3; ++axis)
                a_point[axis] = nk_superposition_coordinate_simt_(problem->a_points, wide, problem->pairs_a[pair],
                                                                  axis) *
                                    a_rebase -
                                a_centroid[axis],
                b_point[axis] = nk_superposition_coordinate_simt_(problem->b_points, wide, problem->pairs_b[pair],
                                                                  axis) *
                                    b_rebase -
                                b_centroid[axis];
            for (int entry = 0; entry != 9; ++entry)
                partial[entry] = nk_alignments_add_simt_(partial[entry], &errors[entry],
                                                         a_point[entry / 3] * b_point[entry % 3], compensated);
        }
        nk_superposition_reduce_simt_(shared, partial, errors, 9, compensated, lane, sums);
        nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
        nk_svd3x3_f64_simt_(sums, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f64_simt_(svd_left, svd_right, rotation);
        if (nk_det3x3_f64_simt_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f64_simt_(svd_left, svd_right, rotation);
        }
    }
    nk_f64_t const a_to_common = common_rebase / a_rebase, b_to_common = common_rebase / b_rebase;
    for (int entry = 0; entry != 9; ++entry) partial[entry] = 0, errors[entry] = 0;
    for (nk_size_t pair = lane; pair < pairs; pair += lanes) {
        nk_f64_t a_point[3], b_point[3];
        for (int axis = 0; axis != 3; ++axis)
            a_point[axis] = (nk_superposition_coordinate_simt_(problem->a_points, wide, problem->pairs_a[pair], axis) *
                                 a_rebase -
                             a_centroid[axis]) *
                            a_to_common,
            b_point[axis] = (nk_superposition_coordinate_simt_(problem->b_points, wide, problem->pairs_b[pair], axis) *
                                 b_rebase -
                             b_centroid[axis]) *
                            b_to_common;
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const delta = rotation[axis * 3] * a_point[0] + rotation[axis * 3 + 1] * a_point[1] +
                                   rotation[axis * 3 + 2] * a_point[2] - b_point[axis];
            partial[0] = nk_alignments_add_simt_(partial[0], &errors[0], delta * delta, compensated);
        }
    }
    nk_superposition_reduce_simt_(shared, partial, errors, 1, compensated, lane, sums);
    if (lane != 0) return;
    for (int cell = 0; cell != 9; ++cell) problem->rotation[cell] = rotation[cell];
    for (int axis = 0; axis != 3; ++axis) {
        nk_f64_t const rotated = rotation[axis * 3] * a_centroid[0] + rotation[axis * 3 + 1] * a_centroid[1] +
                                 rotation[axis * 3 + 2] * a_centroid[2];
        problem->translation[axis] = (b_centroid[axis] * b_to_common - rotated * a_to_common) / common_rebase;
    }
    *problem->rmsd = nk_sqrt_f64_simt_(sums[0] / (nk_f64_t)pairs) / common_rebase;
}

#pragma endregion Superposition

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_ALIGNMENTS_SIMT_CUH
