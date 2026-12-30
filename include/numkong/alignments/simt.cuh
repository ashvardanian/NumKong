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
 *  just launch one. Each vendor's file expands the generators over its own barrier and rounding.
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

#include "numkong/simt.cuh" // `nk_define_roots_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Serial Arithmetic

NUMKONG_DEVICE nk_f32_t nk_sum_three_products_f32_simt_(nk_f32_t left_0, nk_f32_t right_0, nk_f32_t left_1,
                                                        nk_f32_t right_1, nk_f32_t left_2, nk_f32_t right_2) {
    return left_0 * right_0 + left_1 * right_1 + left_2 * right_2;
}

#pragma endregion Serial Arithmetic

#pragma region SVD

/** Generates the @p math_type swaps of the singular value and eigenvalue sorts, the second
 *  negating the value it moves, as @c nk_define_cond_swap_ and its negating twin do. */
#define nk_define_alignments_swaps_simt_(math_type)                                                            \
    NUMKONG_DEVICE void nk_conditional_swap_##math_type##_simt_(int condition, nk_##math_type##_t *x,          \
                                                                nk_##math_type##_t *y) {                       \
        nk_##math_type##_t const kept = *x;                                                                    \
        *x = condition ? *y : *x;                                                                              \
        *y = condition ? kept : *y;                                                                            \
    }                                                                                                          \
                                                                                                               \
    NUMKONG_DEVICE void nk_conditional_negating_swap_##math_type##_simt_(int condition, nk_##math_type##_t *x, \
                                                                         nk_##math_type##_t *y) {              \
        nk_##math_type##_t const negated = -*x;                                                                \
        *x = condition ? *y : *x;                                                                              \
        *y = condition ? negated : *y;                                                                         \
    }

nk_define_alignments_swaps_simt_(f64)
nk_define_alignments_swaps_simt_(f32)

/** Generates the @p math_type two-product sum, quaternion matrix, singular value sort, determinant,
 *  Givens half angle, Jacobi eigenanalysis, QR factor, SVD and rotation V × Uᵀ of the serial
 *  McAdams steps, named for and over the roots and three-product sums of @p suffix , which keeps
 *  f32 on its public @c _simt_ names. The two-product sum rounds its products through @p vendor ;
 *  every other product that meets a sum goes through @p multiply , which rounds it on its own for
 *  f64, as the serial twins do, and lets f32 fuse it. The half angle's threshold is @p gamma with
 *  fallbacks @p cstar and @p sstar ; @p epsilon bounds the QR rotations, @p tolerance the Jacobi
 *  sweeps, and @p limit the scale past which A shrinks. */
#define nk_define_alignments_svd_simt_(math_type, suffix, multiply, gamma, cstar, sstar, epsilon, tolerance, limit,  \
                                       vendor)                                                                       \
    /* The two-product sum, each product and the sum rounded on their own as the serial twins do */                  \
    NUMKONG_DEVICE nk_##math_type##_t nk_sum_two_products_##math_type##_##suffix##_(                                 \
        nk_##math_type##_t left_0, nk_##math_type##_t right_0, nk_##math_type##_t left_1,                            \
        nk_##math_type##_t right_1) {                                                                                \
        return nk_##math_type##_add_rn_##vendor##_(nk_##math_type##_mul_rn_##vendor##_(left_0, right_0),             \
                                                   nk_##math_type##_mul_rn_##vendor##_(left_1, right_1));            \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_quaternion_to_mat3x3_##math_type##_##suffix##_(nk_##math_type##_t const *quaternion,      \
                                                                          nk_##math_type##_t *matrix) {              \
        nk_##math_type##_t const w = quaternion[3], x = quaternion[0], y = quaternion[1], z = quaternion[2];         \
        nk_##math_type##_t const xx = multiply(x, x), yy = multiply(y, y), zz = multiply(z, z);                      \
        nk_##math_type##_t const xz = multiply(x, z), xy = multiply(x, y), yz = multiply(y, z);                      \
        nk_##math_type##_t const wx = multiply(w, x), wy = multiply(w, y), wz = multiply(w, z);                      \
        matrix[0] = 1 - 2 * (yy + zz), matrix[1] = 2 * (xy - wz), matrix[2] = 2 * (xz + wy);                         \
        matrix[3] = 2 * (xy + wz), matrix[4] = 1 - 2 * (xx + zz), matrix[5] = 2 * (yz - wx);                         \
        matrix[6] = 2 * (xz - wy), matrix[7] = 2 * (yz + wx), matrix[8] = 1 - 2 * (xx + yy);                         \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_sort_singular_values_##math_type##_##suffix##_(nk_##math_type##_t *b,                     \
                                                                          nk_##math_type##_t *v) {                   \
        nk_##math_type##_t norm_0 = multiply(b[0], b[0]) + multiply(b[3], b[3]) + multiply(b[6], b[6]);              \
        nk_##math_type##_t norm_1 = multiply(b[1], b[1]) + multiply(b[4], b[4]) + multiply(b[7], b[7]);              \
        nk_##math_type##_t norm_2 = multiply(b[2], b[2]) + multiply(b[5], b[5]) + multiply(b[8], b[8]);              \
        int swap = norm_0 < norm_1;                                                                                  \
        for (int row = 0; row != 9; row += 3)                                                                        \
            nk_conditional_negating_swap_##math_type##_simt_(swap, &b[row], &b[row + 1]),                            \
                nk_conditional_negating_swap_##math_type##_simt_(swap, &v[row], &v[row + 1]);                        \
        if (swap) {                                                                                                  \
            nk_##math_type##_t const kept = norm_0;                                                                  \
            norm_0 = norm_1, norm_1 = kept;                                                                          \
        }                                                                                                            \
        swap = norm_0 < norm_2;                                                                                      \
        for (int row = 0; row != 9; row += 3)                                                                        \
            nk_conditional_negating_swap_##math_type##_simt_(swap, &b[row], &b[row + 2]),                            \
                nk_conditional_negating_swap_##math_type##_simt_(swap, &v[row], &v[row + 2]);                        \
        if (swap) {                                                                                                  \
            nk_##math_type##_t const kept = norm_0;                                                                  \
            norm_0 = norm_2, norm_2 = kept;                                                                          \
        }                                                                                                            \
        swap = norm_1 < norm_2;                                                                                      \
        for (int row = 0; row != 9; row += 3)                                                                        \
            nk_conditional_negating_swap_##math_type##_simt_(swap, &b[row + 1], &b[row + 2]),                        \
                nk_conditional_negating_swap_##math_type##_simt_(swap, &v[row + 1], &v[row + 2]);                    \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE nk_##math_type##_t nk_det3x3_##math_type##_##suffix##_(nk_##math_type##_t const *m) {             \
        return multiply(m[0], multiply(m[4], m[8]) - multiply(m[5], m[7])) -                                         \
               multiply(m[1], multiply(m[3], m[8]) - multiply(m[5], m[6])) +                                         \
               multiply(m[2], multiply(m[3], m[7]) - multiply(m[4], m[6]));                                          \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_approximate_givens_quaternion_##math_type##_##suffix##_(                                  \
        nk_##math_type##_t a11, nk_##math_type##_t a12, nk_##math_type##_t a22, nk_##math_type##_t *cos_half,        \
        nk_##math_type##_t *sin_half) {                                                                              \
        *cos_half = 2 * (a11 - a22), *sin_half = a12;                                                                \
        int const use_givens = gamma * (*sin_half) * (*sin_half) < (*cos_half) * (*cos_half);                        \
        nk_##math_type##_t const w = nk_rsqrt_##math_type##_##suffix##_(                                             \
            nk_sum_two_products_##math_type##_##suffix##_(*cos_half, *cos_half, *sin_half, *sin_half));              \
        *cos_half = use_givens ? w * (*cos_half) : cstar;                                                            \
        *sin_half = use_givens ? w * (*sin_half) : sstar;                                                            \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_jacobi_conjugation_##math_type##_##suffix##_(                                             \
        int index_x, int index_y, int index_z, nk_##math_type##_t *s11, nk_##math_type##_t *s21,                     \
        nk_##math_type##_t *s22, nk_##math_type##_t *s31, nk_##math_type##_t *s32, nk_##math_type##_t *s33,          \
        nk_##math_type##_t *quaternion) {                                                                            \
        nk_##math_type##_t cos_half, sin_half;                                                                       \
        nk_approximate_givens_quaternion_##math_type##_##suffix##_(*s11, *s21, *s22, &cos_half, &sin_half);          \
        nk_##math_type##_t const scale = nk_sum_two_products_##math_type##_##suffix##_(cos_half, cos_half, sin_half, \
                                                                                       sin_half);                    \
        nk_##math_type##_t const cos_theta =                                                                         \
            nk_sum_two_products_##math_type##_##suffix##_(cos_half, cos_half, -sin_half, sin_half) / scale;          \
        nk_##math_type##_t const sin_theta = (2 * sin_half * cos_half) / scale;                                      \
        nk_##math_type##_t s11_old = *s11, s21_old = *s21, s22_old = *s22;                                           \
        nk_##math_type##_t s31_old = *s31, s32_old = *s32, s33_old = *s33;                                           \
        nk_##math_type##_t const left_11 = nk_sum_two_products_##math_type##_##suffix##_(cos_theta, s11_old,         \
                                                                                         sin_theta, s21_old);        \
        nk_##math_type##_t const left_12 = nk_sum_two_products_##math_type##_##suffix##_(cos_theta, s21_old,         \
                                                                                         sin_theta, s22_old);        \
        nk_##math_type##_t const left_21 = nk_sum_two_products_##math_type##_##suffix##_(-sin_theta, s11_old,        \
                                                                                         cos_theta, s21_old);        \
        nk_##math_type##_t const left_22 = nk_sum_two_products_##math_type##_##suffix##_(-sin_theta, s21_old,        \
                                                                                         cos_theta, s22_old);        \
        *s11 = nk_sum_two_products_##math_type##_##suffix##_(cos_theta, left_11, sin_theta, left_12);                \
        *s21 = nk_sum_two_products_##math_type##_##suffix##_(cos_theta, left_21, sin_theta, left_22);                \
        *s22 = nk_sum_two_products_##math_type##_##suffix##_(-sin_theta, left_21, cos_theta, left_22);               \
        *s31 = nk_sum_two_products_##math_type##_##suffix##_(cos_theta, s31_old, sin_theta, s32_old);                \
        *s32 = nk_sum_two_products_##math_type##_##suffix##_(-sin_theta, s31_old, cos_theta, s32_old);               \
        *s33 = s33_old;                                                                                              \
        nk_##math_type##_t quaternion_sines[3];                                                                      \
        quaternion_sines[0] = multiply(quaternion[0], sin_half);                                                     \
        quaternion_sines[1] = multiply(quaternion[1], sin_half);                                                     \
        quaternion_sines[2] = multiply(quaternion[2], sin_half);                                                     \
        sin_half = multiply(sin_half, quaternion[3]);                                                                \
        quaternion[0] = multiply(quaternion[0], cos_half), quaternion[1] = multiply(quaternion[1], cos_half);        \
        quaternion[2] = multiply(quaternion[2], cos_half), quaternion[3] = multiply(quaternion[3], cos_half);        \
        quaternion[index_z] += sin_half, quaternion[3] -= quaternion_sines[index_z];                                 \
        quaternion[index_x] += quaternion_sines[index_y], quaternion[index_y] -= quaternion_sines[index_x];          \
        s11_old = *s22, s21_old = *s32, s22_old = *s33;                                                              \
        s31_old = *s21, s32_old = *s31, s33_old = *s11;                                                              \
        *s11 = s11_old, *s21 = s21_old, *s22 = s22_old;                                                              \
        *s31 = s31_old, *s32 = s32_old, *s33 = s33_old;                                                              \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_jacobi_eigenanalysis_##math_type##_##suffix##_(                                           \
        nk_##math_type##_t *s11, nk_##math_type##_t *s21, nk_##math_type##_t *s22, nk_##math_type##_t *s31,          \
        nk_##math_type##_t *s32, nk_##math_type##_t *s33, nk_##math_type##_t *quaternion) {                          \
        quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;                                  \
        for (int iteration = 0; iteration < 16; iteration++) {                                                       \
            nk_jacobi_conjugation_##math_type##_##suffix##_(0, 1, 2, s11, s21, s22, s31, s32, s33, quaternion);      \
            nk_jacobi_conjugation_##math_type##_##suffix##_(1, 2, 0, s11, s21, s22, s31, s32, s33, quaternion);      \
            nk_jacobi_conjugation_##math_type##_##suffix##_(2, 0, 1, s11, s21, s22, s31, s32, s33, quaternion);      \
            nk_##math_type##_t const off_diagonal = multiply(*s21, *s21) + multiply(*s31, *s31) +                    \
                                                    multiply(*s32, *s32);                                            \
            nk_##math_type##_t const diagonal = multiply(*s11, *s11) + multiply(*s22, *s22) + multiply(*s33, *s33);  \
            if (off_diagonal <= tolerance * tolerance * diagonal) break;                                             \
        }                                                                                                            \
        nk_##math_type##_t const norm = nk_rsqrt_##math_type##_##suffix##_(                                          \
            nk_sum_two_products_##math_type##_##suffix##_(quaternion[0], quaternion[0], quaternion[1],               \
                                                          quaternion[1]) +                                           \
            nk_sum_two_products_##math_type##_##suffix##_(quaternion[2], quaternion[2], quaternion[3],               \
                                                          quaternion[3]));                                           \
        quaternion[0] *= norm, quaternion[1] *= norm, quaternion[2] *= norm, quaternion[3] *= norm;                  \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_qr_givens_quaternion_##math_type##_##suffix##_(                                           \
        nk_##math_type##_t a1, nk_##math_type##_t a2, nk_##math_type##_t *cos_half, nk_##math_type##_t *sin_half) {  \
        nk_##math_type##_t const squares = multiply(a1, a1) + multiply(a2, a2);                                      \
        nk_##math_type##_t rho = multiply(squares, nk_rsqrt_##math_type##_##suffix##_(squares));                     \
        rho = squares > epsilon ? rho : 0;                                                                           \
        *sin_half = rho > epsilon ? a2 : 0;                                                                          \
        nk_##math_type##_t const absolute_a1 = a1 < 0 ? -a1 : a1;                                                    \
        *cos_half = absolute_a1 + (rho > epsilon ? rho : epsilon);                                                   \
        if (a1 < 0) {                                                                                                \
            nk_##math_type##_t const swapped = *sin_half;                                                            \
            *sin_half = *cos_half, *cos_half = swapped;                                                              \
        }                                                                                                            \
        nk_##math_type##_t const w = nk_rsqrt_##math_type##_##suffix##_(multiply(*cos_half, *cos_half) +             \
                                                                        multiply(*sin_half, *sin_half));             \
        *cos_half = multiply(*cos_half, w), *sin_half = multiply(*sin_half, w);                                      \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_qr_orthogonal_factor_##math_type##_##suffix##_(nk_##math_type##_t const *input,           \
                                                                          nk_##math_type##_t *q) {                   \
        nk_##math_type##_t cos_half_1, sin_half_1, cos_half_2, sin_half_2, cos_half_3, sin_half_3;                   \
        nk_##math_type##_t cos_theta, sin_theta;                                                                     \
        nk_qr_givens_quaternion_##math_type##_##suffix##_(input[0], input[3], &cos_half_1, &sin_half_1);             \
        cos_theta = 1 - multiply(2 * sin_half_1, sin_half_1);                                                        \
        sin_theta = 2 * cos_half_1 * sin_half_1;                                                                     \
        nk_##math_type##_t const rotated_1 = multiply(cos_theta, input[1]) + multiply(sin_theta, input[4]);          \
        nk_##math_type##_t const rotated_4 = multiply(cos_theta, input[4]) - multiply(sin_theta, input[1]);          \
        nk_##math_type##_t const rotated_7 = input[7];                                                               \
        nk_qr_givens_quaternion_##math_type##_##suffix##_(                                                           \
            multiply(input[0], cos_theta) + multiply(sin_theta, input[3]), input[6], &cos_half_2, &sin_half_2);      \
        cos_theta = 1 - multiply(2 * sin_half_2, sin_half_2);                                                        \
        sin_theta = 2 * cos_half_2 * sin_half_2;                                                                     \
        nk_##math_type##_t const remaining_7 = multiply(cos_theta, rotated_7) - multiply(sin_theta, rotated_1);      \
        nk_qr_givens_quaternion_##math_type##_##suffix##_(rotated_4, remaining_7, &cos_half_3, &sin_half_3);         \
        nk_##math_type##_t const sin_half_1_squared = sin_half_1 * sin_half_1;                                       \
        nk_##math_type##_t const sin_half_2_squared = sin_half_2 * sin_half_2;                                       \
        nk_##math_type##_t const sin_half_3_squared = sin_half_3 * sin_half_3;                                       \
        q[0] = (-1 + 2 * sin_half_1_squared) * (-1 + 2 * sin_half_2_squared);                                        \
        q[1] = multiply(4 * cos_half_2 * cos_half_3 * (-1 + 2 * sin_half_1_squared) * sin_half_2, sin_half_3) +      \
               multiply(2 * cos_half_1 * sin_half_1, -1 + 2 * sin_half_3_squared);                                   \
        q[2] = multiply(4 * cos_half_1 * cos_half_3 * sin_half_1, sin_half_3) -                                      \
               multiply(2 * cos_half_2 * (-1 + 2 * sin_half_1_squared) * sin_half_2, -1 + 2 * sin_half_3_squared);   \
        q[3] = 2 * cos_half_1 * sin_half_1 * (1 - 2 * sin_half_2_squared);                                           \
        q[4] = multiply(-8 * cos_half_1 * cos_half_2 * cos_half_3 * sin_half_1 * sin_half_2, sin_half_3) +           \
               multiply(-1 + 2 * sin_half_1_squared, -1 + 2 * sin_half_3_squared);                                   \
        q[5] = multiply(-2 * cos_half_3, sin_half_3) +                                                               \
               multiply(4 * sin_half_1,                                                                              \
                        multiply(cos_half_3 * sin_half_1, sin_half_3) +                                              \
                            multiply(cos_half_1 * cos_half_2 * sin_half_2, -1 + 2 * sin_half_3_squared));            \
        q[6] = 2 * cos_half_2 * sin_half_2;                                                                          \
        q[7] = 2 * cos_half_3 * (1 - 2 * sin_half_2_squared) * sin_half_3;                                           \
        q[8] = (-1 + 2 * sin_half_2_squared) * (-1 + 2 * sin_half_3_squared);                                        \
    }                                                                                                                \
                                                                                                                     \
    /* The McAdams SVD of @c nk_define_svd3x3_ : left factor, singular values on the diagonal                        \
     *  positions, and right factor of the row-major @p a . */                                                       \
    NUMKONG_DEVICE void nk_svd3x3_##math_type##_##suffix##_(                                                         \
        nk_##math_type##_t const *input, nk_##math_type##_t *svd_left, nk_##math_type##_t *svd_diagonal,             \
        nk_##math_type##_t *svd_right) {                                                                             \
        /* Past @p limit Jacobi's squares of Aᵀ × A overflow, so A shrinks by a power of two */                      \
        nk_##math_type##_t scaled[9], largest = 0, shrink = 1;                                                       \
        for (int cell = 0; cell != 9; ++cell) {                                                                      \
            nk_##math_type##_t const magnitude = input[cell] < 0 ? -input[cell] : input[cell];                       \
            largest = magnitude > largest ? magnitude : largest;                                                     \
        }                                                                                                            \
        while (largest * shrink > limit) shrink *= (nk_##math_type##_t)0x1p-16;                                      \
        nk_##math_type##_t const *a = input;                                                                         \
        if (shrink != 1) {                                                                                           \
            for (int cell = 0; cell != 9; ++cell) scaled[cell] = input[cell] * shrink;                               \
            a = scaled;                                                                                              \
        }                                                                                                            \
        nk_##math_type##_t ata[9], quaternion[4], product[9];                                                        \
        for (int row = 0; row != 3; ++row)                                                                           \
            for (int column = row; column != 3; ++column)                                                            \
                ata[row * 3 + column] = nk_sum_three_products_##math_type##_##suffix##_(                             \
                    a[row], a[column], a[3 + row], a[3 + column], a[6 + row], a[6 + column]);                        \
        ata[3] = ata[1], ata[6] = ata[2], ata[7] = ata[5];                                                           \
        nk_jacobi_eigenanalysis_##math_type##_##suffix##_(&ata[0], &ata[1], &ata[4], &ata[2], &ata[5], &ata[8],      \
                                                          quaternion);                                               \
        nk_quaternion_to_mat3x3_##math_type##_##suffix##_(quaternion, svd_right);                                    \
        for (int row = 0; row != 3; ++row)                                                                           \
            for (int column = 0; column != 3; ++column)                                                              \
                product[row * 3 + column] = nk_sum_three_products_##math_type##_##suffix##_(                         \
                    a[row * 3], svd_right[column], a[row * 3 + 1], svd_right[3 + column], a[row * 3 + 2],            \
                    svd_right[6 + column]);                                                                          \
        nk_sort_singular_values_##math_type##_##suffix##_(product, svd_right);                                       \
        nk_##math_type##_t const squared_0 = nk_sum_three_products_##math_type##_##suffix##_(                        \
            product[0], product[0], product[3], product[3], product[6], product[6]);                                 \
        nk_##math_type##_t const squared_1 = nk_sum_three_products_##math_type##_##suffix##_(                        \
            product[1], product[1], product[4], product[4], product[7], product[7]);                                 \
        nk_##math_type##_t const squared_2 = nk_sum_three_products_##math_type##_##suffix##_(                        \
            product[2], product[2], product[5], product[5], product[8], product[8]);                                 \
        nk_qr_orthogonal_factor_##math_type##_##suffix##_(product, svd_left);                                        \
        svd_diagonal[0] = nk_sqrt_##math_type##_##suffix##_(squared_0) / shrink;                                     \
        svd_diagonal[4] = nk_sqrt_##math_type##_##suffix##_(squared_1) / shrink;                                     \
        svd_diagonal[8] = nk_sqrt_##math_type##_##suffix##_(squared_2) / shrink;                                     \
    }                                                                                                                \
                                                                                                                     \
    NUMKONG_DEVICE void nk_rotation_from_svd_##math_type##_##suffix##_(                                              \
        nk_##math_type##_t const *svd_left, nk_##math_type##_t const *svd_right, nk_##math_type##_t *rotation) {     \
        for (int row = 0; row != 3; ++row)                                                                           \
            for (int column = 0; column != 3; ++column)                                                              \
                rotation[row * 3 + column] = nk_sum_three_products_##math_type##_##suffix##_(                        \
                    svd_right[row * 3], svd_left[column * 3], svd_right[row * 3 + 1], svd_left[column * 3 + 1],      \
                    svd_right[row * 3 + 2], svd_left[column * 3 + 2]);                                               \
    }

#pragma endregion SVD

#pragma region Dynamic Programs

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

#pragma endregion Superposition

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_ALIGNMENTS_SIMT_CUH
