/**
 *  @file include/numkong/alignments/serial.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments, dynamic time warping and superpositions of ordered chains for SIMD-free CPUs.
 *
 *  @sa c/numkong/alignments.h
 *
 *  Both dynamic programs keep two rows of values, each value with its compensation for @c f64
 *  inputs, and one step byte per cell for the traceback. Each row arrives as a buffer of its banded
 *  scores in rebased units, so Warping-Procrustes feeds them costs of moved points the way the
 *  matrix kernels feed them a matrix. A capability stages a row in lanes, then calls the serial
 *  sweep that runs the recurrence along it.
 */
#ifndef NUMKONG_ALIGNMENTS_SERIAL_H
#define NUMKONG_ALIGNMENTS_SERIAL_H

#include "numkong/types.h"         // `nk_u32_t`
#include "numkong/scalar/serial.h" // `nk_sqrt_f64_serial_`, `nk_rsqrt_f64_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Constants for the McAdams 3×3 SVD algorithm: γ = (√8 + 3)² / 4 = 5.828427124, with cstar =
 *  cos(π/8) and sstar = sin(π/8). */
#define NUMKONG_F32_SVD_GAMMA_   5.828427124f
#define NUMKONG_F32_SVD_CSTAR_   0.923879532f
#define NUMKONG_F32_SVD_SSTAR_   0.3826834323f
#define NUMKONG_F32_SVD_EPSILON_ 1e-6f

#define NUMKONG_F64_SVD_GAMMA_   5.828427124746190
#define NUMKONG_F64_SVD_CSTAR_   0.9238795325112867
#define NUMKONG_F64_SVD_SSTAR_   0.3826834323650898
#define NUMKONG_F64_SVD_EPSILON_ 1e-12

/** Type-generic SVD helper macros, starting with these two conditional swaps, the second negating
 *  the value it moves, generate f32 and f64 versions of the 3×3 helper functions used by packing
 *  and the transport kinds. */
#define nk_define_alignments_swaps_(type)                                                                          \
    NUMKONG_INLINE void nk_conditional_swap_##type##_serial_(int c, nk_##type##_t *x, nk_##type##_t *y) {          \
        nk_##type##_t temp = *x;                                                                                   \
        *x = c ? *y : *x;                                                                                          \
        *y = c ? temp : *y;                                                                                        \
    }                                                                                                              \
    NUMKONG_INLINE void nk_conditional_negating_swap_##type##_serial_(int c, nk_##type##_t *x, nk_##type##_t *y) { \
        nk_##type##_t neg_x = -*x;                                                                                 \
        *x = c ? *y : *x;                                                                                          \
        *y = c ? neg_x : *y;                                                                                       \
    }

/** a × b + c × d with each product in its own statement, which no compiler contracts into an
 *  FMA under this project's flags, so packing rounds alike with and without FMA units. */
#define nk_define_alignments_sum_two_products_(type)                                                                 \
    NUMKONG_INLINE nk_##type##_t nk_sum_two_products_##type##_serial_(nk_##type##_t left_0, nk_##type##_t right_0,   \
                                                                      nk_##type##_t left_1, nk_##type##_t right_1) { \
        nk_##type##_t const product_0 = left_0 * right_0;                                                            \
        nk_##type##_t const product_1 = left_1 * right_1;                                                            \
        return product_0 + product_1;                                                                                \
    }

/** The steps of the Jacobi eigenanalysis of a symmetric 3×3 matrix, the 6 entries of its lower
 *  triangle row by row in @c matrix, which every capability spells around its own reciprocal square
 *  root: a half angle returns the value to root, then the conjugation takes that root's reciprocal,
 *  and the quaternion's length squared goes through the same root to rescale it. */
#define nk_define_alignments_jacobi_(type, gamma, cstar, sstar)                                                   \
    NUMKONG_INLINE void nk_jacobi_init_##type##_serial_(nk_##type##_t *quaternion) {                              \
        quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;                               \
    }                                                                                                             \
    NUMKONG_INLINE nk_##type##_t nk_jacobi_half_angle_##type##_serial_(nk_##type##_t const *matrix) {             \
        nk_##type##_t const cos_half = 2 * (matrix[0] - matrix[2]), sin_half = matrix[1];                         \
        return nk_sum_two_products_##type##_serial_(cos_half, cos_half, sin_half, sin_half);                      \
    }                                                                                                             \
    NUMKONG_INLINE void nk_jacobi_conjugate_##type##_serial_(int axis, nk_##type##_t root, nk_##type##_t *matrix, \
                                                             nk_##type##_t *quaternion) {                         \
        int const idx_x = axis, idx_y = (axis + 1) % 3, idx_z = (axis + 2) % 3;                                   \
        nk_##type##_t *s11 = matrix, *s21 = matrix + 1, *s22 = matrix + 2;                                        \
        nk_##type##_t *s31 = matrix + 3, *s32 = matrix + 4, *s33 = matrix + 5;                                    \
        nk_##type##_t cos_half = 2 * (*s11 - *s22), sin_half = *s21;                                              \
        int const use_givens = gamma * sin_half * sin_half < cos_half * cos_half;                                 \
        cos_half = use_givens ? root * cos_half : cstar;                                                          \
        sin_half = use_givens ? root * sin_half : sstar;                                                          \
        nk_##type##_t scale = nk_sum_two_products_##type##_serial_(cos_half, cos_half, sin_half, sin_half);       \
        nk_##type##_t cos_theta = nk_sum_two_products_##type##_serial_(cos_half, cos_half, -sin_half, sin_half) / \
                                  scale;                                                                          \
        nk_##type##_t sin_theta = (2 * sin_half * cos_half) / scale;                                              \
        nk_##type##_t s11_old = *s11, s21_old = *s21, s22_old = *s22;                                             \
        nk_##type##_t s31_old = *s31, s32_old = *s32, s33_old = *s33;                                             \
        /* The rotation applied from the left, before the one from the right */                                   \
        nk_##type##_t left_11 = nk_sum_two_products_##type##_serial_(cos_theta, s11_old, sin_theta, s21_old);     \
        nk_##type##_t left_12 = nk_sum_two_products_##type##_serial_(cos_theta, s21_old, sin_theta, s22_old);     \
        nk_##type##_t left_21 = nk_sum_two_products_##type##_serial_(-sin_theta, s11_old, cos_theta, s21_old);    \
        nk_##type##_t left_22 = nk_sum_two_products_##type##_serial_(-sin_theta, s21_old, cos_theta, s22_old);    \
        *s11 = nk_sum_two_products_##type##_serial_(cos_theta, left_11, sin_theta, left_12);                      \
        *s21 = nk_sum_two_products_##type##_serial_(cos_theta, left_21, sin_theta, left_22);                      \
        *s22 = nk_sum_two_products_##type##_serial_(-sin_theta, left_21, cos_theta, left_22);                     \
        *s31 = nk_sum_two_products_##type##_serial_(cos_theta, s31_old, sin_theta, s32_old);                      \
        *s32 = nk_sum_two_products_##type##_serial_(-sin_theta, s31_old, cos_theta, s32_old);                     \
        *s33 = s33_old;                                                                                           \
        /* Update quaternion accumulator */                                                                       \
        nk_##type##_t quat_temp[3];                                                                               \
        quat_temp[0] = quaternion[0] * sin_half;                                                                  \
        quat_temp[1] = quaternion[1] * sin_half;                                                                  \
        quat_temp[2] = quaternion[2] * sin_half;                                                                  \
        sin_half *= quaternion[3];                                                                                \
        quaternion[0] *= cos_half, quaternion[1] *= cos_half;                                                     \
        quaternion[2] *= cos_half, quaternion[3] *= cos_half;                                                     \
        quaternion[idx_z] += sin_half, quaternion[3] -= quat_temp[idx_z];                                         \
        quaternion[idx_x] += quat_temp[idx_y], quaternion[idx_y] -= quat_temp[idx_x];                             \
        /* Cyclic permutation of matrix elements */                                                               \
        s11_old = *s22, s21_old = *s32, s22_old = *s33;                                                           \
        s31_old = *s21, s32_old = *s31, s33_old = *s11;                                                           \
        *s11 = s11_old, *s21 = s21_old, *s22 = s22_old;                                                           \
        *s31 = s31_old, *s32 = s32_old, *s33 = s33_old;                                                           \
    }                                                                                                             \
    NUMKONG_INLINE int nk_jacobi_converged_##type##_serial_(nk_##type##_t const *matrix, nk_##type##_t epsilon) { \
        nk_##type##_t const s11 = matrix[0], s21 = matrix[1], s22 = matrix[2];                                    \
        nk_##type##_t const s31 = matrix[3], s32 = matrix[4], s33 = matrix[5];                                    \
        nk_##type##_t const off_diagonal = s21 * s21 + s31 * s31 + s32 * s32;                                     \
        nk_##type##_t const diagonal = s11 * s11 + s22 * s22 + s33 * s33;                                         \
        return off_diagonal <= epsilon * epsilon * diagonal;                                                      \
    }                                                                                                             \
    NUMKONG_INLINE nk_##type##_t nk_jacobi_length_squared_##type##_serial_(nk_##type##_t const *quaternion) {     \
        return nk_sum_two_products_##type##_serial_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) + \
               nk_sum_two_products_##type##_serial_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]);  \
    }                                                                                                             \
    NUMKONG_INLINE void nk_jacobi_rescale_##type##_serial_(nk_##type##_t root, nk_##type##_t *quaternion) {       \
        quaternion[0] *= root, quaternion[1] *= root;                                                             \
        quaternion[2] *= root, quaternion[3] *= root;                                                             \
    }

#define nk_define_alignments_quaternion_to_mat3x3_(type)                                                             \
    NUMKONG_INLINE void nk_quaternion_to_mat3x3_##type##_serial_(nk_##type##_t const *quat, nk_##type##_t *matrix) { \
        nk_##type##_t w = quat[3], x = quat[0], y = quat[1], z = quat[2];                                            \
        nk_##type##_t q_xx = x * x, q_yy = y * y, q_zz = z * z;                                                      \
        nk_##type##_t q_xz = x * z, q_xy = x * y, q_yz = y * z;                                                      \
        nk_##type##_t q_wx = w * x, q_wy = w * y, q_wz = w * z;                                                      \
        matrix[0] = 1 - 2 * (q_yy + q_zz), matrix[1] = 2 * (q_xy - q_wz);                                            \
        matrix[2] = 2 * (q_xz + q_wy);                                                                               \
        matrix[3] = 2 * (q_xy + q_wz), matrix[4] = 1 - 2 * (q_xx + q_zz);                                            \
        matrix[5] = 2 * (q_yz - q_wx);                                                                               \
        matrix[6] = 2 * (q_xz - q_wy), matrix[7] = 2 * (q_yz + q_wx);                                                \
        matrix[8] = 1 - 2 * (q_xx + q_yy);                                                                           \
    }

#define nk_define_alignments_qr_givens_quaternion_(type, epsilon, compute_rsqrt)                                     \
    NUMKONG_INLINE void nk_qr_givens_quaternion_##type##_serial_(nk_##type##_t a1, nk_##type##_t a2,                 \
                                                                 nk_##type##_t *cos_half, nk_##type##_t *sin_half) { \
        nk_##type##_t a1_sq_plus_a2_sq = a1 * a1 + a2 * a2;                                                          \
        nk_##type##_t rho = a1_sq_plus_a2_sq * compute_rsqrt(a1_sq_plus_a2_sq);                                      \
        rho = a1_sq_plus_a2_sq > epsilon ? rho : 0;                                                                  \
        *sin_half = rho > epsilon ? a2 : 0;                                                                          \
        nk_##type##_t abs_a1 = a1 < 0 ? -a1 : a1;                                                                    \
        nk_##type##_t max_rho = rho > epsilon ? rho : epsilon;                                                       \
        *cos_half = abs_a1 + max_rho;                                                                                \
        int should_swap = a1 < 0;                                                                                    \
        nk_conditional_swap_##type##_serial_(should_swap, sin_half, cos_half);                                       \
        nk_##type##_t w = compute_rsqrt((*cos_half) * (*cos_half) + (*sin_half) * (*sin_half));                      \
        *cos_half *= w, *sin_half *= w;                                                                              \
    }

#define nk_define_alignments_sort_singular_values_(type)                                                   \
    NUMKONG_INLINE void nk_sort_singular_values_##type##_serial_(nk_##type##_t *b, nk_##type##_t *v) {     \
        nk_##type##_t column_norm_squared_0 = b[0] * b[0] + b[3] * b[3] + b[6] * b[6];                     \
        nk_##type##_t column_norm_squared_1 = b[1] * b[1] + b[4] * b[4] + b[7] * b[7];                     \
        nk_##type##_t column_norm_squared_2 = b[2] * b[2] + b[5] * b[5] + b[8] * b[8];                     \
        int should_swap;                                                                                   \
        /* Sort columns by descending singular value magnitude */                                          \
        should_swap = column_norm_squared_0 < column_norm_squared_1;                                       \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[0], &b[1]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[0], &v[1]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[3], &b[4]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[3], &v[4]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[6], &b[7]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[6], &v[7]);                          \
        nk_conditional_swap_##type##_serial_(should_swap, &column_norm_squared_0, &column_norm_squared_1); \
        should_swap = column_norm_squared_0 < column_norm_squared_2;                                       \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[0], &b[2]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[0], &v[2]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[3], &b[5]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[3], &v[5]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[6], &b[8]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[6], &v[8]);                          \
        nk_conditional_swap_##type##_serial_(should_swap, &column_norm_squared_0, &column_norm_squared_2); \
        should_swap = column_norm_squared_1 < column_norm_squared_2;                                       \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[1], &b[2]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[1], &v[2]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[4], &b[5]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[4], &v[5]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &b[7], &b[8]);                          \
        nk_conditional_negating_swap_##type##_serial_(should_swap, &v[7], &v[8]);                          \
    }

/** Q-only QR via three Givens rotations. The R upper-triangular factor is unused by the SVD caller,
 *  so we skip computing it (saves the third cos_theta/sin_theta and 9 R stores per call). */
#define nk_define_alignments_qr_orthogonal_factor_(type)                                                             \
    NUMKONG_INLINE void nk_qr_orthogonal_factor_##type##_serial_(nk_##type##_t const *input, nk_##type##_t *q) {     \
        nk_##type##_t cos_half_1, sin_half_1;                                                                        \
        nk_##type##_t cos_half_2, sin_half_2;                                                                        \
        nk_##type##_t cos_half_3, sin_half_3;                                                                        \
        nk_##type##_t cos_theta, sin_theta;                                                                          \
        nk_##type##_t rotation_temp[9];                                                                              \
        /* First Givens rotation (zero input[3]) */                                                                  \
        nk_qr_givens_quaternion_##type##_serial_(input[0], input[3], &cos_half_1, &sin_half_1);                      \
        cos_theta = 1 - 2 * sin_half_1 * sin_half_1;                                                                 \
        sin_theta = 2 * cos_half_1 * sin_half_1;                                                                     \
        rotation_temp[1] = cos_theta * input[1] + sin_theta * input[4];                                              \
        rotation_temp[4] = -sin_theta * input[1] + cos_theta * input[4];                                             \
        rotation_temp[7] = input[7];                                                                                 \
        /* Second Givens rotation (only the [4]/[7] cells flow into the third Givens) */                             \
        nk_qr_givens_quaternion_##type##_serial_(input[0] * cos_theta + sin_theta * input[3], input[6], &cos_half_2, \
                                                 &sin_half_2);                                                       \
        cos_theta = 1 - 2 * sin_half_2 * sin_half_2;                                                                 \
        sin_theta = 2 * cos_half_2 * sin_half_2;                                                                     \
        nk_##type##_t matrix_temp_4 = rotation_temp[4];                                                              \
        nk_##type##_t matrix_temp_7 = -sin_theta * rotation_temp[1] + cos_theta * rotation_temp[7];                  \
        /* Third Givens rotation zeroes matrix_temp_7; Q needs only sin_half_3 and cos_half_3 */                     \
        nk_qr_givens_quaternion_##type##_serial_(matrix_temp_4, matrix_temp_7, &cos_half_3, &sin_half_3);            \
        /* Construct Q = Q1 * Q2 * Q3 (closed-form expressions) */                                                   \
        nk_##type##_t sin_half_1_sq = sin_half_1 * sin_half_1;                                                       \
        nk_##type##_t sin_half_2_sq = sin_half_2 * sin_half_2;                                                       \
        nk_##type##_t sin_half_3_sq = sin_half_3 * sin_half_3;                                                       \
        q[0] = (-1 + 2 * sin_half_1_sq) * (-1 + 2 * sin_half_2_sq);                                                  \
        q[1] = 4 * cos_half_2 * cos_half_3 * (-1 + 2 * sin_half_1_sq) * sin_half_2 * sin_half_3 +                    \
               2 * cos_half_1 * sin_half_1 * (-1 + 2 * sin_half_3_sq);                                               \
        q[2] = 4 * cos_half_1 * cos_half_3 * sin_half_1 * sin_half_3 -                                               \
               2 * cos_half_2 * (-1 + 2 * sin_half_1_sq) * sin_half_2 * (-1 + 2 * sin_half_3_sq);                    \
        q[3] = 2 * cos_half_1 * sin_half_1 * (1 - 2 * sin_half_2_sq);                                                \
        q[4] = -8 * cos_half_1 * cos_half_2 * cos_half_3 * sin_half_1 * sin_half_2 * sin_half_3 +                    \
               (-1 + 2 * sin_half_1_sq) * (-1 + 2 * sin_half_3_sq);                                                  \
        q[5] = -2 * cos_half_3 * sin_half_3 + 4 * sin_half_1 *                                                       \
                                                  (cos_half_3 * sin_half_1 * sin_half_3 +                            \
                                                   cos_half_1 * cos_half_2 * sin_half_2 * (-1 + 2 * sin_half_3_sq)); \
        q[6] = 2 * cos_half_2 * sin_half_2;                                                                          \
        q[7] = 2 * cos_half_3 * (1 - 2 * sin_half_2_sq) * sin_half_3;                                                \
        q[8] = (-1 + 2 * sin_half_2_sq) * (-1 + 2 * sin_half_3_sq);                                                  \
    }

#define nk_define_alignments_svd3x3_(type, compute_sqrt, limit)                                                \
    NUMKONG_INLINE void nk_svd3x3_##type##_serial_(nk_##type##_t const *input, nk_##type##_t *svd_left,        \
                                                   nk_##type##_t *svd_diagonal, nk_##type##_t *svd_right) {    \
        /* Past @p limit Jacobi's squares of Aᵀ * A overflow, so A shrinks by a power of two, which          \
         * keeps both factors and scales the singular values back */                                           \
        nk_##type##_t scaled[9], largest = 0, shrink = 1;                                                      \
        for (int cell = 0; cell != 9; ++cell) {                                                                \
            nk_##type##_t const magnitude = input[cell] < 0 ? -input[cell] : input[cell];                      \
            largest = magnitude > largest ? magnitude : largest;                                               \
        }                                                                                                      \
        while (largest * shrink > (limit)) shrink *= (nk_##type##_t)0x1p-16;                                   \
        nk_##type##_t const *a = input;                                                                        \
        if (shrink != 1) {                                                                                     \
            for (int cell = 0; cell != 9; ++cell) scaled[cell] = input[cell] * shrink;                         \
            a = scaled;                                                                                        \
        }                                                                                                      \
        /* Compute Aᵀ * A (symmetric) */                                                                       \
        nk_##type##_t ata[6];                                                                                  \
        ata[0] = nk_sum_three_squares_##type##_serial_(a[0], a[3], a[6]);                                      \
        ata[1] = nk_sum_three_products_##type##_serial_(a[0], a[1], a[3], a[4], a[6], a[7]);                   \
        ata[2] = nk_sum_three_squares_##type##_serial_(a[1], a[4], a[7]);                                      \
        ata[3] = nk_sum_three_products_##type##_serial_(a[0], a[2], a[3], a[5], a[6], a[8]);                   \
        ata[4] = nk_sum_three_products_##type##_serial_(a[1], a[2], a[4], a[5], a[7], a[8]);                   \
        ata[5] = nk_sum_three_squares_##type##_serial_(a[2], a[5], a[8]);                                      \
        /* Jacobi eigenanalysis of Aᵀ * A */                                                                   \
        nk_##type##_t quaternion[4];                                                                           \
        nk_jacobi_eigenanalysis_##type##_serial_(ata, quaternion);                                             \
        nk_quaternion_to_mat3x3_##type##_serial_(quaternion, svd_right);                                       \
        /* B = A * V */                                                                                        \
        nk_##type##_t product[9];                                                                              \
        product[0] = nk_sum_three_products_##type##_serial_(a[0], svd_right[0], a[1], svd_right[3], a[2],      \
                                                            svd_right[6]);                                     \
        product[1] = nk_sum_three_products_##type##_serial_(a[0], svd_right[1], a[1], svd_right[4], a[2],      \
                                                            svd_right[7]);                                     \
        product[2] = nk_sum_three_products_##type##_serial_(a[0], svd_right[2], a[1], svd_right[5], a[2],      \
                                                            svd_right[8]);                                     \
        product[3] = nk_sum_three_products_##type##_serial_(a[3], svd_right[0], a[4], svd_right[3], a[5],      \
                                                            svd_right[6]);                                     \
        product[4] = nk_sum_three_products_##type##_serial_(a[3], svd_right[1], a[4], svd_right[4], a[5],      \
                                                            svd_right[7]);                                     \
        product[5] = nk_sum_three_products_##type##_serial_(a[3], svd_right[2], a[4], svd_right[5], a[5],      \
                                                            svd_right[8]);                                     \
        product[6] = nk_sum_three_products_##type##_serial_(a[6], svd_right[0], a[7], svd_right[3], a[8],      \
                                                            svd_right[6]);                                     \
        product[7] = nk_sum_three_products_##type##_serial_(a[6], svd_right[1], a[7], svd_right[4], a[8],      \
                                                            svd_right[7]);                                     \
        product[8] = nk_sum_three_products_##type##_serial_(a[6], svd_right[2], a[7], svd_right[5], a[8],      \
                                                            svd_right[8]);                                     \
        /* Sort singular values and update V */                                                                \
        nk_sort_singular_values_##type##_serial_(product, svd_right);                                          \
        /* Compute singular values from column norms of sorted B (before QR orthogonalizes them) */            \
        /* These are the true singular values: √(‖colᵢ‖²) */                                                   \
        nk_##type##_t singular_value_squared_0 = nk_sum_three_squares_##type##_serial_(product[0], product[3], \
                                                                                       product[6]);            \
        nk_##type##_t singular_value_squared_1 = nk_sum_three_squares_##type##_serial_(product[1], product[4], \
                                                                                       product[7]);            \
        nk_##type##_t singular_value_squared_2 = nk_sum_three_squares_##type##_serial_(product[2], product[5], \
                                                                                       product[8]);            \
        /* Q-only QR: extract U (the orthogonal factor); R is unused by SVD */                                 \
        nk_qr_orthogonal_factor_##type##_serial_(product, svd_left);                                           \
        /* Singular values go on diagonal positions [0], [4], [8]; callers never read the rest */              \
        svd_diagonal[0] = compute_sqrt(singular_value_squared_0) / shrink;                                     \
        svd_diagonal[4] = compute_sqrt(singular_value_squared_1) / shrink;                                     \
        svd_diagonal[8] = compute_sqrt(singular_value_squared_2) / shrink;                                     \
    }

#define nk_define_alignments_det3x3_(type)                                               \
    NUMKONG_INLINE nk_##type##_t nk_det3x3_##type##_serial_(nk_##type##_t const *m) {    \
        return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + \
               m[2] * (m[3] * m[7] - m[4] * m[6]);                                       \
    }

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

/* Size bias for release. Gated on NDEBUG so Debug builds keep -O0 for stepping. */
#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("s", on)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
#endif
NUMKONG_INLINE nk_f32_t nk_sum_three_products_f32_serial_(nk_f32_t left_0, nk_f32_t right_0, nk_f32_t left_1,
                                                          nk_f32_t right_1, nk_f32_t left_2, nk_f32_t right_2) {
    return left_0 * right_0 + left_1 * right_1 + left_2 * right_2;
}
NUMKONG_INLINE nk_f64_t nk_sum_three_products_f64_serial_(nk_f64_t left_0, nk_f64_t right_0, nk_f64_t left_1,
                                                          nk_f64_t right_1, nk_f64_t left_2, nk_f64_t right_2) {
    nk_f64_t sum = 0.0, compensation = 0.0;
    nk_dot2_f64_serial_(&sum, &compensation, left_0, right_0);
    nk_dot2_f64_serial_(&sum, &compensation, left_1, right_1);
    nk_dot2_f64_serial_(&sum, &compensation, left_2, right_2);
    return nk_f64_compensated_sum_(sum, compensation);
}

NUMKONG_INLINE nk_f32_t nk_sum_three_squares_f32_serial_(nk_f32_t value_0, nk_f32_t value_1, nk_f32_t value_2) {
    return value_0 * value_0 + value_1 * value_1 + value_2 * value_2;
}
NUMKONG_INLINE nk_f64_t nk_sum_three_squares_f64_serial_(nk_f64_t value_0, nk_f64_t value_1, nk_f64_t value_2) {
    nk_f64_t sum = 0.0, compensation = 0.0;
    nk_dot2_f64_serial_(&sum, &compensation, value_0, value_0);
    nk_dot2_f64_serial_(&sum, &compensation, value_1, value_1);
    nk_dot2_f64_serial_(&sum, &compensation, value_2, value_2);
    return nk_f64_compensated_sum_(sum, compensation);
}

NUMKONG_INLINE void nk_rotation_from_svd_f32_serial_(nk_f32_t const *svd_left, nk_f32_t const *svd_right,
                                                     nk_f32_t *rotation) {
    rotation[0] = nk_sum_three_products_f32_serial_( //
        svd_right[0], svd_left[0], svd_right[1], svd_left[1], svd_right[2], svd_left[2]);
    rotation[1] = nk_sum_three_products_f32_serial_( //
        svd_right[0], svd_left[3], svd_right[1], svd_left[4], svd_right[2], svd_left[5]);
    rotation[2] = nk_sum_three_products_f32_serial_( //
        svd_right[0], svd_left[6], svd_right[1], svd_left[7], svd_right[2], svd_left[8]);
    rotation[3] = nk_sum_three_products_f32_serial_( //
        svd_right[3], svd_left[0], svd_right[4], svd_left[1], svd_right[5], svd_left[2]);
    rotation[4] = nk_sum_three_products_f32_serial_( //
        svd_right[3], svd_left[3], svd_right[4], svd_left[4], svd_right[5], svd_left[5]);
    rotation[5] = nk_sum_three_products_f32_serial_( //
        svd_right[3], svd_left[6], svd_right[4], svd_left[7], svd_right[5], svd_left[8]);
    rotation[6] = nk_sum_three_products_f32_serial_( //
        svd_right[6], svd_left[0], svd_right[7], svd_left[1], svd_right[8], svd_left[2]);
    rotation[7] = nk_sum_three_products_f32_serial_( //
        svd_right[6], svd_left[3], svd_right[7], svd_left[4], svd_right[8], svd_left[5]);
    rotation[8] = nk_sum_three_products_f32_serial_( //
        svd_right[6], svd_left[6], svd_right[7], svd_left[7], svd_right[8], svd_left[8]);
}
NUMKONG_INLINE void nk_rotation_from_svd_f64_serial_(nk_f64_t const *svd_left, nk_f64_t const *svd_right,
                                                     nk_f64_t *rotation) {
    rotation[0] = nk_sum_three_products_f64_serial_( //
        svd_right[0], svd_left[0], svd_right[1], svd_left[1], svd_right[2], svd_left[2]);
    rotation[1] = nk_sum_three_products_f64_serial_( //
        svd_right[0], svd_left[3], svd_right[1], svd_left[4], svd_right[2], svd_left[5]);
    rotation[2] = nk_sum_three_products_f64_serial_( //
        svd_right[0], svd_left[6], svd_right[1], svd_left[7], svd_right[2], svd_left[8]);
    rotation[3] = nk_sum_three_products_f64_serial_( //
        svd_right[3], svd_left[0], svd_right[4], svd_left[1], svd_right[5], svd_left[2]);
    rotation[4] = nk_sum_three_products_f64_serial_( //
        svd_right[3], svd_left[3], svd_right[4], svd_left[4], svd_right[5], svd_left[5]);
    rotation[5] = nk_sum_three_products_f64_serial_( //
        svd_right[3], svd_left[6], svd_right[4], svd_left[7], svd_right[5], svd_left[8]);
    rotation[6] = nk_sum_three_products_f64_serial_( //
        svd_right[6], svd_left[0], svd_right[7], svd_left[1], svd_right[8], svd_left[2]);
    rotation[7] = nk_sum_three_products_f64_serial_( //
        svd_right[6], svd_left[3], svd_right[7], svd_left[4], svd_right[8], svd_left[5]);
    rotation[8] = nk_sum_three_products_f64_serial_( //
        svd_right[6], svd_left[6], svd_right[7], svd_left[7], svd_right[8], svd_left[8]);
}

nk_define_alignments_swaps_(f32)
nk_define_alignments_sum_two_products_(f32)
nk_define_alignments_jacobi_(f32, NUMKONG_F32_SVD_GAMMA_, NUMKONG_F32_SVD_CSTAR_, NUMKONG_F32_SVD_SSTAR_)
nk_define_alignments_quaternion_to_mat3x3_(f32)
nk_define_alignments_qr_givens_quaternion_(f32, NUMKONG_F32_SVD_EPSILON_, nk_rsqrt_f32_serial_)
nk_define_alignments_sort_singular_values_(f32)
nk_define_alignments_qr_orthogonal_factor_(f32)

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f32_serial_(nk_f32_t *matrix, nk_f32_t *quaternion) {
    nk_jacobi_init_f32_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f32_t const norm = nk_jacobi_half_angle_f32_serial_(matrix);
            nk_jacobi_conjugate_f32_serial_(axis, nk_rsqrt_f32_serial_(norm), matrix, quaternion);
        }
        // Stop once the off-diagonal mass falls to the unit roundoff, 2⁻²⁴ in F32 and 2⁻⁵³ in F64
        if (nk_jacobi_converged_f32_serial_(matrix, 0x1p-24f)) break;
    }
    nk_f32_t const length_squared = nk_jacobi_length_squared_f32_serial_(quaternion);
    nk_jacobi_rescale_f32_serial_(nk_rsqrt_f32_serial_(length_squared), quaternion);
}

/** Entries up to 2^((max_exponent − 12) / 4) keep every Jacobi term of Aᵀ × A finite. */
nk_define_alignments_svd3x3_(f32, nk_sqrt_f32_serial_, 0x1p29f)
nk_define_alignments_det3x3_(f32)

nk_define_alignments_swaps_(f64)
nk_define_alignments_sum_two_products_(f64)
nk_define_alignments_jacobi_(f64, NUMKONG_F64_SVD_GAMMA_, NUMKONG_F64_SVD_CSTAR_, NUMKONG_F64_SVD_SSTAR_)
nk_define_alignments_quaternion_to_mat3x3_(f64)
nk_define_alignments_qr_givens_quaternion_(f64, NUMKONG_F64_SVD_EPSILON_, nk_rsqrt_f64_serial_)
nk_define_alignments_sort_singular_values_(f64)
nk_define_alignments_qr_orthogonal_factor_(f64)

NUMKONG_INLINE void nk_jacobi_eigenanalysis_f64_serial_(nk_f64_t *matrix, nk_f64_t *quaternion) {
    nk_jacobi_init_f64_serial_(quaternion);
    for (int sweep = 0; sweep != 16; ++sweep) {
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const norm = nk_jacobi_half_angle_f64_serial_(matrix);
            nk_jacobi_conjugate_f64_serial_(axis, nk_rsqrt_f64_serial_(norm), matrix, quaternion);
        }
        if (nk_jacobi_converged_f64_serial_(matrix, 0x1p-53)) break;
    }
    nk_f64_t const length_squared = nk_jacobi_length_squared_f64_serial_(quaternion);
    nk_jacobi_rescale_f64_serial_(nk_rsqrt_f64_serial_(length_squared), quaternion);
}

nk_define_alignments_svd3x3_(f64, nk_sqrt_f64_serial_, 0x1p253)
nk_define_alignments_det3x3_(f64)

/** The traceback steps a cell records: the diagonal, the cell above, or the cell to the left, in
 *  the low bits, and for an alignment whether its left and upper gaps extend rather than open. */
enum {
    nk_alignments_diagonal_k = 1,
    nk_alignments_up_k = 2,
    nk_alignments_left_k = 3,
    nk_alignments_left_extends_k = 4,
    nk_alignments_up_extends_k = 8,
};

/** Two rows of an @c f64 dynamic program, each @c columns + 1 values wide with the virtual column
 *  first, the compensations beside them, two rows of an alignment's upper gaps, the staged row,
 *  the row of scores, and one step byte per cell. */
typedef struct nk_alignments_grid_f64_serial_t {
    nk_f64_t *values[2], *compensations[2], *gaps[2], *gap_compensations[2], *scores, *staged, *staged_compensations;
    nk_u8_t *steps;
    nk_size_t columns, stale_begins[2], stale_ends[2];
    int compensated;
} nk_alignments_grid_f64_serial_t;

/** The bytes of the grid between @p rows and @p columns : two rows each of values, upper gaps and
 *  their compensations, one row of scores, one of staged values and their compensations, and one
 *  step byte per cell; or 0 when they pass the size type. */
NUMKONG_INLINE nk_size_t nk_alignments_grid_bytes_f64_serial_(nk_size_t rows, nk_size_t columns) {
    nk_size_t cells;
    if (columns > NUMKONG_SIZE_MAX / sizeof(nk_f64_t) - 8 || !nk_size_mul_checked_(rows, columns, &cells) ||
        cells > NUMKONG_SIZE_MAX - 63)
        return 0;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_((columns + 1) * sizeof(nk_f64_t), 64);
    nk_size_t const step_bytes = nk_size_round_up_to_multiple_(cells, 64);
    return row_bytes > (NUMKONG_SIZE_MAX - step_bytes) / 11 ? 0 : 11 * row_bytes + step_bytes;
}

/** Carves the grid out of @p workspace and fills both rows with @p outside , the value of a cell no
 *  band covers. */
NUMKONG_INLINE void nk_alignments_grid_init_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t columns,
                                                        void *workspace, nk_f64_t outside, int compensated) {
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_((columns + 1) * sizeof(nk_f64_t), 64);
    nk_byte_t *cursor = (nk_byte_t *)workspace;
    nk_f64_t *rows[11];
    for (int index = 0; index != 11; ++index) rows[index] = (nk_f64_t *)(cursor + index * row_bytes);
    grid->values[0] = rows[0], grid->values[1] = rows[1];
    grid->compensations[0] = rows[2], grid->compensations[1] = rows[3];
    grid->gaps[0] = rows[4], grid->gaps[1] = rows[5];
    grid->gap_compensations[0] = rows[6], grid->gap_compensations[1] = rows[7];
    grid->scores = rows[8], grid->staged = rows[9], grid->staged_compensations = rows[10];
    grid->steps = (nk_u8_t *)(cursor + 11 * row_bytes);
    grid->columns = columns, grid->compensated = compensated;
    // Upper gaps start unreachable, F[−1][j] = −∞, and only alignments read them
    for (nk_size_t index = 0; index <= columns; ++index)
        grid->values[0][index] = grid->values[1][index] = outside,
        grid->compensations[0][index] = grid->compensations[1][index] = 0,
        grid->gaps[0][index] = grid->gaps[1][index] = -NUMKONG_F64_INF,
        grid->gap_compensations[0][index] = grid->gap_compensations[1][index] = 0;
    grid->stale_begins[0] = grid->stale_begins[1] = grid->stale_ends[0] = grid->stale_ends[1] = 0;
}

/** Whether @p x is finite, read from its exponent bits, which fast-math flags can't fold. */
NUMKONG_INLINE int nk_alignments_finite_f64_serial_(nk_f64_t x) {
    nk_u64_t bits;
    nk_copy_bytes_(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/** Whether @p x is NaN, read from its bits, which fast-math flags can't fold. */
NUMKONG_INLINE int nk_alignments_nan_f64_serial_(nk_f64_t x) {
    nk_u64_t bits;
    nk_copy_bytes_(&bits, &x, sizeof(bits));
    return (bits & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
}

/** Whether @p x is NaN, read from its bits, which fast-math flags can't fold. */
NUMKONG_INLINE int nk_alignments_nan_f32_serial_(nk_f32_t x) {
    nk_u32_t bits;
    nk_copy_bytes_(&bits, &x, sizeof(bits));
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

/** Adds @p addend to the value @p sum with its @p compensation , by TwoSum when compensated. */
NUMKONG_INLINE nk_f64_t nk_alignments_add_f64_serial_(nk_f64_t sum, nk_f64_t *compensation, nk_f64_t addend,
                                                      int compensated) {
    nk_f64_t const running_sum = sum + addend;
    if (!compensated) return running_sum;
    nk_f64_t const recovered_addend = running_sum - sum;
    nk_f64_t const error = (sum - (running_sum - recovered_addend)) + (addend - recovered_addend);
    *compensation = nk_alignments_finite_f64_serial_(running_sum) ? *compensation + error : 0;
    return running_sum;
}

/** Gives the band that row @p row 's buffer held two rows ago back to @p outside , so cells beyond
 *  the new band of [ @p begin , @p end ) read as no band covers them. */
NUMKONG_INLINE void nk_alignments_grid_row_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                       nk_size_t begin, nk_size_t end, nk_f64_t outside) {
    int const parity = (int)(row & 1);
    nk_f64_t *values = grid->values[parity], *compensations = grid->compensations[parity];
    nk_f64_t *gaps = grid->gaps[parity], *gap_compensations = grid->gap_compensations[parity];
    for (nk_size_t index = grid->stale_begins[parity]; index < grid->stale_ends[parity]; ++index)
        values[index] = outside, compensations[index] = 0, gaps[index] = -NUMKONG_F64_INF, gap_compensations[index] = 0;
    grid->stale_begins[parity] = begin + 1, grid->stale_ends[parity] = end + 1;
}

/** Opens warping row @p row over the band of [ @p begin , @p end ) and its virtual column D[i][−1],
 *  which no path enters. */
NUMKONG_INLINE void nk_warping_row_init_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                    nk_size_t begin, nk_size_t end) {
    nk_alignments_grid_row_f64_serial_(grid, row, begin, end, NUMKONG_F64_INF);
    nk_size_t const parity = row & 1;
    grid->values[parity][0] = NUMKONG_F64_INF, grid->compensations[parity][0] = 0;
}

/** Stages one warping row over the band, the part every column computes on its own: the lesser of
 *  the diagonal and upper neighbours, the diagonal on ties, with its step. */
NUMKONG_INLINE void nk_warping_stage_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row, nk_size_t begin,
                                                 nk_size_t end) {
    int const parity = (int)(row & 1);
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin; column != end; ++column) {
        nk_f64_t const diagonal = previous[column] + previous_compensations[column];
        nk_f64_t const up = previous[column + 1] + previous_compensations[column + 1];
        int const takes_diagonal = diagonal <= up;
        grid->staged[column - begin] = takes_diagonal ? previous[column] : previous[column + 1];
        grid->staged_compensations[column - begin] = takes_diagonal ? previous_compensations[column]
                                                                    : previous_compensations[column + 1];
        steps[column] = takes_diagonal ? nk_alignments_diagonal_k : nk_alignments_up_k;
    }
}

/** Sweeps one staged warping row along the band, the recurrence every capability shares after its
 *  stage: D[i][j] = C[i][j] + min(D[i−1][j−1], D[i][j−1], D[i−1][j]), ties diagonal, then left,
 *  then up. The scores hold C[i][begin…end). */
NUMKONG_INLINE void nk_warping_sweep_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row, nk_size_t begin,
                                                 nk_size_t end) {
    int const parity = (int)(row & 1);
    nk_f64_t *current = grid->values[parity], *current_compensations = grid->compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin; column != end; ++column) {
        nk_f64_t const staged = grid->staged[column - begin] + grid->staged_compensations[column - begin];
        nk_f64_t const left = current[column] + current_compensations[column];
        // A staged diagonal keeps ties against the left, while left keeps them against a staged up
        int const takes_left = steps[column] == nk_alignments_diagonal_k ? left < staged : left <= staged;
        nk_f64_t value = takes_left ? current[column] : grid->staged[column - begin];
        nk_f64_t compensation = takes_left ? current_compensations[column] : grid->staged_compensations[column - begin];
        if (takes_left) steps[column] = nk_alignments_left_k;
        current[column + 1] = nk_alignments_add_f64_serial_(value, &compensation, grid->scores[column - begin],
                                                            grid->compensated);
        current_compensations[column + 1] = compensation;
    }
}

/** Opens alignment row @p row over the band of [ @p begin , @p end ) and its virtual column
 *  H[i][−1] = 0, the free leading gap of the longer chain. */
NUMKONG_INLINE void nk_alignment_row_init_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                      nk_size_t begin, nk_size_t end) {
    nk_alignments_grid_row_f64_serial_(grid, row, begin, end, -NUMKONG_F64_INF);
    nk_size_t const parity = row & 1;
    grid->values[parity][0] = 0, grid->compensations[parity][0] = 0;
}

/** Stages one alignment row over the band, the part every column computes on its own: the upper
 *  gap F[i][j] = max(H[i−1][j] − open, F[i−1][j] − extend), opening on ties, with its step bit,
 *  and the diagonal H[i−1][j−1] + S[i][j], unreachable when its neighbour is, even beside an
 *  infinite similarity. */
NUMKONG_INLINE void nk_alignment_stage_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                   nk_size_t begin, nk_size_t end, nk_f64_t gap_open,
                                                   nk_f64_t gap_extend) {
    int const parity = (int)(row & 1), compensated = grid->compensated;
    nk_f64_t const *previous = grid->values[parity ^ 1], *previous_compensations = grid->compensations[parity ^ 1];
    nk_f64_t const *previous_gaps = grid->gaps[parity ^ 1];
    nk_f64_t const *previous_gap_compensations = grid->gap_compensations[parity ^ 1];
    nk_f64_t *current_gaps = grid->gaps[parity], *current_gap_compensations = grid->gap_compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    for (nk_size_t column = begin; column != end; ++column) {
        nk_f64_t open_compensation = previous_compensations[column + 1];
        nk_f64_t extend_compensation = previous_gap_compensations[column + 1];
        nk_f64_t const up_open = nk_alignments_add_f64_serial_(previous[column + 1], &open_compensation, -gap_open,
                                                               compensated);
        nk_f64_t const up_extend = nk_alignments_add_f64_serial_(previous_gaps[column + 1], &extend_compensation,
                                                                 -gap_extend, compensated);
        int const opens = up_open + open_compensation >= up_extend + extend_compensation;
        current_gaps[column + 1] = opens ? up_open : up_extend;
        current_gap_compensations[column + 1] = opens ? open_compensation : extend_compensation;
        steps[column] = opens ? 0 : nk_alignments_up_extends_k;
        nk_f64_t diagonal_compensation = previous_compensations[column];
        nk_f64_t const diagonal = nk_alignments_add_f64_serial_(previous[column], &diagonal_compensation,
                                                                grid->scores[column - begin], compensated);
        int const reachable = previous[column] != -NUMKONG_F64_INF;
        grid->staged[column - begin] = reachable ? diagonal : -NUMKONG_F64_INF;
        grid->staged_compensations[column - begin] = reachable ? diagonal_compensation : previous_compensations[column];
    }
}

/** Sweeps one staged alignment row along the band by Gotoh's states, the recurrence every
 *  capability shares after its stage. The row gap is E[i][j] = max(H[i][j−1] − open,
 *  E[i][j−1] − extend), opening on ties. Then H[i][j] = max(diagonal, E[i][j], F[i][j]), ties
 *  diagonal, then E, then F. */
NUMKONG_INLINE void nk_alignment_sweep_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t row,
                                                   nk_size_t begin, nk_size_t end, nk_f64_t gap_open,
                                                   nk_f64_t gap_extend) {
    int const parity = (int)(row & 1), compensated = grid->compensated;
    nk_f64_t *current = grid->values[parity], *current_compensations = grid->compensations[parity];
    nk_f64_t const *current_gaps = grid->gaps[parity], *current_gap_compensations = grid->gap_compensations[parity];
    nk_u8_t *steps = grid->steps + row * grid->columns;
    nk_f64_t left_gap = -NUMKONG_F64_INF, left_gap_compensation = 0; // E[i][−1]
    for (nk_size_t column = begin; column != end; ++column) {
        nk_f64_t open_compensation = current_compensations[column], extend_compensation = left_gap_compensation;
        nk_f64_t const left_open = nk_alignments_add_f64_serial_(current[column], &open_compensation, -gap_open,
                                                                 compensated);
        nk_f64_t const left_extend = nk_alignments_add_f64_serial_(left_gap, &extend_compensation, -gap_extend,
                                                                   compensated);
        if (left_open + open_compensation >= left_extend + extend_compensation)
            left_gap = left_open, left_gap_compensation = open_compensation;
        else
            left_gap = left_extend, left_gap_compensation = extend_compensation,
            steps[column] |= nk_alignments_left_extends_k;
        nk_f64_t const diagonal = grid->staged[column - begin];
        nk_f64_t const diagonal_compensation = grid->staged_compensations[column - begin];
        nk_f64_t const up_gap = current_gaps[column + 1], up_gap_compensation = current_gap_compensations[column + 1];
        nk_f64_t const diagonal_total = diagonal + diagonal_compensation;
        nk_f64_t const left_total = left_gap + left_gap_compensation, up_total = up_gap + up_gap_compensation;
        if (diagonal_total >= left_total && diagonal_total >= up_total)
            current[column + 1] = diagonal, current_compensations[column + 1] = diagonal_compensation,
                             steps[column] |= nk_alignments_diagonal_k;
        else if (left_total >= up_total)
            current[column + 1] = left_gap, current_compensations[column + 1] = left_gap_compensation,
                             steps[column] |= nk_alignments_left_k;
        else
            current[column + 1] = up_gap, current_compensations[column + 1] = up_gap_compensation,
                             steps[column] |= nk_alignments_up_k;
    }
}

/** Reverses the first @p count cells of a path in place, so it reads first pair first. */
NUMKONG_INLINE void nk_alignments_path_reverse_serial_(nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t count) {
    for (nk_size_t front = 0, back = count; front + 1 < back; ++front, --back) {
        nk_u32_t const front_row = path_rows[front], front_column = path_columns[front];
        path_rows[front] = path_rows[back - 1], path_columns[front] = path_columns[back - 1];
        path_rows[back - 1] = front_row, path_columns[back - 1] = front_column;
    }
}

/** Walks an alignment's three states back from H at row @p row and column @p column until it leaves
 *  the grid, and stores its matched pairs first pair first. */
NUMKONG_INLINE nk_size_t nk_alignment_trace_serial_(nk_u8_t const *steps, nk_size_t columns, nk_size_t row,
                                                    nk_size_t column, nk_u32_t *path_rows, nk_u32_t *path_columns) {
    nk_size_t count = 0;
    int state = nk_alignments_diagonal_k; // the matrix the walk stands in: H, or the E or F gap
    for (nk_size_t row_next = row + 1, column_next = column + 1; row_next && column_next;) {
        nk_u8_t const step = steps[(row_next - 1) * columns + column_next - 1];
        if (state == nk_alignments_diagonal_k) state = step & 3;
        if (state == nk_alignments_diagonal_k) {
            path_rows[count] = (nk_u32_t)(row_next - 1), path_columns[count] = (nk_u32_t)(column_next - 1), ++count;
            --row_next, --column_next;
        }
        else if (state == nk_alignments_left_k) {
            if (!(step & nk_alignments_left_extends_k)) state = nk_alignments_diagonal_k;
            --column_next;
        }
        else {
            if (!(step & nk_alignments_up_extends_k)) state = nk_alignments_diagonal_k;
            --row_next;
        }
    }
    nk_alignments_path_reverse_serial_(path_rows, path_columns, count);
    return count;
}

/** The value a row left at @p column , with its compensation. */
NUMKONG_INLINE nk_f64_t nk_alignments_grid_value_f64_serial_(nk_alignments_grid_f64_serial_t const *grid, nk_size_t row,
                                                             nk_size_t column) {
    int const parity = (int)(row & 1);
    return nk_f64_compensated_sum_(grid->values[parity][column + 1], grid->compensations[parity][column + 1]);
}

/** Walks warping's steps back from row @p row and column @p column to the first cell, and stores
 *  every cell of the path first pair first. */
NUMKONG_INLINE nk_size_t nk_warping_trace_serial_(nk_u8_t const *steps, nk_size_t columns, nk_size_t row,
                                                  nk_size_t column, nk_u32_t *path_rows, nk_u32_t *path_columns) {
    nk_size_t count = 0;
    for (nk_size_t row_next = row + 1, column_next = column + 1; row_next && column_next;) {
        nk_u8_t const step = steps[(row_next - 1) * columns + column_next - 1];
        path_rows[count] = (nk_u32_t)(row_next - 1), path_columns[count] = (nk_u32_t)(column_next - 1), ++count;
        if (step != nk_alignments_left_k) --row_next;
        if (step != nk_alignments_up_k) --column_next;
        // Warping is anchored, so its walk ends at the first cell rather than off the grid
        if (row_next == 1 && column_next == 1) {
            path_rows[count] = 0, path_columns[count] = 0, ++count;
            break;
        }
    }
    nk_alignments_path_reverse_serial_(path_rows, path_columns, count);
    return count;
}

/** The power of two whose product with the largest of @p largest_magnitude lands in [1, 2), and 1
 *  for zero or non-finite magnitudes, so values rebase and restore exactly. */
NUMKONG_INLINE nk_f64_t nk_alignments_rebase_serial_(nk_f64_t largest_magnitude) {
    nk_fui64_t bits;
    bits.f = largest_magnitude;
    int exponent = (int)((bits.u >> 52) & 0x7FF);
    if (!(largest_magnitude > 0) || exponent == 0x7FF) return 1;
    if (exponent == 0) exponent = 1;
    int const inverse = 2046 - exponent; // 2^(1023 − (exponent − 1023)), within [2^-1023, 2^1022]
    if (inverse > 0) bits.u = (nk_u64_t)inverse << 52;
    else bits.u = 1ull << 51; // 2^-1023, subnormal but exact
    return bits.f;
}

/** Checks the arguments of a dynamic program against its contract: sizes under 2³², a path of room
 *  for every cell of the longest walk, bands within the columns, and an aligned workspace that
 *  holds the grid. */
NUMKONG_INLINE nk_status_t nk_alignments_validate_serial_(nk_size_t rows, nk_size_t columns,
                                                          nk_u32_t const *band_begins, nk_u32_t const *band_ends,
                                                          nk_size_t path_capacity, void *workspace,
                                                          nk_size_t workspace_bytes) {
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32) || path_capacity < rows + columns)
        return nk_unexpected_dimensions_k;
    if ((band_begins == NUMKONG_NULL) != (band_ends == NUMKONG_NULL)) return nk_unexpected_dimensions_k;
    for (nk_size_t row = 0; band_begins && row != rows; ++row)
        if (band_begins[row] > band_ends[row] || band_ends[row] > columns) return nk_unexpected_dimensions_k;
    if (workspace_bytes && ((nk_size_t)workspace & (nk_default_alignment_k - 1))) return nk_misaligned_k;
    nk_size_t const grid_bytes = nk_alignments_grid_bytes_f64_serial_(rows, columns);
    if (!grid_bytes || workspace_bytes < grid_bytes) return nk_unexpected_dimensions_k;
    return nk_success_k;
}

/** Scans a matrix of @c f64 cells @p stride bytes apart for a NaN, returning 0 on one, and
 *  otherwise leaves its rebasing power of two in @p rebase . */
NUMKONG_INLINE int nk_alignments_scan_f64_serial_(nk_f64_t const *matrix, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t stride, nk_f64_t *rebase) {
    nk_f64_t largest = 0;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f64_t const *cells = (nk_f64_t const *)nk_advance_bytes_const_(matrix, row * stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            if (nk_alignments_nan_f64_serial_(cells[column])) return 0;
            nk_f64_t const magnitude = cells[column] < 0 ? -cells[column] : cells[column];
            if (magnitude > largest && magnitude < NUMKONG_F64_INF) largest = magnitude;
        }
    }
    *rebase = nk_alignments_rebase_serial_(largest);
    return 1;
}

/** @copydoc nk_alignments_scan_f64_serial_ */
NUMKONG_INLINE int nk_alignments_scan_f32_serial_(nk_f32_t const *matrix, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t stride, nk_f64_t *rebase) {
    nk_f64_t largest = 0;
    for (nk_size_t row = 0; row != rows; ++row) {
        nk_f32_t const *cells = (nk_f32_t const *)nk_advance_bytes_const_(matrix, row * stride);
        for (nk_size_t column = 0; column != columns; ++column) {
            if (nk_alignments_nan_f32_serial_(cells[column])) return 0;
            nk_f64_t const magnitude = cells[column] < 0 ? -(nk_f64_t)cells[column] : (nk_f64_t)cells[column];
            if (magnitude > largest && magnitude < NUMKONG_F64_INF) largest = magnitude;
        }
    }
    *rebase = nk_alignments_rebase_serial_(largest);
    return 1;
}

/** Loads the band of [ @p begin , @p end ) of matrix row @p row into the grid's scores, times
 *  @p rebase . */
NUMKONG_INLINE void nk_alignments_load_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_f64_t const *matrix,
                                                   nk_size_t row, nk_size_t stride, nk_size_t begin, nk_size_t end,
                                                   nk_f64_t rebase) {
    nk_f64_t const *cells = (nk_f64_t const *)nk_advance_bytes_const_(matrix, row * stride);
    for (nk_size_t column = begin; column != end; ++column) grid->scores[column - begin] = cells[column] * rebase;
}

/** @copydoc nk_alignments_load_f64_serial_ */
NUMKONG_INLINE void nk_alignments_load_f32_serial_(nk_alignments_grid_f64_serial_t *grid, nk_f32_t const *matrix,
                                                   nk_size_t row, nk_size_t stride, nk_size_t begin, nk_size_t end,
                                                   nk_f64_t rebase) {
    nk_f32_t const *cells = (nk_f32_t const *)nk_advance_bytes_const_(matrix, row * stride);
    for (nk_size_t column = begin; column != end; ++column)
        grid->scores[column - begin] = (nk_f64_t)cells[column] * rebase;
}

NUMKONG_INLINE nk_status_t nk_alignments_workspace_serial_(nk_size_t rows, nk_size_t columns,
                                                           nk_workspace_t *workspace) {
    if (((nk_u64_t)rows >> 32) || ((nk_u64_t)columns >> 32)) return nk_unexpected_dimensions_k;
    nk_size_t const bytes = nk_alignments_grid_bytes_f64_serial_(rows, columns);
    if (!bytes) return nk_unexpected_dimensions_k;
    nk_workspace_fill_device_(workspace, bytes, bytes, 0);
    return nk_success_k;
}

/** Where an alignment ends best: its score and cell, with @c rows as the row while it ends in the
 *  virtual cells, which score zero. */
typedef struct nk_alignment_best_f64_serial_t {
    nk_f64_t value;
    nk_size_t row, column;
} nk_alignment_best_f64_serial_t;

/** Opens a semiglobal alignment, as documented in @c nk_alignment_f64_best , once its arguments
 *  checked and its matrix scanned to @p rebase : a zero virtual row above the first, the free
 *  leading gaps of the shorter chain, and no best cell yet. */
NUMKONG_INLINE void nk_alignment_init_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t rows,
                                                  nk_size_t columns, void *workspace, int compensated,
                                                  nk_alignment_best_f64_serial_t *best) {
    nk_alignments_grid_init_f64_serial_(grid, columns, workspace, -NUMKONG_F64_INF, compensated);
    for (nk_size_t index = 0; index <= columns; ++index) grid->values[1][index] = 0;
    grid->stale_begins[1] = 1, grid->stale_ends[1] = columns + 1;
    best->value = 0, best->row = rows, best->column = columns;
}

/** Keeps the best end among the cells of row @p row that an alignment may end in: its last column
 *  first, then every cell of the last row left to right, so a tie keeps the earlier end. */
NUMKONG_INLINE void nk_alignment_best_f64_serial_(nk_alignments_grid_f64_serial_t const *grid, nk_size_t row,
                                                  nk_size_t begin, nk_size_t end, nk_size_t rows,
                                                  nk_alignment_best_f64_serial_t *best) {
    nk_f64_t value;
    if (end == grid->columns && begin != end) {
        value = nk_alignments_grid_value_f64_serial_(grid, row, end - 1);
        if (value > best->value) best->value = value, best->row = row, best->column = end - 1;
    }
    for (nk_size_t column = begin; row + 1 == rows && column != end; ++column) {
        value = nk_alignments_grid_value_f64_serial_(grid, row, column);
        if (value > best->value) best->value = value, best->row = row, best->column = column;
    }
}

/** Reads an alignment's result back in the units of the matrix, and its path from its best end
 *  unless that is a virtual cell. */
NUMKONG_INLINE nk_f64_t nk_alignment_finalize_f64_serial_(nk_alignments_grid_f64_serial_t const *grid,
                                                          nk_alignment_best_f64_serial_t const *best, nk_size_t rows,
                                                          nk_f64_t rebase, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                          nk_size_t *path_count) {
    if (best->row != rows)
        *path_count = nk_alignment_trace_serial_(grid->steps, grid->columns, best->row, best->column, path_rows,
                                                 path_columns);
    return best->value / rebase;
}

/** Opens warping, as documented in @c nk_warping_f64_best , once its arguments checked and its
 *  matrix scanned: every cell unreachable but the anchor D[−1][−1] = 0 of the first. */
NUMKONG_INLINE void nk_warping_init_f64_serial_(nk_alignments_grid_f64_serial_t *grid, nk_size_t columns,
                                                void *workspace, int compensated) {
    nk_alignments_grid_init_f64_serial_(grid, columns, workspace, NUMKONG_F64_INF, compensated);
    grid->values[1][0] = 0;
}

/** Reads warping's result and path once every row ran: +∞ with no path when the last cell stayed
 *  unreachable, as documented in @c nk_warping_f64_best . */
NUMKONG_INLINE nk_f64_t nk_warping_finalize_f64_serial_(nk_alignments_grid_f64_serial_t const *grid, nk_size_t rows,
                                                        nk_size_t columns, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                        nk_size_t *path_count) {
    nk_f64_t const total = nk_alignments_grid_value_f64_serial_(grid, rows - 1, columns - 1);
    *path_count = 0;
    if (total == NUMKONG_F64_INF || nk_alignments_nan_f64_serial_(total)) return total;
    *path_count = nk_warping_trace_serial_(grid->steps, columns, rows - 1, columns - 1, path_rows, path_columns);
    return total;
}

/** Two rows of an @c f32 warping program, each @c columns + 1 values wide with the virtual column
 *  first, the staged row, the row of costs, and one step byte per cell. */
typedef struct nk_warping_grid_f32_serial_t {
    nk_f32_t *values[2], *staged, *costs;
    nk_u8_t *steps;
    nk_size_t columns;
} nk_warping_grid_f32_serial_t;

/** The bytes of an @c f32 warping grid of up to @p points rows and columns. */
NUMKONG_INLINE nk_size_t nk_warping_grid_bytes_f32_serial_(nk_size_t points) {
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_((points + 1) * sizeof(nk_f32_t), 64);
    return 4 * row_bytes + nk_size_round_up_to_multiple_(points * points, 64);
}

/** Carves an @c f32 warping grid of up to @p points rows and columns out of @p workspace . */
NUMKONG_INLINE void nk_warping_grid_carve_f32_serial_(nk_warping_grid_f32_serial_t *grid, nk_size_t points,
                                                      void *workspace) {
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_((points + 1) * sizeof(nk_f32_t), 64);
    nk_byte_t *cursor = (nk_byte_t *)workspace;
    grid->values[0] = (nk_f32_t *)cursor, grid->values[1] = (nk_f32_t *)(cursor + row_bytes);
    grid->staged = (nk_f32_t *)(cursor + 2 * row_bytes), grid->costs = (nk_f32_t *)(cursor + 3 * row_bytes);
    grid->steps = (nk_u8_t *)(cursor + 4 * row_bytes), grid->columns = points;
}

/** Opens warping over @p columns columns: every cell unreachable but the anchor D[−1][−1] = 0. */
NUMKONG_INLINE void nk_warping_init_f32_serial_(nk_warping_grid_f32_serial_t *grid, nk_size_t columns) {
    grid->columns = columns;
    for (nk_size_t index = 0; index <= columns; ++index)
        grid->values[0][index] = grid->values[1][index] = NUMKONG_F32_INF;
    grid->values[1][0] = 0;
}

/** Sweeps one staged @c f32 warping row, the recurrence every capability shares after its stage,
 *  with the ties of @c nk_warping_sweep_f64_serial_ . */
NUMKONG_INLINE void nk_warping_sweep_f32_serial_(nk_warping_grid_f32_serial_t *grid, nk_size_t row) {
    nk_size_t const columns = grid->columns;
    nk_f32_t *current = grid->values[row & 1];
    nk_u8_t *steps = grid->steps + row * columns;
    current[0] = NUMKONG_F32_INF;
    for (nk_size_t column = 0; column != columns; ++column) {
        nk_f32_t const left = current[column], staged = grid->staged[column];
        int const takes_left = steps[column] == nk_alignments_diagonal_k ? left < staged : left <= staged;
        if (takes_left) steps[column] = nk_alignments_left_k;
        current[column + 1] = (takes_left ? left : staged) + grid->costs[column];
    }
}

/** Starts warping over a matrix of @c f64 costs, as documented in @c nk_warping_f64_best : checks
 *  the arguments, scans the matrix into @p rebase , writes the result that stands before any row
 *  runs, and opens the grid. Returns whether rows remain to run, with @p status final otherwise. */
NUMKONG_INLINE int nk_warping_start_f64_serial_(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                                nk_size_t stride, nk_u32_t const *band_begins,
                                                nk_u32_t const *band_ends, nk_size_t path_capacity,
                                                nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                nk_size_t workspace_bytes, nk_f64_t *rebase,
                                                nk_alignments_grid_f64_serial_t *grid, nk_status_t *status) {
    *status = nk_alignments_validate_serial_(rows, columns, band_begins, band_ends, path_capacity, workspace,
                                             workspace_bytes);
    if (*status != nk_success_k) return 0;
    *path_count = 0, *result = nk_f64_nan_();
    if (!nk_alignments_scan_f64_serial_(costs, rows, columns, stride, rebase)) return 0;
    *result = NUMKONG_F64_INF;
    if (!rows || !columns) return 0;
    nk_warping_init_f64_serial_(grid, columns, workspace, 1);
    return 1;
}

/** Starts warping over a matrix of @c f32 costs, summed in plain @c f64 , as
 *  @c nk_warping_start_f64_serial_ does. */
NUMKONG_INLINE int nk_warping_start_f32_serial_(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                                nk_size_t stride, nk_u32_t const *band_begins,
                                                nk_u32_t const *band_ends, nk_size_t path_capacity,
                                                nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                nk_size_t workspace_bytes, nk_f64_t *rebase,
                                                nk_alignments_grid_f64_serial_t *grid, nk_status_t *status) {
    *status = nk_alignments_validate_serial_(rows, columns, band_begins, band_ends, path_capacity, workspace,
                                             workspace_bytes);
    if (*status != nk_success_k) return 0;
    *path_count = 0, *result = nk_f64_nan_();
    if (!nk_alignments_scan_f32_serial_(costs, rows, columns, stride, rebase)) return 0;
    *result = NUMKONG_F64_INF;
    if (!rows || !columns) return 0;
    nk_warping_init_f64_serial_(grid, columns, workspace, 0);
    return 1;
}

/** Starts a semiglobal alignment of a matrix of @c f64 similarities, as documented in
 *  @c nk_alignment_f64_best : checks the arguments and gaps, scans the matrix into @p rebase ,
 *  writes the result that stands before any row runs, and opens the grid with no best end yet.
 *  Returns whether rows remain to run, with @p status final otherwise. */
NUMKONG_INLINE int nk_alignment_start_f64_serial_(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t stride, nk_u32_t const *band_begins,
                                                  nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                  nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                  void *workspace, nk_size_t workspace_bytes, nk_f64_t *rebase,
                                                  nk_alignments_grid_f64_serial_t *grid,
                                                  nk_alignment_best_f64_serial_t *best, nk_status_t *status) {
    *status = nk_alignments_validate_serial_(rows, columns, band_begins, band_ends, path_capacity, workspace,
                                             workspace_bytes);
    if (*status != nk_success_k) return 0;
    *path_count = 0, *result = nk_f64_nan_();
    if (nk_alignments_nan_f64_serial_(gap_open) || nk_alignments_nan_f64_serial_(gap_extend) ||
        !nk_alignments_scan_f64_serial_(similarities, rows, columns, stride, rebase))
        return 0;
    *result = 0;
    if (!rows || !columns) return 0;
    nk_alignment_init_f64_serial_(grid, rows, columns, workspace, 1, best);
    return 1;
}

/** Starts a semiglobal alignment of a matrix of @c f32 similarities, summed in plain @c f64 , as
 *  @c nk_alignment_start_f64_serial_ does. */
NUMKONG_INLINE int nk_alignment_start_f32_serial_(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t stride, nk_u32_t const *band_begins,
                                                  nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                  nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                  void *workspace, nk_size_t workspace_bytes, nk_f64_t *rebase,
                                                  nk_alignments_grid_f64_serial_t *grid,
                                                  nk_alignment_best_f64_serial_t *best, nk_status_t *status) {
    *status = nk_alignments_validate_serial_(rows, columns, band_begins, band_ends, path_capacity, workspace,
                                             workspace_bytes);
    if (*status != nk_success_k) return 0;
    *path_count = 0, *result = nk_f64_nan_();
    if (nk_alignments_nan_f64_serial_(gap_open) || nk_alignments_nan_f64_serial_(gap_extend) ||
        !nk_alignments_scan_f32_serial_(similarities, rows, columns, stride, rebase))
        return 0;
    *result = 0;
    if (!rows || !columns) return 0;
    nk_alignment_init_f64_serial_(grid, rows, columns, workspace, 0, best);
    return 1;
}

/** Points of a chain, in @c f64 or @c f32 : coordinate @c axis of point @c index sits at
 *  @c points[index × point_step + axis × axis_step] . */
typedef struct nk_alignments_chain_serial_t {
    void const *points;
    nk_size_t point_step, axis_step;
    int wide;
} nk_alignments_chain_serial_t;

NUMKONG_INLINE nk_f64_t nk_alignments_coordinate_serial_(nk_alignments_chain_serial_t const *chain, nk_size_t index,
                                                         int axis) {
    nk_size_t const offset = index * chain->point_step + (nk_size_t)axis * chain->axis_step;
    nk_f64_t const *wide_points = (nk_f64_t const *)chain->points;
    nk_f32_t const *narrow_points = (nk_f32_t const *)chain->points;
    return chain->wide ? wide_points[offset] : (nk_f64_t)narrow_points[offset];
}

/** The passes of a superposition over its pairs: the rebased coordinates of both chains, their
 *  centered products, and the squared residuals of the fit, on its rebases and centroids. */
typedef struct nk_superposition_pass_t {
    nk_alignments_chain_serial_t a, b;
    nk_u32_t const *pairs_a, *pairs_b;
    nk_size_t pairs;
    int compensated;
    nk_f64_t a_rebase, b_rebase, common_rebase, a_to_common, b_to_common;
    nk_f64_t a_centroid[3], b_centroid[3], rotation[9];
} nk_superposition_pass_t;

/** The rebased points of pair @p pair , chain @p a 's and chain @p b 's. */
NUMKONG_INLINE void nk_superposition_points_serial_(nk_superposition_pass_t const *pass, nk_size_t pair,
                                                    nk_f64_t *a_point, nk_f64_t *b_point) {
    for (int axis = 0; axis != 3; ++axis)
        a_point[axis] = nk_alignments_coordinate_serial_(&pass->a, pass->pairs_a[pair], axis) * pass->a_rebase,
        b_point[axis] = nk_alignments_coordinate_serial_(&pass->b, pass->pairs_b[pair], axis) * pass->b_rebase;
}

/** Sums the rebased coordinates of both chains over the pairs into @p sums : chain @p a 's three
 *  axes, then chain @p b 's. */
NUMKONG_INLINE void nk_superposition_coordinates_serial_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    nk_f64_t totals[6] = {0, 0, 0, 0, 0, 0}, errors[6] = {0, 0, 0, 0, 0, 0};
    for (nk_size_t pair = 0; pair != pass->pairs; ++pair) {
        nk_f64_t points[6];
        nk_superposition_points_serial_(pass, pair, points, points + 3);
        for (int entry = 0; entry != 6; ++entry)
            totals[entry] = nk_alignments_add_f64_serial_(totals[entry], &errors[entry], points[entry],
                                                          pass->compensated);
    }
    for (int entry = 0; entry != 6; ++entry) sums[entry] = nk_f64_compensated_sum_(totals[entry], errors[entry]);
}

/** Sums the products of the centered points over the pairs into @p sums , row by row of chain
 *  @p a 's axes. */
NUMKONG_INLINE void nk_superposition_products_serial_(nk_superposition_pass_t const *pass, nk_f64_t *sums) {
    nk_f64_t totals[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, errors[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (nk_size_t pair = 0; pair != pass->pairs; ++pair) {
        nk_f64_t a_point[3], b_point[3];
        nk_superposition_points_serial_(pass, pair, a_point, b_point);
        for (int axis = 0; axis != 3; ++axis)
            a_point[axis] -= pass->a_centroid[axis], b_point[axis] -= pass->b_centroid[axis];
        for (int entry = 0; entry != 9; ++entry)
            totals[entry] = nk_alignments_add_f64_serial_(totals[entry], &errors[entry],
                                                          a_point[entry / 3] * b_point[entry % 3], pass->compensated);
    }
    for (int entry = 0; entry != 9; ++entry) sums[entry] = nk_f64_compensated_sum_(totals[entry], errors[entry]);
}

/** Sums the squared residuals of the fit over the pairs, in the rebase both chains share. */
NUMKONG_INLINE nk_f64_t nk_superposition_residuals_serial_(nk_superposition_pass_t const *pass) {
    nk_f64_t total = 0, error = 0;
    for (nk_size_t pair = 0; pair != pass->pairs; ++pair) {
        nk_f64_t a_point[3], b_point[3];
        nk_superposition_points_serial_(pass, pair, a_point, b_point);
        for (int axis = 0; axis != 3; ++axis)
            a_point[axis] = (a_point[axis] - pass->a_centroid[axis]) * pass->a_to_common,
            b_point[axis] = (b_point[axis] - pass->b_centroid[axis]) * pass->b_to_common;
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const delta = pass->rotation[axis * 3] * a_point[0] + pass->rotation[axis * 3 + 1] * a_point[1] +
                                   pass->rotation[axis * 3 + 2] * a_point[2] - b_point[axis];
            total = nk_alignments_add_f64_serial_(total, &error, delta * delta, pass->compensated);
        }
    }
    return nk_f64_compensated_sum_(total, error);
}

/** Writes the fit a superposition takes while undefined: NaN everywhere. */
NUMKONG_INLINE void nk_superposition_undefined_serial_(nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    for (int cell = 0; cell != 9; ++cell) rotation[cell] = nk_f64_nan_();
    translation[0] = translation[1] = translation[2] = *rmsd = nk_f64_nan_();
}

/** Opens the proper rigid fit taking chain @p a onto chain @p b over the given pairs, as documented
 *  in @c nk_superposition_f64_best : writes the identity, or NaN when a matched coordinate is NaN
 *  or infinite, and fills @p pass with both chains' rebases. Returns whether pairs remain. */
NUMKONG_INLINE int nk_superposition_init_serial_(nk_superposition_pass_t *pass, nk_alignments_chain_serial_t const *a,
                                                 nk_alignments_chain_serial_t const *b, nk_u32_t const *pairs_a,
                                                 nk_u32_t const *pairs_b, nk_size_t pairs, int compensated,
                                                 nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    nk_f64_t a_largest = 0, b_largest = 0;
    for (nk_size_t pair = 0; pair != pairs; ++pair)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t const a_value = nk_alignments_coordinate_serial_(a, pairs_a[pair], axis);
            nk_f64_t const b_value = nk_alignments_coordinate_serial_(b, pairs_b[pair], axis);
            // A NaN or an infinity in either matched set leaves the fit undefined
            if (!nk_alignments_finite_f64_serial_(a_value) || !nk_alignments_finite_f64_serial_(b_value)) {
                nk_superposition_undefined_serial_(rotation, translation, rmsd);
                return 0;
            }
            nk_f64_t const a_magnitude = a_value < 0 ? -a_value : a_value;
            nk_f64_t const b_magnitude = b_value < 0 ? -b_value : b_value;
            a_largest = a_magnitude > a_largest ? a_magnitude : a_largest;
            b_largest = b_magnitude > b_largest ? b_magnitude : b_largest;
        }
    for (int cell = 0; cell != 9; ++cell) rotation[cell] = cell % 4 ? 0 : 1;
    translation[0] = translation[1] = translation[2] = *rmsd = 0;
    if (!pairs) return 0;
    pass->a = *a, pass->b = *b, pass->pairs_a = pairs_a, pass->pairs_b = pairs_b, pass->pairs = pairs;
    pass->compensated = compensated;
    pass->a_rebase = nk_alignments_rebase_serial_(a_largest), pass->b_rebase = nk_alignments_rebase_serial_(b_largest);
    // Residuals share the rebase of the larger chain, which the other's reaches by a power of two
    pass->common_rebase = pass->a_rebase < pass->b_rebase ? pass->a_rebase : pass->b_rebase;
    pass->a_to_common = pass->common_rebase / pass->a_rebase, pass->b_to_common = pass->common_rebase / pass->b_rebase;
    return 1;
}

/** Keeps both centroids from the summed coordinates @p sums . */
NUMKONG_INLINE void nk_superposition_centroids_serial_(nk_superposition_pass_t *pass, nk_f64_t const *sums) {
    for (int axis = 0; axis != 3; ++axis)
        pass->a_centroid[axis] = sums[axis] / (nk_f64_t)pass->pairs,
        pass->b_centroid[axis] = sums[3 + axis] / (nk_f64_t)pass->pairs;
}

/** The proper rotation of Kabsch from the summed products @p products of at least 3 pairs: chains
 *  keep their handedness, so a reflection flips the last singular vector. */
NUMKONG_INLINE void nk_superposition_rotation_serial_(nk_f64_t *products, nk_f64_t *rotation) {
    nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f64_serial_(products, svd_left, svd_diagonal, svd_right);
    nk_rotation_from_svd_f64_serial_(svd_left, svd_right, rotation);
    if (nk_det3x3_f64_serial_(rotation) >= 0) return;
    svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
    nk_rotation_from_svd_f64_serial_(svd_left, svd_right, rotation);
}

/** Writes the translation of the fit @p rotation in input units, subtracting in the common rebase
 *  so a finite translation between clouds near the range's edge stays finite, and keeps the
 *  rotation for the residuals. */
NUMKONG_INLINE void nk_superposition_translation_serial_(nk_superposition_pass_t *pass, nk_f64_t const *rotation,
                                                         nk_f64_t *translation) {
    for (int axis = 0; axis != 3; ++axis) {
        nk_f64_t const rotated = rotation[axis * 3] * pass->a_centroid[0] +
                                 rotation[axis * 3 + 1] * pass->a_centroid[1] +
                                 rotation[axis * 3 + 2] * pass->a_centroid[2];
        translation[axis] = (pass->b_centroid[axis] * pass->b_to_common - rotated * pass->a_to_common) /
                            pass->common_rebase;
    }
    for (int cell = 0; cell != 9; ++cell) pass->rotation[cell] = rotation[cell];
}

/** The RMSD of the fit from its summed squared residuals @p squares , in input units. */
NUMKONG_INLINE nk_f64_t nk_superposition_rmsd_serial_(nk_superposition_pass_t const *pass, nk_f64_t squares) {
    return nk_sqrt_f64_serial_(squares / (nk_f64_t)pass->pairs) / pass->common_rebase;
}

/** The proper rigid fit taking chain @p a onto chain @p b over the given pairs, as documented in
 *  @c nk_superposition_f64_best , with sums compensated when @p compensated is set. */
NUMKONG_INLINE void nk_superposition_chains_serial_(nk_alignments_chain_serial_t const *a,
                                                    nk_alignments_chain_serial_t const *b, nk_u32_t const *pairs_a,
                                                    nk_u32_t const *pairs_b, nk_size_t pairs, int compensated,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd) {
    nk_superposition_pass_t pass;
    nk_f64_t sums[9];
    if (!nk_superposition_init_serial_(&pass, a, b, pairs_a, pairs_b, pairs, compensated, rotation, translation, rmsd))
        return;
    nk_superposition_coordinates_serial_(&pass, sums);
    nk_superposition_centroids_serial_(&pass, sums);
    if (pairs >= 3) {
        nk_superposition_products_serial_(&pass, sums);
        nk_superposition_rotation_serial_(sums, rotation);
    }
    nk_superposition_translation_serial_(&pass, rotation, translation);
    *rmsd = nk_superposition_rmsd_serial_(&pass, nk_superposition_residuals_serial_(&pass));
}

/** Checks the counts and pair indices of a superposition against its contract. */
NUMKONG_INLINE int nk_superposition_shape_valid_(nk_size_t a_count, nk_size_t b_count, nk_u32_t const *pairs_a,
                                                 nk_u32_t const *pairs_b, nk_size_t pairs) {
    if (((nk_u64_t)a_count >> 32) || ((nk_u64_t)b_count >> 32) || ((nk_u64_t)pairs >> 32)) return 0;
    for (nk_size_t pair = 0; pair != pairs; ++pair)
        if (pairs_a[pair] >= a_count || pairs_b[pair] >= b_count) return 0;
    return 1;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_ALIGNMENTS

NUMKONG_API nk_status_t nk_alignment_workspace_f64_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_workspace_f32_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    return nk_alignments_workspace_serial_(rows, columns, workspace);
}

NUMKONG_API nk_status_t nk_alignment_f64_serial(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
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
        nk_alignment_row_init_f64_serial_(&grid, row, begin, end);
        nk_alignment_stage_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finalize_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_serial(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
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
        nk_alignment_row_init_f64_serial_(&grid, row, begin, end);
        nk_alignment_stage_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_sweep_f64_serial_(&grid, row, begin, end, open, extend);
        nk_alignment_best_f64_serial_(&grid, row, begin, end, rows, &best);
    }
    *result = nk_alignment_finalize_f64_serial_(&grid, &best, rows, rebase, path_rows, path_columns, path_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f64_serial(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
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
        nk_warping_row_init_f64_serial_(&grid, row, begin, end);
        nk_warping_stage_f64_serial_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finalize_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_warping_f32_serial(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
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
        nk_warping_row_init_f64_serial_(&grid, row, begin, end);
        nk_warping_stage_f64_serial_(&grid, row, begin, end);
        nk_warping_sweep_f64_serial_(&grid, row, begin, end);
    }
    *result = nk_warping_finalize_f64_serial_(&grid, rows, columns, path_rows, path_columns, path_count) / rebase;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_superposition_f64_serial(nk_f64_t const *a_points, nk_size_t a_count,
                                                    nk_f64_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_(a_count, b_count, pairs_a, pairs_b, pairs)) return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 1}, b = {b_points, 3, 1, 1};
    nk_superposition_chains_serial_(&a, &b, pairs_a, pairs_b, pairs, 1, rotation, translation, rmsd);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_superposition_f32_serial(nk_f32_t const *a_points, nk_size_t a_count,
                                                    nk_f32_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(stream);
    if (!nk_superposition_shape_valid_(a_count, b_count, pairs_a, pairs_b, pairs)) return nk_unexpected_dimensions_k;
    nk_alignments_chain_serial_t const a = {a_points, 3, 1, 0}, b = {b_points, 3, 1, 0};
    nk_superposition_chains_serial_(&a, &b, pairs_a, pairs_b, pairs, 0, rotation, translation, rmsd);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ALIGNMENTS

#endif // NUMKONG_TARGET_SERIAL

#undef NUMKONG_F32_SVD_GAMMA_
#undef NUMKONG_F32_SVD_CSTAR_
#undef NUMKONG_F32_SVD_SSTAR_
#undef NUMKONG_F32_SVD_EPSILON_
#undef NUMKONG_F64_SVD_GAMMA_
#undef NUMKONG_F64_SVD_CSTAR_
#undef NUMKONG_F64_SVD_SSTAR_
#undef NUMKONG_F64_SVD_EPSILON_
#undef nk_define_alignments_swaps_
#undef nk_define_alignments_sum_two_products_
#undef nk_define_alignments_jacobi_
#undef nk_define_alignments_quaternion_to_mat3x3_
#undef nk_define_alignments_qr_givens_quaternion_
#undef nk_define_alignments_sort_singular_values_
#undef nk_define_alignments_qr_orthogonal_factor_
#undef nk_define_alignments_svd3x3_
#undef nk_define_alignments_det3x3_

#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("", on)
#elif defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ALIGNMENTS_SERIAL_H
