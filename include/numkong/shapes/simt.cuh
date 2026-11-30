/**
 *  @file include/numkong/shapes/simt.cuh
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief Many-to-many shape distances between 3D point clouds on the SIMT cores of CUDA and ROCm.
 *
 *  @sa c/numkong/shapes.h
 *  @sa include/numkong/shapes/serial.h
 *
 *  The serial network simplex solves the transport between uniform weights as integer masses, each
 *  of n row points supplying m units and each of m column points taking n. Here one block, a team,
 *  solves the same linear program by successive shortest paths with potentials: Dijkstra over the
 *  reduced costs closes one column per step, every thread scanning its columns a team apart, and a
 *  closed column without demand passes its distance on to the rows shipping into it, as those arcs
 *  are tight. Each path ships the least of the source's supply, the sink's demand and the flows it
 *  runs back along. Arc costs come from the coordinates on the fly, and the positive arcs live in
 *  one list per column. The potentials of f32 clouds stay in F64 like the serial duals. Those of
 *  f16 clouds are 64-bit fixed point on a grid anchored at the pair's squared radii, which holds
 *  their F32 costs and keeps every sum of them exact.
 *
 *  The first solve of a flip starts from column and row reductions, shipping along every arc they
 *  leave tight. Each later round walks potentials out of the last plan that leave it tight under
 *  the new rotation, and returns only the rows a cheaper column now undercuts.
 *
 *  Equal clouds make assignments, where those paths stay short, but unequal ones make staircases
 *  of small flows, where each path ships a few units over dozens of steps. Those run the serial
 *  network simplex instead, from its northwest corner and warm across rounds, with every block of
 *  arcs priced across the team. An f16 team of one warp keeps the tree in preorder, so the subtree
 *  each pivot moves shifts across its lanes, while f32 and wider teams pivot on one thread. A team
 *  of one warp folds its reductions through shuffles and wider ones through shared memory, and
 *  their 3 × 3 SVD repeats the serial McAdams iterations operation by operation.
 *
 *  The warp bodies score one pair on a team of one warp or of every warp of the block, each warp
 *  solving its share of the 8 flips and the starts of the plans it kept over a scratch span the
 *  caller keeps per warp, for a graph walk scoring a query against its candidates. Every flip runs
 *  on one 32-lane team, a whole warp, so a pair scores alike on any number of warps.
 */
#ifndef NUMKONG_SHAPES_SIMT_CUH
#define NUMKONG_SHAPES_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/shapes/serial.h" // `nk_shapes_packed_header_f64_t`, `nk_shapes_alignment_k`
#include "numkong/cast/simt.cuh"   // `nk_f16_to_f32_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Serial Arithmetic

/** Reciprocal square root as @c nk_rsqrt_f64_serial_ seeds and refines it. */
NUMKONG_DEVICE nk_f64_t nk_rsqrt_f64_simt_(nk_f64_t number) {
    nk_u64_t bits = (nk_u64_t)__double_as_longlong(number);
    nk_u64_t const result_mask = (nk_u64_t)0 - (bits != 0x7FF0000000000000ULL);
    int const subnormal = bits - 1 < 0x000FFFFFFFFFFFFFULL;
    number = (number == NUMKONG_F64_INF ? 1.0 : number) * (subnormal ? 0x1p54 : 1.0);
    bits = 0x5FE6EB50C7B537A9ULL - ((nk_u64_t)__double_as_longlong(number) >> 1);
    nk_f64_t y = __longlong_as_double((long long)bits), half_number_y_squared;
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    half_number_y_squared = 0.5 * number * y * y;
    y = y * (1.5 - half_number_y_squared);
    bits = (nk_u64_t)__double_as_longlong(subnormal ? 0x1p27 : 1.0) & result_mask;
    return y * __longlong_as_double((long long)bits);
}

NUMKONG_DEVICE nk_f64_t nk_sqrt_f64_simt_(nk_f64_t number) {
    nk_f64_t const positive = number < 0 ? 0 : number;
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

NUMKONG_DEVICE void nk_quaternion_to_mat3x3_f64_simt_(nk_f64_t const *quaternion, nk_f64_t *matrix) {
    nk_f64_t const w = quaternion[3], x = quaternion[0], y = quaternion[1], z = quaternion[2];
    nk_f64_t const xx = x * x, yy = y * y, zz = z * z, xz = x * z, xy = x * y, yz = y * z;
    nk_f64_t const wx = w * x, wy = w * y, wz = w * z;
    matrix[0] = 1 - 2 * (yy + zz), matrix[1] = 2 * (xy - wz), matrix[2] = 2 * (xz + wy);
    matrix[3] = 2 * (xy + wz), matrix[4] = 1 - 2 * (xx + zz), matrix[5] = 2 * (yz - wx);
    matrix[6] = 2 * (xz - wy), matrix[7] = 2 * (yz + wx), matrix[8] = 1 - 2 * (xx + yy);
}

NUMKONG_DEVICE void nk_jacobi_eigenanalysis_f64_simt_(nk_f64_t *s11, nk_f64_t *s21, nk_f64_t *s22, nk_f64_t *s31,
                                                      nk_f64_t *s32, nk_f64_t *s33, nk_f64_t *quaternion) {
    quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;
    for (int iteration = 0; iteration < 16; iteration++) {
        nk_jacobi_conjugation_f64_simt_(0, 1, 2, s11, s21, s22, s31, s32, s33, quaternion);
        nk_jacobi_conjugation_f64_simt_(1, 2, 0, s11, s21, s22, s31, s32, s33, quaternion);
        nk_jacobi_conjugation_f64_simt_(2, 0, 1, s11, s21, s22, s31, s32, s33, quaternion);
        nk_f64_t const off_diagonal = *s21 * *s21 + *s31 * *s31 + *s32 * *s32;
        nk_f64_t const diagonal = *s11 * *s11 + *s22 * *s22 + *s33 * *s33;
        if (off_diagonal <= 0x1p-53 * 0x1p-53 * diagonal) break;
    }
    nk_f64_t const norm = nk_rsqrt_f64_simt_(
        nk_sum_two_products_f64_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f64_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= norm, quaternion[1] *= norm, quaternion[2] *= norm, quaternion[3] *= norm;
}

NUMKONG_DEVICE void nk_qr_givens_quaternion_f64_simt_(nk_f64_t a1, nk_f64_t a2, nk_f64_t *cos_half,
                                                      nk_f64_t *sin_half) {
    nk_f64_t const epsilon = 1e-12;
    nk_f64_t const squares = a1 * a1 + a2 * a2;
    nk_f64_t rho = squares * nk_rsqrt_f64_simt_(squares);
    rho = squares > epsilon ? rho : 0;
    *sin_half = rho > epsilon ? a2 : 0;
    nk_f64_t const absolute_a1 = a1 < 0 ? -a1 : a1;
    *cos_half = absolute_a1 + (rho > epsilon ? rho : epsilon);
    if (a1 < 0) {
        nk_f64_t const swapped = *sin_half;
        *sin_half = *cos_half, *cos_half = swapped;
    }
    nk_f64_t const w = nk_rsqrt_f64_simt_((*cos_half) * (*cos_half) + (*sin_half) * (*sin_half));
    *cos_half *= w, *sin_half *= w;
}

NUMKONG_DEVICE void nk_negating_swap_f64_simt_(int condition, nk_f64_t *x, nk_f64_t *y) {
    nk_f64_t const negated = -*x;
    *x = condition ? *y : *x;
    *y = condition ? negated : *y;
}

NUMKONG_DEVICE void nk_sort_singular_values_f64_simt_(nk_f64_t *b, nk_f64_t *v) {
    nk_f64_t norm_0 = b[0] * b[0] + b[3] * b[3] + b[6] * b[6];
    nk_f64_t norm_1 = b[1] * b[1] + b[4] * b[4] + b[7] * b[7];
    nk_f64_t norm_2 = b[2] * b[2] + b[5] * b[5] + b[8] * b[8];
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
    nk_f64_t cos_half_1, sin_half_1, cos_half_2, sin_half_2, cos_half_3, sin_half_3, cos_theta, sin_theta;
    nk_qr_givens_quaternion_f64_simt_(input[0], input[3], &cos_half_1, &sin_half_1);
    cos_theta = 1 - 2 * sin_half_1 * sin_half_1;
    sin_theta = 2 * cos_half_1 * sin_half_1;
    nk_f64_t const rotated_1 = cos_theta * input[1] + sin_theta * input[4];
    nk_f64_t const rotated_4 = -sin_theta * input[1] + cos_theta * input[4];
    nk_f64_t const rotated_7 = input[7];
    nk_qr_givens_quaternion_f64_simt_(input[0] * cos_theta + sin_theta * input[3], input[6], &cos_half_2, &sin_half_2);
    cos_theta = 1 - 2 * sin_half_2 * sin_half_2;
    sin_theta = 2 * cos_half_2 * sin_half_2;
    nk_f64_t const remaining_7 = -sin_theta * rotated_1 + cos_theta * rotated_7;
    nk_qr_givens_quaternion_f64_simt_(rotated_4, remaining_7, &cos_half_3, &sin_half_3);
    nk_f64_t const sin_half_1_squared = sin_half_1 * sin_half_1;
    nk_f64_t const sin_half_2_squared = sin_half_2 * sin_half_2;
    nk_f64_t const sin_half_3_squared = sin_half_3 * sin_half_3;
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

/** The McAdams SVD of @c nk_svd3x3_f64_serial_ : left factor, singular values on the diagonal
 *  positions, and right factor of the row-major @p a . */
NUMKONG_DEVICE void nk_svd3x3_f64_simt_(nk_f64_t const *input, nk_f64_t *svd_left, nk_f64_t *svd_diagonal,
                                        nk_f64_t *svd_right) {
    // Past 2²⁵³ Jacobi's squares of Aᵀ × A overflow, so A shrinks by a power of two, as in serial
    nk_f64_t a[9], largest = 0, shrink = 1;
    for (int cell = 0; cell != 9; ++cell) {
        nk_f64_t const magnitude = input[cell] < 0 ? -input[cell] : input[cell];
        largest = magnitude > largest ? magnitude : largest;
    }
    while (largest * shrink > 0x1p253) shrink *= 0x1p-16;
    for (int cell = 0; cell != 9; ++cell) a[cell] = input[cell] * shrink;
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
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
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
    nk_f32_t a[9], largest = 0, shrink = 1;
    for (int cell = 0; cell != 9; ++cell) {
        nk_f32_t const magnitude = input[cell] < 0 ? -input[cell] : input[cell];
        largest = magnitude > largest ? magnitude : largest;
    }
    while (largest * shrink > 0x1p29f) shrink *= 0x1p-16f;
    for (int cell = 0; cell != 9; ++cell) a[cell] = input[cell] * shrink;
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

#pragma region Transport Network

/** One team's transport between up to @c rows row points and @c columns column points: residual
 *  supplies and demands as integer masses, potentials, the Dijkstra state, and the positive arcs,
 *  each in the list of its column. A plan never holds more than n + m arcs: the simplex keeps a
 *  spanning tree, and shortest paths run only between equal clouds, where every path ships a whole
 *  row and each row and column keeps one arc. The state lives in the block's shared memory when it
 *  fits, or in global memory for a team of one or more blocks. A team with no @c team_values is one
 *  warp, whose scans fold through shuffles and whose barrier is its own. */
typedef struct {
    nk_u64_t *team_values;
    nk_u32_t *row_supplies;
    nk_u32_t *row_reached_columns;
    nk_u32_t *row_reached_arcs;
    nk_u32_t *column_demands;
    nk_u32_t *column_predecessors;
    nk_u32_t *column_arcs;
    nk_u32_t *column_closed;
    nk_u32_t *arc_rows;
    nk_u32_t *arc_flows;
    nk_u32_t *arc_next;

    /** The plan as rows' lists, rebuilt by each warm start: every arc's column, and its next arc of
     *  the same row, from each row's first, and the order the start visits rows and columns in. */
    nk_u32_t *arc_columns;
    nk_u32_t *arc_row_next;
    nk_u32_t *row_arcs;
    nk_u32_t *visits;
    nk_u32_t *team_indices;

    /** The head of the free arcs. */
    nk_u32_t *free_arcs;

    /** The network simplex's spanning tree over row then column nodes, as the serial solver keeps
     *  it: each node's parent, the flow on the arc to it, its depth, first child and siblings. */
    nk_u32_t *tree_parents, *tree_flows, *tree_depths, *tree_first_children, *tree_next_siblings,
        *tree_previous_siblings;

    /** The same tree in preorder, which an f16 team of one warp keeps over the depths and child
     *  lists: each position's node, each node's position and subtree size, and the span of the
     *  preorder a pivot copies aside. */
    nk_u32_t *tree_order, *tree_positions, *tree_sizes, *tree_spare;

    /** Where a team of several blocks meets in global memory: their arrival count and generation,
     *  then each block's argmins and sums for the others to fold. Null for a team of one block. */
    nk_u32_t *team_meeting;

    /** The potentials, Dijkstra distances and tree potentials of a pair of f16 clouds as 64-bit
     *  fixed point: every F32 cost, capped at @c fixed_cap , scales by @c fixed_scales onto a grid
     *  that sums of them never leave, so no reduced cost is rounding. The F64 state of f32 clouds
     *  takes the same words through @c nk_shapes_potentials_f64_simt_t . */
    nk_i64_t *fixed_row_potentials, *fixed_column_potentials, *fixed_distances, *fixed_tree_potentials;

    /** The serial tolerance of the pair's scale on the grid: no reduced cost below its negation
     *  enters. */
    nk_i64_t fixed_tolerance;

    /** The grid's scale as two powers of two that stay normal, and the cap every cost takes first,
     *  NaN among them. */
    nk_f32_t fixed_scales[2], fixed_cap;

    /** The Frank-Wolfe gradient whose negation, shifted down by @c gradient_shift , replaces the
     *  squared distances as the arcs' costs on the grid. Null for Wasserstein-Procrustes. */
    nk_i64_t const *gradient;
    int gradient_shift;
    nk_u32_t rows, columns, arcs;

    /** This thread's index in the team and the team's threads, a whole number of blocks. */
    unsigned thread, team;
} nk_shapes_network_simt_t;

/** The F64 state of a pair of f32 clouds in the network's 64-bit words: the potentials, the
 *  Dijkstra distances and the tree potentials, with the serial tolerance of the pair's scale, no
 *  reduced cost above whose negation enters. */
typedef struct {
    nk_f64_t *row_potentials, *column_potentials, *distances, *tree_potentials;
    nk_f64_t tolerance;
} nk_shapes_potentials_f64_simt_t;

enum {

    /** Doubles each thread keeps in the team scratch: an argmin's two halves, or a plan's cost and
     *  cross-covariance. */
    nk_shapes_team_values_simt_k = 10,

    /** The most blocks a team spans. */
    nk_shapes_team_blocks_simt_k = 16,

    /** Bytes where a team of several blocks meets: the barrier, then 2 argmins and 10 sums of
     *  doubles per block, then the argmins' indices. */
    nk_shapes_meeting_bytes_simt_k = 64 + (2 + nk_shapes_team_values_simt_k) * nk_shapes_team_blocks_simt_k * 8 +
        2 * nk_shapes_team_blocks_simt_k * 4,
};

/** Bytes of a block's team scratch in shared memory for @p threads threads. */
NUMKONG_CONSTEXPR nk_size_t nk_shapes_scratch_bytes_simt_(nk_size_t threads) {
    return nk_shapes_team_values_simt_k * threads * sizeof(nk_f64_t) + 2 * threads * sizeof(nk_u32_t);
}

/** Bytes of one team's network and its two point arrays of @p point_bytes per coordinate, for
 *  clouds of up to @p rows and @p columns points. The shortest-path arrays and the simplex tree
 *  share one region, as a pair runs only one of the two solvers. */
NUMKONG_CONSTEXPR nk_size_t nk_shapes_state_bytes_simt_(nk_size_t rows, nk_size_t columns, nk_size_t point_bytes) {
    nk_size_t const arcs = rows + columns;
    nk_size_t const common_bytes = nk_size_divide_round_up_(3 * (rows + columns) * point_bytes, sizeof(nk_f64_t)) *
                                       sizeof(nk_f64_t) +
                                   (columns + 3 * arcs + 1) * sizeof(nk_u32_t);
    nk_size_t const paths_bytes = (rows + 2 * columns) * sizeof(nk_f64_t) +
                                  (5 * rows + 4 * columns + 2 * arcs) * sizeof(nk_u32_t);
    nk_size_t const tree_bytes = (rows + columns) * (sizeof(nk_f64_t) + 6 * sizeof(nk_u32_t));
    return nk_size_round_up_to_multiple_(common_bytes, sizeof(nk_f64_t)) +
           (paths_bytes > tree_bytes ? paths_bytes : tree_bytes);
}

/** Bytes of shared memory for a block of @p threads holding the whole state of its clouds. */
NUMKONG_INLINE nk_size_t nk_shapes_team_bytes_simt_(nk_size_t rows, nk_size_t columns, nk_size_t threads,
                                                    nk_size_t point_bytes) {
    return nk_shapes_scratch_bytes_simt_(threads) + nk_shapes_state_bytes_simt_(rows, columns, point_bytes);
}

/** Carves the block's team scratch from @p scratch and the network of @p rows and @p columns
 *  points from @p state , after the two point arrays of @p point_bytes per coordinate, sized by
 *  the launch's largest clouds, for a team of this block alone. */
NUMKONG_DEVICE void nk_shapes_network_carve_simt_(void *scratch, void *state, nk_u32_t largest_rows,
                                                  nk_u32_t largest_columns, nk_u32_t rows, nk_u32_t columns,
                                                  nk_size_t point_bytes, nk_shapes_network_simt_t *network) {
    nk_u32_t const arcs = largest_rows + largest_columns, nodes = largest_rows + largest_columns;
    // Warps carve no team scratch: their teams reduce through shuffles
    network->team_values = (nk_u64_t *)scratch;
    network->team_indices = scratch ? (nk_u32_t *)(network->team_values + nk_shapes_team_values_simt_k * blockDim.x)
                                    : NUMKONG_NULL;
    nk_i64_t *states = (nk_i64_t *)state +
                       nk_size_divide_round_up_(3 * (largest_rows + largest_columns) * point_bytes, sizeof(nk_i64_t));
    nk_u32_t *words = (nk_u32_t *)states;
    network->column_arcs = words, words += largest_columns;
    network->arc_rows = words, words += arcs;
    network->arc_flows = words, words += arcs;
    network->arc_next = words, words += arcs;
    network->free_arcs = words, words += 1;
    char *shared_region = (char *)state +
                          nk_size_round_up_to_multiple_((nk_size_t)((char *)words - (char *)state), sizeof(nk_i64_t));
    states = (nk_i64_t *)shared_region;
    network->fixed_row_potentials = states, states += largest_rows;
    network->fixed_column_potentials = states, states += largest_columns;
    network->fixed_distances = states, states += largest_columns;
    words = (nk_u32_t *)states;
    network->row_supplies = words, words += largest_rows;
    network->row_reached_columns = words, words += largest_rows;
    network->row_reached_arcs = words, words += largest_rows;
    network->column_demands = words, words += largest_columns;
    network->column_predecessors = words, words += largest_columns;
    network->column_closed = words, words += largest_columns;
    network->arc_columns = words, words += arcs;
    network->arc_row_next = words, words += arcs;
    network->row_arcs = words, words += largest_rows;
    network->visits = words;
    network->fixed_tree_potentials = (nk_i64_t *)shared_region;
    network->fixed_tolerance = 0, network->fixed_scales[0] = network->fixed_scales[1] = network->fixed_cap = 0;
    network->gradient = NUMKONG_NULL, network->gradient_shift = 0;
    nk_u32_t *tree_words = (nk_u32_t *)(network->fixed_tree_potentials + nodes);
    network->tree_parents = tree_words, network->tree_flows = tree_words + nodes;
    network->tree_depths = tree_words + 2 * nodes, network->tree_first_children = tree_words + 3 * nodes;
    network->tree_next_siblings = tree_words + 4 * nodes, network->tree_previous_siblings = tree_words + 5 * nodes;
    network->tree_order = network->tree_depths, network->tree_positions = network->tree_first_children;
    network->tree_sizes = network->tree_next_siblings, network->tree_spare = network->tree_previous_siblings;
    network->rows = rows, network->columns = columns, network->arcs = arcs;
    network->team_meeting = NUMKONG_NULL, network->thread = threadIdx.x, network->team = blockDim.x;
}

/** Lays the F64 state of a pair of f32 clouds over the words of @p network , with the pair's
 *  @p tolerance . */
NUMKONG_DEVICE void nk_shapes_potentials_carve_f64_simt_(nk_shapes_network_simt_t const *network, nk_f64_t tolerance,
                                                         nk_shapes_potentials_f64_simt_t *potentials) {
    potentials->row_potentials = (nk_f64_t *)network->fixed_row_potentials;
    potentials->column_potentials = (nk_f64_t *)network->fixed_column_potentials;
    potentials->distances = (nk_f64_t *)network->fixed_distances;
    potentials->tree_potentials = (nk_f64_t *)network->fixed_tree_potentials;
    potentials->tolerance = tolerance;
}

/** Narrows the team to the calling warp alone, this thread its @p lane , wherever its block keeps
 *  the warp. */
NUMKONG_DEVICE void nk_shapes_network_warp_simt_(nk_shapes_network_simt_t *network, unsigned lane) {
    network->team_values = NUMKONG_NULL, network->team_indices = NUMKONG_NULL;
    network->thread = lane, network->team = 32;
}

/** Widens the team to @p blocks blocks meeting at @p meeting in global memory, this one of
 *  @p rank , each scan splitting its elements over all of their threads. */
NUMKONG_DEVICE void nk_shapes_network_join_simt_(nk_shapes_network_simt_t *network, void *meeting, unsigned blocks,
                                                 unsigned rank) {
    network->team_meeting = (nk_u32_t *)meeting;
    network->thread = rank * blockDim.x + threadIdx.x, network->team = blocks * blockDim.x;
}

/** A team's merge slots past its barrier: 2 argmins, then 10 sums, of a word per block. */
NUMKONG_DEVICE nk_u64_t volatile *nk_shapes_team_merges_simt_(nk_shapes_network_simt_t const *network) {
    return (nk_u64_t volatile *)((char *)network->team_meeting + 64);
}

/** Ships @p amount more from @p row to @p column , opening the arc if the plan had none. */
NUMKONG_DEVICE void nk_shapes_network_ship_simt_(nk_shapes_network_simt_t *network, nk_u32_t row, nk_u32_t column,
                                                 nk_u32_t amount) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])
        if (network->arc_rows[arc] == row) {
            network->arc_flows[arc] += amount;
            return;
        }
    nk_u32_t const arc = network->free_arcs[0];
    network->free_arcs[0] = network->arc_next[arc];
    network->arc_rows[arc] = row, network->arc_flows[arc] = amount;
    network->arc_next[arc] = network->column_arcs[column], network->column_arcs[column] = arc;
}

/** Ships @p amount less along @p arc of @p column , closing it once empty. */
NUMKONG_DEVICE void nk_shapes_network_return_simt_(nk_shapes_network_simt_t *network, nk_u32_t arc, nk_u32_t column,
                                                   nk_u32_t amount) {
    network->arc_flows[arc] -= amount;
    if (network->arc_flows[arc]) return;
    if (network->column_arcs[column] == arc) network->column_arcs[column] = network->arc_next[arc];
    else {
        nk_u32_t previous = network->column_arcs[column];
        while (network->arc_next[previous] != arc) previous = network->arc_next[previous];
        network->arc_next[previous] = network->arc_next[arc];
    }
    network->arc_next[arc] = network->free_arcs[0], network->free_arcs[0] = arc;
}

/** Lists the plan's arcs by row as well as by column, and clears the visit marks of a warm start.
 *  Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_network_index_rows_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    for (nk_u32_t row = 0; row != network->rows; ++row)
        network->row_arcs[row] = no_node, network->row_reached_columns[row] = 0;
    for (nk_u32_t column = 0; column != network->columns; ++column) {
        network->column_closed[column] = 0;
        for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {
            nk_u32_t const row = network->arc_rows[arc];
            network->arc_columns[arc] = column;
            network->arc_row_next[arc] = network->row_arcs[row], network->row_arcs[row] = arc;
        }
    }
}

/** Returns every arc of the rows a warm start marked with 2 to the supplies and demands. Runs on
 *  one thread. */
NUMKONG_DEVICE void nk_shapes_network_drop_rows_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    for (nk_u32_t row = 0; row != network->rows; ++row) {
        if (network->row_reached_columns[row] != 2) continue;
        for (nk_u32_t arc = network->row_arcs[row]; arc != no_node;) {
            nk_u32_t const next = network->arc_row_next[arc], column = network->arc_columns[arc];
            nk_u32_t const flow = network->arc_flows[arc];
            network->row_supplies[row] += flow, network->column_demands[column] += flow;
            nk_shapes_network_return_simt_(network, arc, column, flow);
            arc = next;
        }
        network->row_arcs[row] = no_node;
    }
}

/** Ships the most the path from @p source to @p sink carries: the least of the source's supply,
 *  the sink's demand, and the flows it runs back along. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_network_augment_simt_(nk_shapes_network_simt_t *network, nk_u32_t source, nk_u32_t sink) {
    nk_u32_t amount = network->row_supplies[source] < network->column_demands[sink] ? network->row_supplies[source]
                                                                                    : network->column_demands[sink];
    for (nk_u32_t column = sink;;) {
        nk_u32_t const row = network->column_predecessors[column];
        if (row == source) break;
        nk_u32_t const flow = network->arc_flows[network->row_reached_arcs[row]];
        amount = flow < amount ? flow : amount;
        column = network->row_reached_columns[row];
    }
    for (nk_u32_t column = sink;;) {
        nk_u32_t const row = network->column_predecessors[column];
        nk_shapes_network_ship_simt_(network, row, column, amount);
        if (row == source) break;
        nk_u32_t const previous_column = network->row_reached_columns[row];
        nk_shapes_network_return_simt_(network, network->row_reached_arcs[row], previous_column, amount);
        column = previous_column;
    }
    network->row_supplies[source] -= amount, network->column_demands[sink] -= amount;
}

/** Appends @p child to the children of @p parent in the simplex tree. */
NUMKONG_DEVICE void nk_shapes_tree_attach_simt_(nk_shapes_network_simt_t *network, nk_u32_t parent, nk_u32_t child) {
    nk_u32_t const no_node = 0xFFFFFFFFu, after = network->tree_first_children[parent];
    network->tree_next_siblings[child] = after, network->tree_previous_siblings[child] = no_node;
    if (after != no_node) network->tree_previous_siblings[after] = child;
    network->tree_first_children[parent] = child;
}

/** Removes @p child from the children of @p parent in the simplex tree. */
NUMKONG_DEVICE void nk_shapes_tree_detach_simt_(nk_shapes_network_simt_t *network, nk_u32_t parent, nk_u32_t child) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    nk_u32_t const before = network->tree_previous_siblings[child], after = network->tree_next_siblings[child];
    if (before != no_node) network->tree_next_siblings[before] = after;
    else network->tree_first_children[parent] = after;
    if (after != no_node) network->tree_previous_siblings[after] = before;
}

/** Seeds the simplex tree with the northwest-corner plan rooted at the first row point, as
 *  @c nk_shapes_northwest_corner_serial_ does. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_northwest_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows, column_nodes = network->columns;
    for (nk_u32_t node = 0; node != row_nodes + column_nodes; ++node) network->tree_first_children[node] = no_node;
    network->tree_parents[0] = no_node, network->tree_flows[0] = 0, network->tree_depths[0] = 0;
    nk_u32_t row = 0, column = 0, supply = column_nodes, demand = row_nodes, newest = row_nodes;
    for (;;) {
        nk_u32_t const shipped = supply < demand ? supply : demand;
        nk_u32_t const above = newest < row_nodes ? row_nodes + column : row;
        network->tree_parents[newest] = above, network->tree_flows[newest] = shipped;
        network->tree_depths[newest] = network->tree_depths[above] + 1;
        nk_shapes_tree_attach_simt_(network, above, newest);
        supply -= shipped, demand -= shipped;
        if (row + 1 == row_nodes && column + 1 == column_nodes) return;
        if (!supply && row + 1 != row_nodes) ++row, supply = column_nodes, newest = row;
        else ++column, demand = row_nodes, newest = row_nodes + column;
    }
}

/** Lays the northwest tree in preorder for an f16 team of one warp, whose pivots keep it. The
 *  order the corner makes nodes in is a preorder: a node takes children only while it is the
 *  newest of its side, so its subtree is itself alone, or every later node once the next one hangs
 *  from it. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_order_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const row_nodes = network->rows, nodes = row_nodes + network->columns;
    for (nk_u32_t node = 0; node != nodes; ++node) {
        // The corner makes a node per step, its row and column indices summing to the steps before
        nk_u32_t const above = network->tree_parents[node];
        nk_u32_t const position = node ? (node < row_nodes ? node : node - row_nodes) +
                                             (above < row_nodes ? above : above - row_nodes) + 1
                                       : 0;
        network->tree_order[position] = node, network->tree_positions[node] = position;
    }
    for (nk_u32_t position = 0; position != nodes; ++position) {
        nk_u32_t const node = network->tree_order[position];
        int const adopts_next = position + 1 != nodes &&
                                network->tree_parents[network->tree_order[position + 1]] == node;
        network->tree_sizes[node] = adopts_next ? nodes - position : 1;
    }
}

/** One pivot of the serial network simplex but its potentials: the entering arc closes a cycle
 *  through the join of its ends, Cunningham's rule picks the last blocking arc around it, the flow
 *  shifts, and the subtree cut off hangs from the entering arc. Returns that subtree's root, and
 *  whether it hangs from the column's end, which negates its shift. Runs on one thread. */
NUMKONG_DEVICE nk_u32_t nk_shapes_tree_rehang_simt_(nk_shapes_network_simt_t *network, nk_u32_t entering_row,
                                                    nk_u32_t entering_column, int *leaves_column_side) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows;
    nk_u32_t *parent = network->tree_parents, *flow = network->tree_flows, *depth = network->tree_depths;
    nk_u32_t const row_node = entering_row, column_node = row_nodes + entering_column;
    nk_u32_t row_side = row_node, column_side = column_node;
    while (row_side != column_side) {
        if (depth[row_side] > depth[column_side]) row_side = parent[row_side];
        else if (depth[column_side] > depth[row_side]) column_side = parent[column_side];
        else row_side = parent[row_side], column_side = parent[column_side];
    }
    nk_u32_t const join = row_side;
    nk_u32_t row_side_flow = no_node, row_side_leaving = no_node;
    nk_u32_t column_side_flow = no_node, column_side_leaving = no_node;
    for (nk_u32_t node = row_node; node != join; node = parent[node])
        if (node < row_nodes && flow[node] < row_side_flow) row_side_flow = flow[node], row_side_leaving = node;
    for (nk_u32_t node = column_node; node != join; node = parent[node])
        if (node >= row_nodes && flow[node] <= column_side_flow)
            column_side_flow = flow[node], column_side_leaving = node;
    *leaves_column_side = column_side_flow <= row_side_flow;
    nk_u32_t const delta = *leaves_column_side ? column_side_flow : row_side_flow;
    nk_u32_t const leaving = *leaves_column_side ? column_side_leaving : row_side_leaving;
    for (nk_u32_t node = row_node; node != join; node = parent[node])
        flow[node] = node < row_nodes ? flow[node] - delta : flow[node] + delta;
    for (nk_u32_t node = column_node; node != join; node = parent[node])
        flow[node] = node < row_nodes ? flow[node] + delta : flow[node] - delta;
    nk_u32_t const moved_root = *leaves_column_side ? column_node : row_node;
    nk_u32_t node = moved_root, new_parent = *leaves_column_side ? row_node : column_node, carried_flow = delta;
    for (;;) {
        nk_u32_t const old_parent = parent[node], old_flow = flow[node];
        nk_shapes_tree_detach_simt_(network, old_parent, node);
        parent[node] = new_parent, flow[node] = carried_flow;
        nk_shapes_tree_attach_simt_(network, new_parent, node);
        if (node == leaving) break;
        new_parent = node, carried_flow = old_flow, node = old_parent;
    }
    return moved_root;
}

/** The next node of the subtree under @p root after @p node depth first, or @p root at its end. */
NUMKONG_DEVICE nk_u32_t nk_shapes_tree_next_simt_(nk_shapes_network_simt_t const *network, nk_u32_t root,
                                                  nk_u32_t node) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    if (network->tree_first_children[node] != no_node) return network->tree_first_children[node];
    while (node != root && network->tree_next_siblings[node] == no_node) node = network->tree_parents[node];
    return node == root ? root : network->tree_next_siblings[node];
}

/** One pivot of the serial network simplex on the arc of reduced cost @p entering_cost , on one
 *  thread: the cut-off subtree hangs from the entering arc with updated depths and potentials. */
NUMKONG_DEVICE void nk_shapes_tree_pivot_f32_simt_(nk_shapes_network_simt_t *network,
                                                   nk_shapes_potentials_f64_simt_t *potentials, nk_u32_t entering_row,
                                                   nk_u32_t entering_column, nk_f64_t entering_cost) {
    int leaves_column_side;
    nk_u32_t const moved_root = nk_shapes_tree_rehang_simt_(network, entering_row, entering_column,
                                                            &leaves_column_side);
    nk_f64_t const shift = leaves_column_side ? -entering_cost : entering_cost;
    nk_u32_t node = moved_root;
    do {
        network->tree_depths[node] = network->tree_depths[network->tree_parents[node]] + 1;
        potentials->tree_potentials[node] += shift;
        node = nk_shapes_tree_next_simt_(network, moved_root, node);
    } while (node != moved_root);
}

NUMKONG_DEVICE void nk_shapes_tree_pivot_f16_simt_(nk_shapes_network_simt_t *network, nk_u32_t entering_row,
                                                   nk_u32_t entering_column, nk_i64_t entering_cost) {
    int leaves_column_side;
    nk_u32_t const moved_root = nk_shapes_tree_rehang_simt_(network, entering_row, entering_column,
                                                            &leaves_column_side);
    nk_i64_t const shift = leaves_column_side ? -entering_cost : entering_cost;
    nk_u32_t node = moved_root;
    do {
        network->tree_depths[node] = network->tree_depths[network->tree_parents[node]] + 1;
        network->fixed_tree_potentials[node] += shift;
        node = nk_shapes_tree_next_simt_(network, moved_root, node);
    } while (node != moved_root);
}

/** Rebuilds the plan's column lists from the simplex tree's arcs with flow. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_plan_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, nodes = network->rows + network->columns;
    for (nk_u32_t column = 0; column != network->columns; ++column) network->column_arcs[column] = no_node;
    nk_u32_t arc = 0;
    for (nk_u32_t node = 1; node != nodes; ++node) {
        nk_u32_t const flow = network->tree_flows[node];
        if (!flow) continue;
        nk_u32_t const above = network->tree_parents[node];
        nk_u32_t const row = node < rows ? node : above, column = (node < rows ? above : node) - rows;
        network->arc_rows[arc] = row, network->arc_flows[arc] = flow;
        network->arc_next[arc] = network->column_arcs[column], network->column_arcs[column] = arc;
        ++arc;
    }
    for (nk_u32_t free_arc = arc; free_arc < network->arcs; ++free_arc)
        network->arc_next[free_arc] = free_arc + 1 < network->arcs ? free_arc + 1 : no_node;
    network->free_arcs[0] = arc < network->arcs ? arc : no_node;
}

#pragma endregion Transport Network

#pragma region Transport F32

/** The f64 coordinates of an f32 pair: the row points as packed, the column points rotated. */
typedef struct {
    nk_f64_t *row_x, *row_y, *row_z;
    nk_f64_t *column_x, *column_y, *column_z;
} nk_shapes_points_f32_simt_t;

/** Lays an f32 pair's point arrays at the start of @p shared , sized by the largest clouds. */
NUMKONG_DEVICE void nk_shapes_points_carve_f32_simt_(void *shared, nk_u32_t largest_rows, nk_u32_t largest_columns,
                                                     nk_shapes_points_f32_simt_t *points) {
    nk_f64_t *doubles = (nk_f64_t *)shared;
    points->row_x = doubles, points->row_y = doubles + largest_rows, points->row_z = doubles + 2 * largest_rows;
    doubles += 3 * largest_rows;
    points->column_x = doubles, points->column_y = doubles + largest_columns;
    points->column_z = doubles + 2 * largest_columns;
}

NUMKONG_DEVICE nk_f64_t nk_shapes_point_cost_f32_simt_(nk_shapes_points_f32_simt_t const *points, nk_u32_t row,
                                                       nk_u32_t column) {
    nk_f64_t const delta_x = points->row_x[row] - points->column_x[column];
    nk_f64_t const delta_y = points->row_y[row] - points->column_y[column];
    nk_f64_t const delta_z = points->row_z[row] - points->column_z[column];
    // Unfused like the serial cost, as near-ties between plans follow its last bit
    return __dadd_rn(__dadd_rn(__dmul_rn(delta_x, delta_x), __dmul_rn(delta_y, delta_y)), __dmul_rn(delta_z, delta_z));
}

/** Widens the row pack's points into the team's state, times @p factor onto the pair's unit. */
NUMKONG_DEVICE void nk_shapes_load_rows_f32_simt_(nk_shapes_network_simt_t const *network,
                                                  nk_shapes_points_f32_simt_t *points, nk_f32_t const *axes,
                                                  nk_size_t axis_stride, nk_u32_t rows, nk_f64_t factor) {
    for (nk_u32_t row = network->thread; row < rows; row += network->team)
        points->row_x[row] = axes[row] * factor, points->row_y[row] = axes[axis_stride + row] * factor,
        points->row_z[row] = axes[2 * axis_stride + row] * factor;
}

/** Relaxes the open columns through @p row , reached at distance @p base , for a Dijkstra step: a
 *  column whose distance falls remembers the row. Each thread scans its columns a team apart. */
NUMKONG_DEVICE void nk_shapes_relax_row_f32_simt_(nk_shapes_network_simt_t *network,
                                                  nk_shapes_potentials_f64_simt_t *potentials,
                                                  nk_shapes_points_f32_simt_t const *points, nk_u32_t row,
                                                  nk_f64_t base) {
    nk_f64_t const row_potential = potentials->row_potentials[row];
    for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {
        if (network->column_closed[column]) continue;
        nk_f64_t const candidate = base + (nk_shapes_point_cost_f32_simt_(points, row, column) -
                                           potentials->column_potentials[column] - row_potential);
        if (candidate < potentials->distances[column])
            potentials->distances[column] = candidate, network->column_predecessors[column] = row;
    }
}

/** The simplex tree's potentials walked from its root, as @c nk_shapes_tree_potentials_serial_
 *  sets them. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_potentials_f32_simt_(nk_shapes_network_simt_t *network,
                                                        nk_shapes_potentials_f64_simt_t *potentials,
                                                        nk_shapes_points_f32_simt_t const *points) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows;
    nk_u32_t node = 0;
    potentials->tree_potentials[0] = 0;
    for (;;) {
        if (network->tree_first_children[node] != no_node) node = network->tree_first_children[node];
        else {
            while (node && network->tree_next_siblings[node] == no_node) node = network->tree_parents[node];
            if (!node) return;
            node = network->tree_next_siblings[node];
        }
        nk_u32_t const above = network->tree_parents[node];
        if (node < row_nodes)
            potentials->tree_potentials[node] = potentials->tree_potentials[above] +
                                                nk_shapes_point_cost_f32_simt_(points, node, above - row_nodes);
        else
            potentials->tree_potentials[node] = potentials->tree_potentials[above] -
                                                nk_shapes_point_cost_f32_simt_(points, above, node - row_nodes);
    }
}

/** The reduced cost of the arc @p offset past @p start in the plan's grid, wrapping at its end. */
NUMKONG_DEVICE nk_f64_t nk_shapes_reduced_cost_f32_simt_(nk_shapes_network_simt_t const *network,
                                                         nk_shapes_potentials_f64_simt_t const *potentials,
                                                         nk_shapes_points_f32_simt_t const *points, nk_size_t start,
                                                         nk_size_t offset) {
    nk_u32_t const rows = network->rows, columns = network->columns;
    nk_size_t const arcs = (nk_size_t)rows * columns;
    nk_size_t position = start + offset;
    position = position >= arcs ? position - arcs : position;
    nk_u32_t const row = (nk_u32_t)(position / columns), column = (nk_u32_t)(position % columns);
    return nk_shapes_point_cost_f32_simt_(points, row, column) - potentials->tree_potentials[row] +
           potentials->tree_potentials[rows + column];
}

/** The least reduced cost of the block of @p count arcs from @p start among this thread's arcs,
 *  a team apart, into @p value and its offset into @p index , both kept when none is lower. */
NUMKONG_DEVICE void nk_shapes_price_block_f32_simt_(nk_shapes_network_simt_t const *network,
                                                    nk_shapes_potentials_f64_simt_t const *potentials,
                                                    nk_shapes_points_f32_simt_t const *points, nk_size_t start,
                                                    nk_size_t count, nk_f64_t *value, nk_u32_t *index) {
    for (nk_size_t offset = network->thread; offset < count; offset += network->team) {
        nk_f64_t const reduced = nk_shapes_reduced_cost_f32_simt_(network, potentials, points, start, offset);
        if (reduced < *value) *value = reduced, *index = (nk_u32_t)offset;
    }
}

#pragma endregion Transport F32

#pragma region Transport F16

/** The f32 coordinates of an f16 pair: the row points as packed, the column points rotated. */
typedef struct {
    nk_f32_t *row_x, *row_y, *row_z;
    nk_f32_t *column_x, *column_y, *column_z;
} nk_shapes_points_f16_simt_t;

NUMKONG_DEVICE void nk_shapes_points_carve_f16_simt_(void *shared, nk_u32_t largest_rows, nk_u32_t largest_columns,
                                                     nk_shapes_points_f16_simt_t *points) {
    nk_f32_t *floats = (nk_f32_t *)shared;
    points->row_x = floats, points->row_y = floats + largest_rows, points->row_z = floats + 2 * largest_rows;
    floats += 3 * largest_rows;
    points->column_x = floats, points->column_y = floats + largest_columns;
    points->column_z = floats + 2 * largest_columns;
}

NUMKONG_DEVICE nk_f32_t nk_shapes_point_cost_f16_simt_(nk_shapes_points_f16_simt_t const *points, nk_u32_t row,
                                                       nk_u32_t column) {
    nk_f32_t const delta_x = points->row_x[row] - points->column_x[column];
    nk_f32_t const delta_y = points->row_y[row] - points->column_y[column];
    nk_f32_t const delta_z = points->row_z[row] - points->column_z[column];
    // Unfused like the serial cost, as near-ties between plans follow its last bit
    return __fadd_rn(__fadd_rn(__fmul_rn(delta_x, delta_x), __fmul_rn(delta_y, delta_y)), __fmul_rn(delta_z, delta_z));
}

NUMKONG_DEVICE void nk_shapes_load_rows_f16_simt_(nk_shapes_network_simt_t const *network,
                                                  nk_shapes_points_f16_simt_t *points, nk_f16_t const *axes,
                                                  nk_size_t axis_stride, nk_u32_t rows, nk_f32_t factor) {
    for (nk_u32_t row = network->thread; row < rows; row += network->team) {
        nk_f16_to_f32_simt_(axes + row, points->row_x + row);
        nk_f16_to_f32_simt_(axes + axis_stride + row, points->row_y + row);
        nk_f16_to_f32_simt_(axes + 2 * axis_stride + row, points->row_z + row);
        points->row_x[row] *= factor, points->row_y[row] *= factor, points->row_z[row] *= factor;
    }
}

/** An arc's cost on the pair's fixed-point grid: its F32 squared distance capped, scaled to the
 *  grid and truncated, all exact, or the negated gradient of a Frank-Wolfe step. */
NUMKONG_DEVICE nk_i64_t nk_shapes_fixed_cost_f16_simt_(nk_shapes_network_simt_t const *network,
                                                       nk_shapes_points_f16_simt_t const *points, nk_u32_t row,
                                                       nk_u32_t column) {
    if (network->gradient)
        return -(network->gradient[(nk_size_t)row * network->columns + column] >> network->gradient_shift);
    nk_f32_t const cost = fminf(nk_shapes_point_cost_f16_simt_(points, row, column), network->fixed_cap);
    return __float2ll_rz(cost * network->fixed_scales[0] * network->fixed_scales[1]);
}

/** The serial tolerance of a pair of f16 clouds whose radii sum to @p radii , over @p points
 *  points, which grows with the points from one point's constant share. */
NUMKONG_DEVICE nk_f32_t nk_shapes_transport_tolerance_f16_simt_(nk_f32_t radii, nk_size_t points) {
    // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹
    return radii * radii * (nk_f32_t)points * 0x1p-50f;
}

/** Lays the fixed-point grid of a pair whose radii sum to the root of @p reach_squared , and moves
 *  its @p tolerance onto it. A cost up to that square maps under 2^(59 − 𝑏) for the 𝑏 bits of the
 *  pair's points and the cap at 2^(60 − 𝑏), and no potential or distance passes 4 costs per point,
 *  so every sum stays under 2⁶². */
NUMKONG_DEVICE void nk_shapes_network_fix_simt_(nk_shapes_network_simt_t *network, nk_f32_t reach_squared,
                                                nk_f32_t tolerance) {
    nk_fui32_t bits;
    bits.f = reach_squared;
    int point_bits = 2;
    while ((network->rows + network->columns) >> point_bits) ++point_bits;
    int const exponent = (int)(bits.u >> 23), scale_exponent = 150 + 35 - point_bits - exponent;
    network->fixed_scales[0] = ldexpf(1, scale_exponent / 2);
    network->fixed_scales[1] = ldexpf(1, scale_exponent - scale_exponent / 2);
    bits.u = (nk_u32_t)(exponent + 2 < 254 ? exponent + 2 : 254) << 23;
    network->fixed_cap = bits.f;
    network->fixed_tolerance = (nk_i64_t)ldexpf(tolerance, scale_exponent);
}

NUMKONG_DEVICE void nk_shapes_relax_row_f16_simt_(nk_shapes_network_simt_t *network,
                                                  nk_shapes_points_f16_simt_t const *points, nk_u32_t row,
                                                  nk_i64_t base) {
    nk_i64_t const row_potential = network->fixed_row_potentials[row];
    for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {
        if (network->column_closed[column]) continue;
        nk_i64_t const candidate = base + (nk_shapes_fixed_cost_f16_simt_(network, points, row, column) -
                                           network->fixed_column_potentials[column] - row_potential);
        if (candidate < network->fixed_distances[column])
            network->fixed_distances[column] = candidate, network->column_predecessors[column] = row;
    }
}

/** The simplex tree's potentials, each parent's before its children's: down the preorder of a team
 *  of one warp, or depth first over the child lists of a wider one. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_potentials_f16_simt_(nk_shapes_network_simt_t *network,
                                                        nk_shapes_points_f16_simt_t const *points) {
    nk_u32_t const row_nodes = network->rows, nodes = row_nodes + network->columns;
    nk_u32_t node = 0;
    network->fixed_tree_potentials[0] = 0;
    for (nk_u32_t position = 1; position != nodes; ++position) {
        node = network->team_values ? nk_shapes_tree_next_simt_(network, 0, node) : network->tree_order[position];
        nk_u32_t const above = network->tree_parents[node];
        if (node < row_nodes)
            network->fixed_tree_potentials[node] = network->fixed_tree_potentials[above] +
                                                   nk_shapes_fixed_cost_f16_simt_(network, points, node,
                                                                                  above - row_nodes);
        else
            network->fixed_tree_potentials[node] = network->fixed_tree_potentials[above] -
                                                   nk_shapes_fixed_cost_f16_simt_(network, points, above,
                                                                                  node - row_nodes);
    }
}

/** The reduced cost of the arc @p offset past @p start in the plan's grid, wrapping at its end. */
NUMKONG_DEVICE nk_i64_t nk_shapes_reduced_cost_f16_simt_(nk_shapes_network_simt_t const *network,
                                                         nk_shapes_points_f16_simt_t const *points, nk_size_t start,
                                                         nk_size_t offset) {
    nk_u32_t const rows = network->rows, columns = network->columns;
    nk_size_t const arcs = (nk_size_t)rows * columns;
    nk_size_t position = start + offset;
    position = position >= arcs ? position - arcs : position;
    nk_u32_t const row = (nk_u32_t)(position / columns), column = (nk_u32_t)(position % columns);
    return nk_shapes_fixed_cost_f16_simt_(network, points, row, column) - network->fixed_tree_potentials[row] +
           network->fixed_tree_potentials[rows + column];
}

NUMKONG_DEVICE void nk_shapes_price_block_f16_simt_(nk_shapes_network_simt_t const *network,
                                                    nk_shapes_points_f16_simt_t const *points, nk_size_t start,
                                                    nk_size_t count, nk_i64_t *value, nk_u32_t *index) {
    for (nk_size_t offset = network->thread; offset < count; offset += network->team) {
        nk_i64_t const reduced = nk_shapes_reduced_cost_f16_simt_(network, points, start, offset);
        if (reduced < *value) *value = reduced, *index = (nk_u32_t)offset;
    }
}

#pragma endregion Transport F16

#pragma region Gromov Wasserstein

/** One Gromov-Wasserstein start's dense F64 state of a pair of f32 clouds in global memory: the
 *  plan, its gradient, a vertex's gradient and the vertex times the column distances, rows ×
 *  columns each, then the distances within each cloud. */
typedef struct {
    nk_f64_t *plan;
    nk_f64_t *gradient;
    nk_f64_t *vertex_gradient;
    nk_f64_t *products;
    nk_f64_t *row_distances;
    nk_f64_t *column_distances;
} nk_shapes_gromov_f32_simt_t;

/** Bytes of one start's dense state for clouds of up to @p largest points of either input type. */
NUMKONG_CONSTEXPR nk_size_t nk_shapes_gromov_bytes_simt_(nk_size_t largest) {
    return 6 * largest * largest * sizeof(nk_f64_t);
}

NUMKONG_DEVICE void nk_shapes_gromov_carve_f32_simt_(void *memory, nk_u32_t largest,
                                                     nk_shapes_gromov_f32_simt_t *gromov) {
    nk_f64_t *doubles = (nk_f64_t *)memory;
    nk_size_t const cells = (nk_size_t)largest * largest;
    gromov->plan = doubles, gromov->gradient = doubles + cells, gromov->vertex_gradient = doubles + 2 * cells;
    gromov->products = doubles + 3 * cells, gromov->row_distances = doubles + 4 * cells;
    gromov->column_distances = doubles + 5 * cells;
}

/** An arc's cost in the Frank-Wolfe transport: the negated gradient. */
NUMKONG_DEVICE nk_f64_t nk_shapes_gradient_cost_f32_simt_(nk_shapes_gromov_f32_simt_t const *gromov, nk_u32_t columns,
                                                          nk_u32_t row, nk_u32_t column) {
    return -gromov->gradient[(nk_size_t)row * columns + column];
}

NUMKONG_DEVICE void nk_shapes_relax_row_gradient_f32_simt_(nk_shapes_network_simt_t *network,
                                                           nk_shapes_potentials_f64_simt_t *potentials,
                                                           nk_shapes_gromov_f32_simt_t const *gromov, nk_u32_t row,
                                                           nk_f64_t base) {
    nk_f64_t const row_potential = potentials->row_potentials[row];
    for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {
        if (network->column_closed[column]) continue;
        nk_f64_t const candidate = base + (nk_shapes_gradient_cost_f32_simt_(gromov, network->columns, row, column) -
                                           potentials->column_potentials[column] - row_potential);
        if (candidate < potentials->distances[column])
            potentials->distances[column] = candidate, network->column_predecessors[column] = row;
    }
}

NUMKONG_DEVICE void nk_shapes_tree_potentials_gradient_f32_simt_(nk_shapes_network_simt_t *network,
                                                                 nk_shapes_potentials_f64_simt_t *potentials,
                                                                 nk_shapes_gromov_f32_simt_t const *gromov) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows, columns = network->columns;
    nk_u32_t node = 0;
    potentials->tree_potentials[0] = 0;
    for (;;) {
        if (network->tree_first_children[node] != no_node) node = network->tree_first_children[node];
        else {
            while (node && network->tree_next_siblings[node] == no_node) node = network->tree_parents[node];
            if (!node) return;
            node = network->tree_next_siblings[node];
        }
        nk_u32_t const above = network->tree_parents[node];
        if (node < row_nodes)
            potentials->tree_potentials[node] = potentials->tree_potentials[above] +
                                                nk_shapes_gradient_cost_f32_simt_(gromov, columns, node,
                                                                                  above - row_nodes);
        else
            potentials->tree_potentials[node] = potentials->tree_potentials[above] -
                                                nk_shapes_gradient_cost_f32_simt_(gromov, columns, above,
                                                                                  node - row_nodes);
    }
}

/** The reduced cost of the gradient arc @p offset past @p start, wrapping at the grid's end. */
NUMKONG_DEVICE nk_f64_t nk_shapes_reduced_cost_gradient_f32_simt_(nk_shapes_network_simt_t const *network,
                                                                  nk_shapes_potentials_f64_simt_t const *potentials,
                                                                  nk_shapes_gromov_f32_simt_t const *gromov,
                                                                  nk_size_t start, nk_size_t offset) {
    nk_u32_t const rows = network->rows, columns = network->columns;
    nk_size_t const arcs = (nk_size_t)rows * columns;
    nk_size_t position = start + offset;
    position = position >= arcs ? position - arcs : position;
    nk_u32_t const row = (nk_u32_t)(position / columns), column = (nk_u32_t)(position % columns);
    return nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) - potentials->tree_potentials[row] +
           potentials->tree_potentials[rows + column];
}

NUMKONG_DEVICE void nk_shapes_price_block_gradient_f32_simt_(nk_shapes_network_simt_t const *network,
                                                             nk_shapes_potentials_f64_simt_t const *potentials,
                                                             nk_shapes_gromov_f32_simt_t const *gromov, nk_size_t start,
                                                             nk_size_t count, nk_f64_t *value, nk_u32_t *index) {
    for (nk_size_t offset = network->thread; offset < count; offset += network->team) {
        nk_f64_t const reduced = nk_shapes_reduced_cost_gradient_f32_simt_(network, potentials, gromov, start, offset);
        if (reduced < *value) *value = reduced, *index = (nk_u32_t)offset;
    }
}

/** One Gromov-Wasserstein start's dense state of a pair of f16 clouds, in the bytes of
 *  @c nk_shapes_gromov_bytes_simt_ : the plan's gradient Σ flow × Dx × Dy, a vertex's gradient and
 *  its sparse product by Dy as 64-bit integers, the distances within each cloud rounded to 𝐵 bits
 *  at @c distance_scale , and the dense plan in F32 for the fit. A step mixes gradients in 32-bit
 *  fractions, and the line search reads exact differences of scores in F32, as only the step comes
 *  out of it. */
typedef struct {
    nk_i64_t *gradient, *vertex_gradient, *products;
    nk_u32_t *row_distances, *column_distances;
    nk_f32_t *plan;
    nk_f32_t distance_scale;

    /** The pair's tolerance on the gap between a vertex's score and the plan's. */
    nk_f32_t gap_tolerance;
} nk_shapes_gromov_f16_simt_t;

/** Carves a start's dense state from @p memory for clouds of up to @p largest points, and moves the
 *  pair's @p tolerance onto the fixed point of distances within a @p reach . Its gradient becomes
 *  the costs of @p network . Sums over the n², m² or n × m cells of squared 𝐵-bit distances fit 62
 *  bits, and the transport over them shifts down to at most 42. */
NUMKONG_DEVICE void nk_shapes_gromov_carve_f16_simt_(void *memory, nk_u32_t largest, nk_f32_t reach, nk_f32_t tolerance,
                                                     nk_shapes_network_simt_t *network,
                                                     nk_shapes_gromov_f16_simt_t *gromov) {
    nk_size_t const capacity = (nk_size_t)largest * largest;
    nk_size_t const rows = network->rows, columns = network->columns, cells = rows * columns;
    nk_size_t const larger = rows > columns ? rows : columns;
    nk_i64_t *integers = (nk_i64_t *)memory;
    gromov->gradient = integers, gromov->vertex_gradient = integers + capacity;
    gromov->products = integers + 2 * capacity, gromov->row_distances = (nk_u32_t *)(integers + 3 * capacity);
    gromov->column_distances = gromov->row_distances + capacity;
    gromov->plan = (nk_f32_t *)(gromov->column_distances + capacity);
    int cell_bits = 1, mass_bits = 1;
    while ((larger * larger - 1) >> cell_bits) ++cell_bits;
    while ((cells - 1) >> mass_bits) ++mass_bits;
    int const distance_bits = (62 - cell_bits) / 2 < 24 ? (62 - cell_bits) / 2 : 24;
    int const solver_bits = 62 - cell_bits < 42 ? 62 - cell_bits : 42, gradient_bits = 2 * distance_bits + mass_bits;
    nk_fui32_t bits;
    bits.f = reach;
    int scale_field = 127 + distance_bits - ((int)((bits.u >> 23) & 0xFF) - 126);
    scale_field = scale_field < 1 ? 1 : scale_field > 254 ? 254 : scale_field;
    bits.u = (nk_u32_t)scale_field << 23;
    gromov->distance_scale = bits.f;
    network->gradient = gromov->gradient;
    network->gradient_shift = gradient_bits > solver_bits ? gradient_bits - solver_bits : 0;
    // A loss is ⟨G, P⟩ over (n × m)² flows of squared scales, so a unit of flow takes n × m of them
    nk_f32_t const flow_tolerance = ldexpf(tolerance * (nk_f32_t)cells,
                                           2 * (scale_field - 127) - network->gradient_shift);
    network->fixed_tolerance = (nk_i64_t)flow_tolerance;
    gromov->gap_tolerance = flow_tolerance * (nk_f32_t)cells;
}

/** @p value × @p fraction / 2³², with @p fraction at most 2³². */
NUMKONG_DEVICE nk_u64_t nk_shapes_mix_simt_(nk_u64_t value, nk_u64_t fraction) {
    return (value >> 32) * fraction + (((value & 0xFFFFFFFFull) * fraction) >> 32);
}

/** The square loss Σ Dx² / n² + Σ Dy² / m² − 2 ⟨G, P⟩ of a plan, from the cloud @p spreads and its
 *  @p plan_score , the mass dividing the mean score once rather than each cell. */
NUMKONG_DEVICE nk_f32_t nk_shapes_gromov_loss_f16_simt_(nk_shapes_network_simt_t const *network,
                                                        nk_shapes_gromov_f16_simt_t const *gromov, nk_i64_t spreads,
                                                        nk_i64_t plan_score) {
    nk_i64_t const cells = (nk_i64_t)network->rows * network->columns;
    nk_i64_t const mean_score = ((plan_score / cells) << network->gradient_shift) / cells;
    return (nk_f32_t)(spreads - 2 * mean_score) / (gromov->distance_scale * gromov->distance_scale);
}

#pragma endregion Gromov Wasserstein

#pragma region Pack

NUMKONG_DEVICE void nk_cond_swap_f64_simt_(int condition, nk_f64_t *x, nk_f64_t *y) {
    nk_f64_t const kept = *x;
    *x = condition ? *y : *x;
    *y = condition ? kept : *y;
}

NUMKONG_DEVICE void nk_cond_swap_f32_simt_(int condition, nk_f32_t *x, nk_f32_t *y) {
    nk_f32_t const kept = *x;
    *x = condition ? *y : *x;
    *y = condition ? kept : *y;
}

#pragma endregion Pack

#pragma region Pack F32

/** The Jacobi eigenanalysis of the 6 lower-triangle entries of @p matrix , stopping once its
 *  off-diagonal converges, as @c nk_jacobi_eigenanalysis_f64_serial_ does. */
NUMKONG_DEVICE void nk_shapes_eigenanalysis_f64_simt_(nk_f64_t *matrix, nk_f64_t *quaternion) {
    quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;
    for (int sweep = 0; sweep != 16; ++sweep) {
        nk_jacobi_conjugation_f64_simt_(0, 1, 2, matrix, matrix + 1, matrix + 2, matrix + 3, matrix + 4, matrix + 5,
                                        quaternion);
        nk_jacobi_conjugation_f64_simt_(1, 2, 0, matrix, matrix + 1, matrix + 2, matrix + 3, matrix + 4, matrix + 5,
                                        quaternion);
        nk_jacobi_conjugation_f64_simt_(2, 0, 1, matrix, matrix + 1, matrix + 2, matrix + 3, matrix + 4, matrix + 5,
                                        quaternion);
        nk_f64_t const off_diagonal = matrix[1] * matrix[1] + matrix[3] * matrix[3] + matrix[4] * matrix[4];
        nk_f64_t const diagonal = matrix[0] * matrix[0] + matrix[2] * matrix[2] + matrix[5] * matrix[5];
        if (off_diagonal <= 0x1p-53 * 0x1p-53 * diagonal) break;
    }
    nk_f64_t const inverse_length = nk_rsqrt_f64_simt_(
        nk_sum_two_products_f64_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f64_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= inverse_length, quaternion[1] *= inverse_length;
    quaternion[2] *= inverse_length, quaternion[3] *= inverse_length;
}

/** The eigenvector basis rows and ties, as @c nk_shapes_sorted_basis_f64_serial_ sorts them. */
NUMKONG_DEVICE void nk_shapes_sorted_basis_f64_simt_(nk_f64_t const *spreads, nk_f64_t const *quaternion,
                                                     nk_f64_t tie_tolerance, nk_f64_t *basis, int *upper_tied,
                                                     int *lower_tied) {
    nk_f64_t axes[9];
    nk_quaternion_to_mat3x3_f64_simt_(quaternion, axes);
    nk_f64_t eigenvalue_0 = spreads[0], eigenvalue_1 = spreads[2], eigenvalue_2 = spreads[5];
    int should_swap = eigenvalue_0 < eigenvalue_1;
    for (int row = 0; row != 3; ++row) nk_negating_swap_f64_simt_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 1]);
    nk_cond_swap_f64_simt_(should_swap, &eigenvalue_0, &eigenvalue_1);
    should_swap = eigenvalue_0 < eigenvalue_2;
    for (int row = 0; row != 3; ++row) nk_negating_swap_f64_simt_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 2]);
    nk_cond_swap_f64_simt_(should_swap, &eigenvalue_0, &eigenvalue_2);
    should_swap = eigenvalue_1 < eigenvalue_2;
    for (int row = 0; row != 3; ++row) nk_negating_swap_f64_simt_(should_swap, &axes[row * 3 + 1], &axes[row * 3 + 2]);
    nk_cond_swap_f64_simt_(should_swap, &eigenvalue_1, &eigenvalue_2);
    nk_f64_t const tie = tie_tolerance * eigenvalue_0;
    *upper_tied = eigenvalue_0 - eigenvalue_1 <= tie, *lower_tied = eigenvalue_1 - eigenvalue_2 <= tie;
    int const first = *upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) basis[row * 3 + cell] = axes[cell * 3 + (first + row) % 3];
}

/** The frame quaternion and its matrix, as @c nk_shapes_frame_f64_serial_ derives them. */
NUMKONG_DEVICE void nk_shapes_frame_f64_simt_(nk_f64_t const *basis, int upper_tied, nk_f64_t *frame, nk_f64_t *axes) {
    int const first = upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) axes[cell * 3 + (first + row) % 3] = basis[row * 3 + cell];
    nk_f64_t const trace = axes[0] + axes[4] + axes[8];
    nk_f64_t quaternion[4], divisor;
    if (trace > 0) {
        divisor = 2 * nk_sqrt_f64_simt_(trace + 1);
        quaternion[0] = (axes[7] - axes[5]) / divisor, quaternion[1] = (axes[2] - axes[6]) / divisor;
        quaternion[2] = (axes[3] - axes[1]) / divisor, quaternion[3] = divisor / 4;
    }
    else if (axes[0] > axes[4] && axes[0] > axes[8]) {
        divisor = 2 * nk_sqrt_f64_simt_(1 + axes[0] - axes[4] - axes[8]);
        quaternion[0] = divisor / 4, quaternion[1] = (axes[1] + axes[3]) / divisor;
        quaternion[2] = (axes[2] + axes[6]) / divisor, quaternion[3] = (axes[7] - axes[5]) / divisor;
    }
    else if (axes[4] > axes[8]) {
        divisor = 2 * nk_sqrt_f64_simt_(1 + axes[4] - axes[0] - axes[8]);
        quaternion[0] = (axes[1] + axes[3]) / divisor, quaternion[1] = divisor / 4;
        quaternion[2] = (axes[5] + axes[7]) / divisor, quaternion[3] = (axes[2] - axes[6]) / divisor;
    }
    else {
        divisor = 2 * nk_sqrt_f64_simt_(1 + axes[8] - axes[0] - axes[4]);
        quaternion[0] = (axes[2] + axes[6]) / divisor, quaternion[1] = (axes[5] + axes[7]) / divisor;
        quaternion[2] = divisor / 4, quaternion[3] = (axes[3] - axes[1]) / divisor;
    }
    nk_f64_t const inverse_norm = nk_rsqrt_f64_simt_(
        nk_sum_two_products_f64_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f64_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    frame[0] = -quaternion[0] * inverse_norm, frame[1] = -quaternion[1] * inverse_norm;
    frame[2] = -quaternion[2] * inverse_norm, frame[3] = quaternion[3] * inverse_norm;
    nk_quaternion_to_mat3x3_f64_simt_(frame, axes);
}

/** Whether @p x is finite, as @c nk_shapes_finite_f64_serial_ reads it from the exponent bits. */
NUMKONG_DEVICE int nk_shapes_finite_f64_simt_(nk_f64_t x) {
    return ((nk_u64_t)__double_as_longlong(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/** @copydoc nk_shapes_finite_f64_simt_ */
NUMKONG_DEVICE int nk_shapes_finite_f32_simt_(nk_f32_t x) { return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u; }

/** The header from the stored points' moments, as @c nk_shapes_close_pack_f64_serial_ closes it. */
NUMKONG_DEVICE void nk_shapes_close_pack_f64_simt_(nk_shapes_packed_header_f64_t *header, nk_size_t count,
                                                   nk_f64_t const *centroid, nk_f64_t *moments, nk_f64_t max_radius) {
    nk_cond_swap_f64_simt_(moments[0] < moments[2], &moments[0], &moments[2]);
    nk_cond_swap_f64_simt_(moments[0] < moments[5], &moments[0], &moments[5]);
    nk_cond_swap_f64_simt_(moments[2] < moments[5], &moments[2], &moments[5]);
    header->points = (nk_u64_t)count;
    header->centroid[0] = centroid[0], header->centroid[1] = centroid[1], header->centroid[2] = centroid[2];
    header->spreads[0] = moments[0], header->spreads[1] = moments[2], header->spreads[2] = moments[5];
    // A non-finite stored point leaves the spreads non-finite, and the largest radius NaN
    header->max_radius = nk_shapes_finite_f64_simt_(moments[0] + moments[2] + moments[5]) ? max_radius : nk_f64_nan_();
}

nk_define_shapes_settle_(f32, f64, nk_assign_from_to_, nk_sqrt_f64_simt_, nk_rsqrt_f64_simt_, 0x1p-16, NUMKONG_DEVICE,
                         simt)

#pragma endregion Pack F32

#pragma region Pack F16

/** The Jacobi eigenanalysis of the 6 lower-triangle entries of @p matrix , stopping once its
 *  off-diagonal converges, as @c nk_jacobi_eigenanalysis_f32_serial_ does. */
NUMKONG_DEVICE void nk_shapes_eigenanalysis_f32_simt_(nk_f32_t *matrix, nk_f32_t *quaternion) {
    quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;
    for (int sweep = 0; sweep != 16; ++sweep) {
        nk_jacobi_conjugation_f32_simt_(0, 1, 2, matrix, matrix + 1, matrix + 2, matrix + 3, matrix + 4, matrix + 5,
                                        quaternion);
        nk_jacobi_conjugation_f32_simt_(1, 2, 0, matrix, matrix + 1, matrix + 2, matrix + 3, matrix + 4, matrix + 5,
                                        quaternion);
        nk_jacobi_conjugation_f32_simt_(2, 0, 1, matrix, matrix + 1, matrix + 2, matrix + 3, matrix + 4, matrix + 5,
                                        quaternion);
        nk_f32_t const off_diagonal = matrix[1] * matrix[1] + matrix[3] * matrix[3] + matrix[4] * matrix[4];
        nk_f32_t const diagonal = matrix[0] * matrix[0] + matrix[2] * matrix[2] + matrix[5] * matrix[5];
        if (off_diagonal <= 0x1p-24f * 0x1p-24f * diagonal) break;
    }
    nk_f32_t const inverse_length = nk_rsqrt_f32_simt_(
        nk_sum_two_products_f32_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= inverse_length, quaternion[1] *= inverse_length;
    quaternion[2] *= inverse_length, quaternion[3] *= inverse_length;
}

/** The eigenvector basis rows and ties, as @c nk_shapes_sorted_basis_f32_serial_ sorts them. */
NUMKONG_DEVICE void nk_shapes_sorted_basis_f32_simt_(nk_f32_t const *spreads, nk_f32_t const *quaternion,
                                                     nk_f32_t tie_tolerance, nk_f32_t *basis, int *upper_tied,
                                                     int *lower_tied) {
    nk_f32_t axes[9];
    nk_quaternion_to_mat3x3_f32_simt_(quaternion, axes);
    nk_f32_t eigenvalue_0 = spreads[0], eigenvalue_1 = spreads[2], eigenvalue_2 = spreads[5];
    int should_swap = eigenvalue_0 < eigenvalue_1;
    for (int row = 0; row != 3; ++row) nk_negating_swap_f32_simt_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 1]);
    nk_cond_swap_f32_simt_(should_swap, &eigenvalue_0, &eigenvalue_1);
    should_swap = eigenvalue_0 < eigenvalue_2;
    for (int row = 0; row != 3; ++row) nk_negating_swap_f32_simt_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 2]);
    nk_cond_swap_f32_simt_(should_swap, &eigenvalue_0, &eigenvalue_2);
    should_swap = eigenvalue_1 < eigenvalue_2;
    for (int row = 0; row != 3; ++row) nk_negating_swap_f32_simt_(should_swap, &axes[row * 3 + 1], &axes[row * 3 + 2]);
    nk_cond_swap_f32_simt_(should_swap, &eigenvalue_1, &eigenvalue_2);
    nk_f32_t const tie = tie_tolerance * eigenvalue_0;
    *upper_tied = eigenvalue_0 - eigenvalue_1 <= tie, *lower_tied = eigenvalue_1 - eigenvalue_2 <= tie;
    int const first = *upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) basis[row * 3 + cell] = axes[cell * 3 + (first + row) % 3];
}

/** The frame quaternion and its matrix, as @c nk_shapes_frame_f32_serial_ derives them. */
NUMKONG_DEVICE void nk_shapes_frame_f32_simt_(nk_f32_t const *basis, int upper_tied, nk_f32_t *frame, nk_f32_t *axes) {
    int const first = upper_tied ? 0 : 1;
    for (int row = 0; row != 3; ++row)
        for (int cell = 0; cell != 3; ++cell) axes[cell * 3 + (first + row) % 3] = basis[row * 3 + cell];
    nk_f32_t const trace = axes[0] + axes[4] + axes[8];
    nk_f32_t quaternion[4], divisor;
    if (trace > 0) {
        divisor = 2 * nk_sqrt_f32_simt_(trace + 1);
        quaternion[0] = (axes[7] - axes[5]) / divisor, quaternion[1] = (axes[2] - axes[6]) / divisor;
        quaternion[2] = (axes[3] - axes[1]) / divisor, quaternion[3] = divisor / 4;
    }
    else if (axes[0] > axes[4] && axes[0] > axes[8]) {
        divisor = 2 * nk_sqrt_f32_simt_(1 + axes[0] - axes[4] - axes[8]);
        quaternion[0] = divisor / 4, quaternion[1] = (axes[1] + axes[3]) / divisor;
        quaternion[2] = (axes[2] + axes[6]) / divisor, quaternion[3] = (axes[7] - axes[5]) / divisor;
    }
    else if (axes[4] > axes[8]) {
        divisor = 2 * nk_sqrt_f32_simt_(1 + axes[4] - axes[0] - axes[8]);
        quaternion[0] = (axes[1] + axes[3]) / divisor, quaternion[1] = divisor / 4;
        quaternion[2] = (axes[5] + axes[7]) / divisor, quaternion[3] = (axes[2] - axes[6]) / divisor;
    }
    else {
        divisor = 2 * nk_sqrt_f32_simt_(1 + axes[8] - axes[0] - axes[4]);
        quaternion[0] = (axes[2] + axes[6]) / divisor, quaternion[1] = (axes[5] + axes[7]) / divisor;
        quaternion[2] = divisor / 4, quaternion[3] = (axes[3] - axes[1]) / divisor;
    }
    nk_f32_t const inverse_norm = nk_rsqrt_f32_simt_(
        nk_sum_two_products_f32_simt_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_simt_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    frame[0] = -quaternion[0] * inverse_norm, frame[1] = -quaternion[1] * inverse_norm;
    frame[2] = -quaternion[2] * inverse_norm, frame[3] = quaternion[3] * inverse_norm;
    nk_quaternion_to_mat3x3_f32_simt_(frame, axes);
}

/** The header from the stored points' moments, as @c nk_shapes_close_pack_f32_serial_ closes it. */
NUMKONG_DEVICE void nk_shapes_close_pack_f32_simt_(nk_shapes_packed_header_f32_t *header, nk_size_t count,
                                                   nk_f32_t const *centroid, nk_f32_t *moments, nk_f32_t max_radius) {
    nk_cond_swap_f32_simt_(moments[0] < moments[2], &moments[0], &moments[2]);
    nk_cond_swap_f32_simt_(moments[0] < moments[5], &moments[0], &moments[5]);
    nk_cond_swap_f32_simt_(moments[2] < moments[5], &moments[2], &moments[5]);
    header->points = (nk_u32_t)count;
    header->centroid[0] = centroid[0], header->centroid[1] = centroid[1], header->centroid[2] = centroid[2];
    header->spreads[0] = moments[0], header->spreads[1] = moments[2], header->spreads[2] = moments[5];
    // A non-finite stored point leaves the spreads non-finite, and the largest radius NaN
    header->max_radius = nk_shapes_finite_f32_simt_(moments[0] + moments[2] + moments[5]) ? max_radius : nk_f32_nan_();
}

nk_define_shapes_settle_(f16, f32, nk_f16_to_f32_simt_, nk_sqrt_f32_simt_, nk_rsqrt_f32_simt_, 0x1p-7f, NUMKONG_DEVICE,
                         simt)

#pragma endregion Pack F16

#pragma region Warp Pack

/** Generates the pack of @p input_type points by a whole team of 32 lanes for @p vendor , @c cuda
 *  or @c rocm , after @c nk_define_shapes_pack_ of the serial backend, laying points out as it
 *  does: the moments by xor shuffles of the vendor, the frame on lane zero, the points by every
 *  lane. Also the team's sums of @p math_type values, leaving every lane the same totals, as each
 *  butterfly step adds the same two values in either order, and the broadcast of lane zero's
 *  values, bit for bit with negative zeros, so each @p math_type takes a single instance. Tied
 *  eigenvalues settle through the @c simt instance of @c nk_define_shapes_settle_ . */
#define nk_define_shapes_pack_simt_(input_type, math_type, load_and_convert, convert_and_store, tie_tolerance, vendor) \
    NUMKONG_DEVICE void nk_shapes_warp_sum_##math_type##_##vendor##_(nk_##math_type##_t *values, int count) {          \
        for (unsigned offset = 16; offset; offset >>= 1)                                                               \
            for (int index = 0; index != count; ++index)                                                               \
                values[index] += nk_shuffle_xor_##math_type##_##vendor##_(values[index], offset);                      \
    }                                                                                                                  \
    NUMKONG_DEVICE void nk_shapes_warp_broadcast_##math_type##_##vendor##_(nk_##math_type##_t *values, int count,      \
                                                                           unsigned lane) {                            \
        for (unsigned offset = 16; offset; offset >>= 1)                                                               \
            for (int index = 0; index != count; ++index) {                                                             \
                nk_##math_type##_t const other = nk_shuffle_xor_##math_type##_##vendor##_(values[index], offset);      \
                values[index] = lane & offset ? other : values[index];                                                 \
            }                                                                                                          \
    }                                                                                                                  \
    NUMKONG_DEVICE void nk_shapes_pack_##input_type##_##vendor##_(nk_##input_type##_t const *points, nk_size_t count,  \
                                                                  void *packed) {                                      \
        unsigned const lane = threadIdx.x % 32;                                                                        \
        nk_shapes_packed_header_##math_type##_t *header = (nk_shapes_packed_header_##math_type##_t *)packed;           \
        nk_u64_t *header_words = (nk_u64_t *)packed;                                                                   \
        nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_##math_type##_t),  \
                                                                     nk_shapes_alignment_k);                           \
        nk_size_t const axis_stride = nk_size_round_up_to_multiple_(count * sizeof(nk_##input_type##_t),               \
                                                                    nk_shapes_alignment_k) /                           \
                                      sizeof(nk_##input_type##_t);                                                     \
        nk_##input_type##_t *packed_x = (nk_##input_type##_t *)((char *)packed + header_bytes);                        \
        if (lane == 0) {                                                                                               \
            for (nk_size_t word = 0; word != header_bytes / sizeof(nk_u64_t); ++word) header_words[word] = 0;          \
            header->frame[3] = 1, header->scale = 1;                                                                   \
        }                                                                                                              \
        for (nk_size_t index = count + lane; index < axis_stride; index += 32)                                         \
            for (int axis = 0; axis != 3; ++axis) packed_x[axis * axis_stride + index] = 0;                            \
        if (!count) return;                                                                                            \
        nk_##math_type##_t x, y, z, product, sums[3] = {0, 0, 0}, covariance[6] = {0, 0, 0, 0, 0, 0};                  \
        for (nk_size_t index = lane; index < count; index += 32) {                                                     \
            load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);                \
            load_and_convert(points + index * 3 + 2, &z);                                                              \
            sums[0] += x, sums[1] += y, sums[2] += z;                                                                  \
        }                                                                                                              \
        nk_shapes_warp_sum_##math_type##_##vendor##_(sums, 3);                                                         \
        nk_##math_type##_t const points_count = (nk_##math_type##_t)count;                                             \
        nk_##math_type##_t const centroid[3] = {sums[0] / points_count, sums[1] / points_count,                        \
                                                sums[2] / points_count};                                               \
        for (nk_size_t index = lane; index < count; index += 32) {                                                     \
            load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);                \
            load_and_convert(points + index * 3 + 2, &z);                                                              \
            x -= centroid[0], y -= centroid[1], z -= centroid[2];                                                      \
            product = x * x, covariance[0] += product, product = y * x, covariance[1] += product;                      \
            product = y * y, covariance[2] += product, product = z * x, covariance[3] += product;                      \
            product = z * y, covariance[4] += product, product = z * z, covariance[5] += product;                      \
        }                                                                                                              \
        nk_shapes_warp_sum_##math_type##_##vendor##_(covariance, 6);                                                   \
        for (int entry = 0; entry != 6; ++entry) covariance[entry] /= points_count;                                    \
        nk_##math_type##_t const spread = covariance[0] + covariance[2] + covariance[5];                               \
        nk_##math_type##_t frame[4] = {0, 0, 0, 1}, quaternion[4], basis[9], axes[9];                                  \
        if (lane == 0) {                                                                                               \
            int upper_tied, lower_tied;                                                                                \
            nk_shapes_eigenanalysis_##math_type##_simt_(covariance, quaternion);                                       \
            nk_shapes_sorted_basis_##math_type##_simt_(covariance, quaternion, tie_tolerance, basis, &upper_tied,      \
                                                       &lower_tied);                                                   \
            if (upper_tied && lower_tied) nk_shapes_pick_axis_##input_type##_simt_(points, count, centroid, basis);    \
            else if (upper_tied || lower_tied)                                                                         \
                nk_shapes_turn_plane_##input_type##_simt_(points, count, centroid, basis);                             \
            nk_shapes_frame_##math_type##_simt_(basis, upper_tied, frame, axes);                                       \
        }                                                                                                              \
        nk_shapes_warp_broadcast_##math_type##_##vendor##_(frame, 4, lane);                                            \
        nk_##math_type##_t rotated[3], moments[6], max_norm_squared, scale = 1;                                        \
        nk_##math_type##_t const limit = sizeof(nk_##input_type##_t) == 2 ? 0x1.ffp15 : 0x1.ffp127;                    \
        /* Points past the storage range pack again by the least power of two keeping them finite */                   \
        for (int attempt = 0; attempt != 2; ++attempt) {                                                               \
            nk_quaternion_to_mat3x3_##math_type##_simt_(frame, axes);                                                  \
            for (int cell = 0; cell != 9; ++cell) axes[cell] /= scale;                                                 \
            for (int entry = 0; entry != 6; ++entry) moments[entry] = 0;                                               \
            max_norm_squared = 0;                                                                                      \
            for (nk_size_t index = lane; index < count; index += 32) {                                                 \
                load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);            \
                load_and_convert(points + index * 3 + 2, &z);                                                          \
                x -= centroid[0], y -= centroid[1], z -= centroid[2];                                                  \
                for (int axis = 0; axis != 3; ++axis) {                                                                \
                    rotated[axis] = axes[axis * 3 + 0] * x;                                                            \
                    product = axes[axis * 3 + 1] * y, rotated[axis] += product;                                        \
                    product = axes[axis * 3 + 2] * z, rotated[axis] += product;                                        \
                    convert_and_store(&rotated[axis], packed_x + axis * axis_stride + index);                          \
                    load_and_convert(packed_x + axis * axis_stride + index, &rotated[axis]);                           \
                }                                                                                                      \
                x = rotated[0], y = rotated[1], z = rotated[2];                                                        \
                nk_##math_type##_t const xx = x * x, yy = y * y, zz = z * z, norm_squared = xx + yy + zz;              \
                moments[0] += xx, moments[2] += yy, moments[5] += zz;                                                  \
                product = y * x, moments[1] += product, product = z * x, moments[3] += product;                        \
                product = z * y, moments[4] += product;                                                                \
                max_norm_squared = norm_squared > max_norm_squared ? norm_squared : max_norm_squared;                  \
            }                                                                                                          \
            nk_shapes_warp_sum_##math_type##_##vendor##_(moments, 6);                                                  \
            for (unsigned offset = 16; offset; offset >>= 1) {                                                         \
                nk_##math_type##_t const other = nk_shuffle_xor_##math_type##_##vendor##_(max_norm_squared, offset);   \
                max_norm_squared = other > max_norm_squared ? other : max_norm_squared;                                \
            }                                                                                                          \
            if (nk_shapes_finite_##math_type##_simt_(max_norm_squared) ||                                              \
                !nk_shapes_finite_##math_type##_simt_(spread))                                                         \
                break;                                                                                                 \
            nk_##math_type##_t reach = 0;                                                                              \
            for (nk_size_t index = lane; index < count; index += 32) {                                                 \
                load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);            \
                load_and_convert(points + index * 3 + 2, &z);                                                          \
                x -= centroid[0], y -= centroid[1], z -= centroid[2];                                                  \
                nk_##math_type##_t const norm_squared = x * x + y * y + z * z;                                         \
                reach = norm_squared > reach ? norm_squared : reach;                                                   \
            }                                                                                                          \
            for (unsigned offset = 16; offset; offset >>= 1) {                                                         \
                nk_##math_type##_t const other = nk_shuffle_xor_##math_type##_##vendor##_(reach, offset);              \
                reach = other > reach ? other : reach;                                                                 \
            }                                                                                                          \
            while (nk_sqrt_##math_type##_simt_(reach) > limit * scale) scale *= 2;                                     \
        }                                                                                                              \
        if (lane != 0) return;                                                                                         \
        header->scale = scale;                                                                                         \
        for (int entry = 0; entry != 6; ++entry) moments[entry] /= points_count;                                       \
        nk_shapes_eigenanalysis_##math_type##_simt_(moments, quaternion);                                              \
        for (int component = 0; component != 4; ++component) header->frame[component] = frame[component];              \
        nk_shapes_close_pack_##math_type##_simt_(header, count, centroid, moments,                                     \
                                                 nk_sqrt_##math_type##_simt_(max_norm_squared));                       \
    }

#pragma endregion Warp Pack

#pragma region Chamfer and Hausdorff

/** The x array of a pack of F32 points, with the elements from each axis to the next. */
NUMKONG_DEVICE nk_f32_t const *nk_shapes_packed_axes_f32_simt_(void const *packed, nk_size_t *axis_stride) {
    nk_size_t const points = (nk_size_t)((nk_shapes_packed_header_f64_t const *)packed)->points;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f64_t),
                                                                 nk_shapes_alignment_k);
    *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_f32_t), nk_shapes_alignment_k) / sizeof(nk_f32_t);
    return (nk_f32_t const *)((char const *)packed + header_bytes);
}

/** The x array of a pack of F16 points, with the elements from each axis to the next. */
NUMKONG_DEVICE nk_f16_t const *nk_shapes_packed_axes_f16_simt_(void const *packed, nk_size_t *axis_stride) {
    nk_size_t const points = ((nk_shapes_packed_header_f32_t const *)packed)->points;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f32_t),
                                                                 nk_shapes_alignment_k);
    *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_f16_t), nk_shapes_alignment_k) / sizeof(nk_f16_t);
    return (nk_f16_t const *)((char const *)packed + header_bytes);
}

/** The x array of a pack of F64 points, with the elements from each axis to the next. */
NUMKONG_DEVICE nk_f64_t const *nk_shapes_packed_axes_f64_simt_(void const *packed, nk_size_t *axis_stride) {
    nk_size_t const points = (nk_size_t)((nk_shapes_packed_header_f64_t const *)packed)->points;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f64_t),
                                                                 nk_shapes_alignment_k);
    *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_f64_t), nk_shapes_alignment_k) / sizeof(nk_f64_t);
    return (nk_f64_t const *)((char const *)packed + header_bytes);
}

/** Whether two packs of F32 points hold only finite points, as their largest radii tell, like
 *  @c nk_shapes_packs_finite_f64_serial_ . */
NUMKONG_DEVICE int nk_shapes_packs_finite_f32_simt_(void const *a_packed, void const *b_packed) {
    return nk_shapes_finite_f64_simt_(((nk_shapes_packed_header_f64_t const *)a_packed)->max_radius) &
           nk_shapes_finite_f64_simt_(((nk_shapes_packed_header_f64_t const *)b_packed)->max_radius);
}

/** Whether two packs of F16 points hold only finite points. */
NUMKONG_DEVICE int nk_shapes_packs_finite_f16_simt_(void const *a_packed, void const *b_packed) {
    return nk_shapes_finite_f32_simt_(((nk_shapes_packed_header_f32_t const *)a_packed)->max_radius) &
           nk_shapes_finite_f32_simt_(((nk_shapes_packed_header_f32_t const *)b_packed)->max_radius);
}

/** The unit of a pack of F32 points, which its distances multiply its points by, as
 *  @c nk_shapes_unit_f64_serial_ reads it from the pack's scale. */
NUMKONG_DEVICE nk_f64_t nk_shapes_unit_f32_simt_(void const *packed) {
    nk_f64_t const scale = ((nk_shapes_packed_header_f64_t const *)packed)->scale;
    nk_u64_t const bits = (nk_u64_t)__double_as_longlong(scale);
    return bits > 0x3FF0000000000000ull && bits < 0x7FF0000000000000ull && !(bits & 0x000FFFFFFFFFFFFFull) ? scale : 1;
}

/** The unit of a pack of F16 points, as @c nk_shapes_unit_f32_serial_ reads it. */
NUMKONG_DEVICE nk_f32_t nk_shapes_unit_f16_simt_(void const *packed) {
    nk_f32_t const scale = ((nk_shapes_packed_header_f32_t const *)packed)->scale;
    nk_u32_t const bits = __float_as_uint(scale);
    return bits > 0x3F800000u && bits < 0x7F800000u && !(bits & 0x007FFFFFu) ? scale : 1;
}

/** One packed F16 coordinate in F32, exactly. Packs hold finite coordinates, so it skips the
 *  compare and select per value that @c nk_f16_to_f32_simt_ spends keeping NaN payloads. */
NUMKONG_DEVICE nk_f32_t nk_shapes_coordinate_f16_simt_(nk_f16_t const *coordinate) {
    return __half2float(__ushort_as_half(*(unsigned short const *)coordinate));
}

/** The least squared distance from the outer point to the inner points of F32 under each of the 8
 *  axis flips whose bit @p live_flips holds, widened to F64 and rounded in the serial order, so
 *  each equals the serial one, times @p squared_unit , the square of the inner cloud's unit. The
 *  other flips read 0, so they add nothing to a sum. */
NUMKONG_DEVICE void nk_shapes_nearest_squares_f32_simt_(nk_f64_t outer_x, nk_f64_t outer_y, nk_f64_t outer_z,
                                                        nk_f32_t const *inner_axes, nk_size_t inner_stride,
                                                        nk_size_t inner_count, unsigned live_flips,
                                                        nk_f64_t squared_unit, nk_f64_t *nearest) {
    for (int flip = 0; flip != 8; ++flip) nearest[flip] = (live_flips >> flip) & 1 ? NUMKONG_F64_INF : 0;
    for (nk_size_t index = 0; index != inner_count; ++index) {
        nk_f64_t const inner_x = inner_axes[index], inner_y = inner_axes[inner_stride + index],
                       inner_z = inner_axes[2 * inner_stride + index];
        // A flip negates an inner axis, turning its difference into a sum
        nk_f64_t const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;
        nk_f64_t const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;
        nk_f64_t const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;
        nk_f64_t const minus_xx = __dmul_rn(minus_x, minus_x), plus_xx = __dmul_rn(plus_x, plus_x);
        nk_f64_t const minus_yy = __dmul_rn(minus_y, minus_y), plus_yy = __dmul_rn(plus_y, plus_y);
        nk_f64_t const minus_zz = __dmul_rn(minus_z, minus_z), plus_zz = __dmul_rn(plus_z, plus_z);
        nk_f64_t const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy, plus_xx + plus_yy};
        for (int flip = 0; flip != 8; ++flip) {
            if (!((live_flips >> flip) & 1)) continue;
            nk_f64_t const distance_squared = planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz);
            nearest[flip] = distance_squared < nearest[flip] ? distance_squared : nearest[flip];
        }
    }
    for (int flip = 0; flip != 8; ++flip) nearest[flip] *= squared_unit;
}

/** The least squared distance from the outer point to the inner points of F16 under each of the 8
 *  axis flips whose bit @p live_flips holds, widened to F32 and rounded in the serial order, so
 *  each equals the serial one, times @p squared_unit , the square of the inner cloud's unit. The
 *  other flips read 0, so they add nothing to a sum. The minimum is @c fminf , one instruction
 *  where a select takes two, as no square is NaN or −0. */
NUMKONG_DEVICE void nk_shapes_nearest_squares_f16_simt_(nk_f32_t outer_x, nk_f32_t outer_y, nk_f32_t outer_z,
                                                        nk_f16_t const *inner_axes, nk_size_t inner_stride,
                                                        nk_size_t inner_count, unsigned live_flips,
                                                        nk_f32_t squared_unit, nk_f32_t *nearest) {
    for (int flip = 0; flip != 8; ++flip) nearest[flip] = (live_flips >> flip) & 1 ? NUMKONG_F32_INF : 0;
    for (nk_size_t index = 0; index != inner_count; ++index) {
        nk_f32_t const inner_x = nk_shapes_coordinate_f16_simt_(inner_axes + index);
        nk_f32_t const inner_y = nk_shapes_coordinate_f16_simt_(inner_axes + inner_stride + index);
        nk_f32_t const inner_z = nk_shapes_coordinate_f16_simt_(inner_axes + 2 * inner_stride + index);
        // A flip negates an inner axis, turning its difference into a sum
        nk_f32_t const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;
        nk_f32_t const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;
        nk_f32_t const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;
        nk_f32_t const minus_xx = __fmul_rn(minus_x, minus_x), plus_xx = __fmul_rn(plus_x, plus_x);
        nk_f32_t const minus_yy = __fmul_rn(minus_y, minus_y), plus_yy = __fmul_rn(plus_y, plus_y);
        nk_f32_t const minus_zz = __fmul_rn(minus_z, minus_z), plus_zz = __fmul_rn(plus_z, plus_z);
        nk_f32_t const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy, plus_xx + plus_yy};
        for (int flip = 0; flip != 8; ++flip)
            if ((live_flips >> flip) & 1)
                nearest[flip] = fminf(planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz), nearest[flip]);
    }
    for (int flip = 0; flip != 8; ++flip) nearest[flip] *= squared_unit;
}

/** A lower bound of the Hausdorff distance between two packs of F32 points from their headers
 *  alone: the gap between their largest radii, less 8 roundings of those radii, as each is stored 3
 *  off and the gap and the computed distance add 5. */
NUMKONG_DEVICE nk_f64_t nk_hausdorff_bound_packed_f32_simt_(void const *a_packed, void const *b_packed) {
    nk_f64_t const a_radius = ((nk_shapes_packed_header_f64_t const *)a_packed)->max_radius *
                              nk_shapes_unit_f32_simt_(a_packed);
    nk_f64_t const b_radius = ((nk_shapes_packed_header_f64_t const *)b_packed)->max_radius *
                              nk_shapes_unit_f32_simt_(b_packed);
    nk_f64_t const slack = 8 * 0x1p-53 * (a_radius + b_radius);
    nk_f64_t const difference = a_radius - b_radius;
    nk_f64_t const gap = (difference < 0 ? -difference : difference) - slack;
    return gap > 0 ? gap : 0;
}

/** A lower bound of the Hausdorff distance between two packs of F16 points from their headers
 *  alone: the gap between their largest radii, less 8 roundings of those radii, as each is stored 3
 *  off and the gap and the computed distance add 5. */
NUMKONG_DEVICE nk_f32_t nk_hausdorff_bound_packed_f16_simt_(void const *a_packed, void const *b_packed) {
    nk_f32_t const a_radius = ((nk_shapes_packed_header_f32_t const *)a_packed)->max_radius *
                              nk_shapes_unit_f16_simt_(a_packed);
    nk_f32_t const b_radius = ((nk_shapes_packed_header_f32_t const *)b_packed)->max_radius *
                              nk_shapes_unit_f16_simt_(b_packed);
    nk_f32_t const slack = 8 * 0x1p-24f * (a_radius + b_radius);
    nk_f32_t const difference = a_radius - b_radius;
    nk_f32_t const gap = (difference < 0 ? -difference : difference) - slack;
    return gap > 0 ? gap : 0;
}

/** The Chamfer distance between two packs of F32 points on one thread, for clouds too small to
 *  split across a warp. Distances up to @p limit are exact; past it, the thread may stop early and
 *  return a lower bound that also lies past @p limit . */
NUMKONG_DEVICE nk_f64_t nk_chamfer_packed_f32_simt_(void const *a_packed, void const *b_packed, nk_f64_t limit) {
    nk_size_t const a_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;
    nk_size_t const b_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;
    if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();
    if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F64_INF;
    nk_size_t a_stride, b_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(a_packed, &a_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(b_packed, &b_stride);
    // Per flip, the finished directions' mean distances: F/n after one, F/n + B/m after both
    nk_f64_t means[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int direction = 0; direction != 2; ++direction) {
        nk_f32_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f64_t const inner_unit = nk_shapes_unit_f32_simt_(direction ? a_packed : b_packed);
        nk_f64_t const outer_factor = nk_shapes_unit_f32_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f64_t const squared_unit = inner_unit * inner_unit;
        nk_f64_t const count = (nk_f64_t)outer_count;
        nk_f64_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
        for (nk_size_t point = 0; point != outer_count; ++point) {
            nk_shapes_nearest_squares_f32_simt_(outer_axes[point] * outer_factor,
                                                outer_axes[outer_stride + point] * outer_factor,
                                                outer_axes[2 * outer_stride + point] * outer_factor, inner_axes,
                                                inner_stride, inner_count, 0xFF, squared_unit, nearest);
            int exceeded = 1;
            for (int flip = 0; flip != 8; ++flip) {
                sums[flip] += __dsqrt_rn(nearest[flip]);
                exceeded &= sums[flip] > (2 * limit - means[flip]) * count;
            }
            if (!exceeded) continue;
            nk_f64_t partial = NUMKONG_F64_INF;
            for (int flip = 0; flip != 8; ++flip) {
                nk_f64_t const chamfer = (means[flip] + sums[flip] / count) / 2;
                partial = chamfer < partial ? chamfer : partial;
            }
            if (partial > limit) return partial;
        }
        for (int flip = 0; flip != 8; ++flip) means[flip] += sums[flip] / count;
    }
    nk_f64_t best = means[0] / 2;
    for (int flip = 1; flip != 8; ++flip) best = means[flip] / 2 < best ? means[flip] / 2 : best;
    return best;
}

/** The Chamfer distance between two packs of F16 points on one thread, for clouds too small to
 *  split across a warp. Distances up to @p limit are exact; past it, the thread may stop early and
 *  return a lower bound that also lies past @p limit . */
NUMKONG_DEVICE nk_f32_t nk_chamfer_packed_f16_simt_(void const *a_packed, void const *b_packed, nk_f32_t limit) {
    nk_size_t const a_count = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;
    nk_size_t const b_count = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;
    if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();
    if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F32_INF;
    nk_size_t a_stride, b_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(a_packed, &a_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(b_packed, &b_stride);
    // Per flip, the finished directions' mean distances: F/n after one, F/n + B/m after both
    nk_f32_t means[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int direction = 0; direction != 2; ++direction) {
        nk_f16_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f32_t const inner_unit = nk_shapes_unit_f16_simt_(direction ? a_packed : b_packed);
        nk_f32_t const outer_factor = nk_shapes_unit_f16_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f32_t const squared_unit = inner_unit * inner_unit;
        nk_f32_t const count = (nk_f32_t)outer_count;
        nk_f32_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
        for (nk_size_t point = 0; point != outer_count; ++point) {
            nk_shapes_nearest_squares_f16_simt_(
                nk_shapes_coordinate_f16_simt_(outer_axes + point) * outer_factor,
                nk_shapes_coordinate_f16_simt_(outer_axes + outer_stride + point) * outer_factor,
                nk_shapes_coordinate_f16_simt_(outer_axes + 2 * outer_stride + point) * outer_factor, inner_axes,
                inner_stride, inner_count, 0xFF, squared_unit, nearest);
            int exceeded = 1;
            for (int flip = 0; flip != 8; ++flip) {
                sums[flip] += __fsqrt_rn(nearest[flip]);
                exceeded &= sums[flip] > (2 * limit - means[flip]) * count;
            }
            if (!exceeded) continue;
            nk_f32_t partial = NUMKONG_F32_INF;
            for (int flip = 0; flip != 8; ++flip) {
                nk_f32_t const chamfer = (means[flip] + sums[flip] / count) / 2;
                partial = chamfer < partial ? chamfer : partial;
            }
            if (partial > limit) return partial;
        }
        for (int flip = 0; flip != 8; ++flip) means[flip] += sums[flip] / count;
    }
    nk_f32_t best = means[0] / 2;
    for (int flip = 1; flip != 8; ++flip) best = means[flip] / 2 < best ? means[flip] / 2 : best;
    return best;
}

/** The Hausdorff distance between two packs of F32 points on one thread, for clouds too small to
 *  split across a warp. Distances up to @p limit are exact; past it, the thread may return early,
 *  even before reading a point, with a lower bound that also lies past @p limit . A square root
 *  keeps the order of its inputs, so the farthest nearest point is found among squares. */
NUMKONG_DEVICE nk_f64_t nk_hausdorff_packed_f32_simt_(void const *a_packed, void const *b_packed, nk_f64_t limit) {
    nk_size_t const a_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;
    nk_size_t const b_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;
    if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();
    if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F64_INF;
    nk_f64_t const bound = nk_hausdorff_bound_packed_f32_simt_(a_packed, b_packed);
    if (bound > limit) return bound;
    nk_size_t a_stride, b_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(a_packed, &a_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(b_packed, &b_stride);
    nk_f64_t const limit_squared = limit * limit;
    nk_f64_t farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
    for (int direction = 0; direction != 2; ++direction) {
        nk_f32_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f64_t const inner_unit = nk_shapes_unit_f32_simt_(direction ? a_packed : b_packed);
        nk_f64_t const outer_factor = nk_shapes_unit_f32_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f64_t const squared_unit = inner_unit * inner_unit;
        for (nk_size_t point = 0; point != outer_count; ++point) {
            nk_shapes_nearest_squares_f32_simt_(outer_axes[point] * outer_factor,
                                                outer_axes[outer_stride + point] * outer_factor,
                                                outer_axes[2 * outer_stride + point] * outer_factor, inner_axes,
                                                inner_stride, inner_count, 0xFF, squared_unit, nearest);
            nk_f64_t least = NUMKONG_F64_INF;
            for (int flip = 0; flip != 8; ++flip) {
                farthest[flip] = nearest[flip] > farthest[flip] ? nearest[flip] : farthest[flip];
                least = farthest[flip] < least ? farthest[flip] : least;
            }
            if (least > limit_squared && __dsqrt_rn(least) > limit) return __dsqrt_rn(least);
        }
    }
    nk_f64_t least = farthest[0];
    for (int flip = 1; flip != 8; ++flip) least = farthest[flip] < least ? farthest[flip] : least;
    return __dsqrt_rn(least);
}

/** The Hausdorff distance between two packs of F16 points on one thread, for clouds too small to
 *  split across a warp. Distances up to @p limit are exact; past it, the thread may return early,
 *  even before reading a point, with a lower bound that also lies past @p limit . A square root
 *  keeps the order of its inputs, so the farthest nearest point is found among squares. */
NUMKONG_DEVICE nk_f32_t nk_hausdorff_packed_f16_simt_(void const *a_packed, void const *b_packed, nk_f32_t limit) {
    nk_size_t const a_count = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;
    nk_size_t const b_count = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;
    if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();
    if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F32_INF;
    nk_f32_t const bound = nk_hausdorff_bound_packed_f16_simt_(a_packed, b_packed);
    if (bound > limit) return bound;
    nk_size_t a_stride, b_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(a_packed, &a_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(b_packed, &b_stride);
    nk_f32_t const limit_squared = limit * limit;
    nk_f32_t farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];
    for (int direction = 0; direction != 2; ++direction) {
        nk_f16_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;
        nk_size_t const outer_stride = direction ? b_stride : a_stride, inner_stride = direction ? a_stride : b_stride;
        nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count;
        // The pass runs on the inner cloud's unit, with the outer points moved onto it
        nk_f32_t const inner_unit = nk_shapes_unit_f16_simt_(direction ? a_packed : b_packed);
        nk_f32_t const outer_factor = nk_shapes_unit_f16_simt_(direction ? b_packed : a_packed) / inner_unit;
        nk_f32_t const squared_unit = inner_unit * inner_unit;
        for (nk_size_t point = 0; point != outer_count; ++point) {
            nk_shapes_nearest_squares_f16_simt_(
                nk_shapes_coordinate_f16_simt_(outer_axes + point) * outer_factor,
                nk_shapes_coordinate_f16_simt_(outer_axes + outer_stride + point) * outer_factor,
                nk_shapes_coordinate_f16_simt_(outer_axes + 2 * outer_stride + point) * outer_factor, inner_axes,
                inner_stride, inner_count, 0xFF, squared_unit, nearest);
            nk_f32_t least = NUMKONG_F32_INF;
            for (int flip = 0; flip != 8; ++flip) {
                farthest[flip] = nearest[flip] > farthest[flip] ? nearest[flip] : farthest[flip];
                least = farthest[flip] < least ? farthest[flip] : least;
            }
            if (least > limit_squared && __fsqrt_rn(least) > limit) return __fsqrt_rn(least);
        }
    }
    nk_f32_t least = farthest[0];
    for (int flip = 1; flip != 8; ++flip) least = farthest[flip] < least ? farthest[flip] : least;
    return __fsqrt_rn(least);
}

#pragma endregion Chamfer and Hausdorff

#pragma region Transport Schedules

enum {

    /** Pairs the Wasserstein-Procrustes workspace keeps in flight, enough for every multiprocessor
     *  many times over. */
    nk_shapes_pair_slots_simt_k = 16384,

    /** Pairs times points the Gromov-Wasserstein workspace keeps in flight, between 16 and 4096
     *  pairs, so its bytes grow with the clouds it was sized for and give that bound back. */
    nk_gromov_pair_points_simt_k = 131072,

    /** Doubles of a flip's or start's record: its least cost or loss, then its rotation's 9. */
    nk_shapes_record_simt_k = 10,

    /** Offset of a slot's 8 flip records, after its counters of flips and of starts done. */
    nk_shapes_slot_records_simt_k = 8,

    /** Offset of a slot's 3 start records. */
    nk_shapes_slot_starts_simt_k = 8 + 8 * nk_shapes_record_simt_k * 8,

    /** Offset of a Gromov-Wasserstein slot's flip plans. */
    nk_shapes_slot_plans_simt_k = nk_shapes_slot_starts_simt_k + 3 * nk_shapes_record_simt_k * 8,

    /** Most classes of cloud sizes a Wasserstein-Procrustes chunk sorts its pairs into, up to
     *  98,304 points. */
    nk_shapes_classes_simt_k = 24,

    /** Bytes the workspace spends on teams' states in global memory, for clouds past one block. */
    nk_shapes_team_budget_simt_k = 256 << 20,

    /** Most teams' states the workspace keeps, enough for every resident block. */
    nk_shapes_teams_simt_k = 1024,
};

/** One transport launch: the packs, the outputs, the pair slots of the workspace, a slot's layout,
 *  and the pairs it walks, from @c pair_begin on. Gromov-Wasserstein slots add each flip's best
 *  plan at @c plans_offset , then the dense state of each start, @c gromov_stride bytes apart from
 *  @c gromov_offset on. A Wasserstein-Procrustes launch solves the @c class_count pairs listed at
 *  @c class_slots , whose larger clouds hold at most @c class_ceiling points, which sizes its
 *  state, and the last one records those above @c class_limit as unsolvable. Without a list, a
 *  launch takes every pair of its chunk. With @c team_states , teams of blocks keep their state in
 *  global memory, @c team_stride bytes apart, at most @c teams of them. Without, one-warp blocks
 *  take the @c items items from the @c queue word, the classes up to @c class_count largest first,
 *  each block keeping its state at @c warp_scratch , @c warp_stride bytes per block, or in shared
 *  memory for a zero stride. */
typedef struct {
    void const *const *a_packed;
    void const *const *b_packed;
    void *results;
    nk_f32_t *rotations;
    nk_size_t rows, columns, results_stride;
    nk_size_t pair_begin, pairs;
    unsigned char *slots;
    nk_size_t slot_stride, plans_offset, gromov_offset, gromov_stride;
    nk_u32_t *class_counts;
    nk_u32_t const *class_count, *class_slots;
    nk_u32_t class_ceiling, class_limit;
    int gromov;
    unsigned char *team_states;
    nk_size_t team_stride, teams;
    unsigned char *warp_scratch;
    nk_size_t warp_stride, items;
    nk_u32_t *queue;
} nk_shapes_transport_schedule_simt_t;

/** The blocks solving one item at a time, from @c first on, @c count teams apart: one block over
 *  shared memory, or @c blocks blocks over the state at @c region , this one of @c rank . */
typedef struct {
    nk_size_t first, count;
    unsigned blocks, rank;
    unsigned char *region;
} nk_shapes_team_simt_t;

/** Bytes of a Wasserstein-Procrustes pair slot: two counters and 8 flip records. */
NUMKONG_INLINE nk_size_t nk_shapes_slot_bytes_simt_(void) { return nk_shapes_slot_starts_simt_k; }

/** Bytes of a team's meeting place and state in global memory for clouds of up to @p largest
 *  points of @p point_bytes per coordinate. */
NUMKONG_INLINE nk_size_t nk_shapes_team_stride_simt_(nk_size_t largest, nk_size_t point_bytes) {
    return nk_size_round_up_to_multiple_(
        nk_shapes_meeting_bytes_simt_k + nk_shapes_state_bytes_simt_(largest, largest, point_bytes), 256);
}

/** Teams' states a workspace keeps for clouds of up to @p largest points. */
NUMKONG_INLINE nk_size_t nk_shapes_teams_simt_(nk_size_t largest, nk_size_t point_bytes) {
    nk_size_t const teams = (nk_size_t)nk_shapes_team_budget_simt_k / nk_shapes_team_stride_simt_(largest, point_bytes);
    return teams < 1 ? 1 : teams > nk_shapes_teams_simt_k ? nk_shapes_teams_simt_k : teams;
}

/** Bytes of a Wasserstein-Procrustes workspace of @p slots pair slots for clouds of up to
 *  @p largest points: the class counts, the queue word and a spare that keeps the slots 8-byte
 *  aligned, a list of slots per class, the slots, then the teams' states, which one-warp blocks
 *  reuse as their warp slots. The teams take the whole budget their count is cut to, so the bytes
 *  never shrink for a larger cloud and the largest cloud a workspace holds bisects. */
NUMKONG_INLINE nk_size_t nk_shapes_workspace_bytes_simt_(nk_size_t slots, nk_size_t largest, nk_size_t point_bytes) {
    nk_size_t const team_stride = nk_shapes_team_stride_simt_(largest, point_bytes);
    nk_size_t const all_teams = team_stride * nk_shapes_teams_simt_k;
    nk_size_t const team_bytes = all_teams < (nk_size_t)nk_shapes_team_budget_simt_k ? all_teams
                                                                                     : nk_shapes_team_budget_simt_k;
    return (nk_shapes_classes_simt_k * (1 + slots) + 2) * sizeof(nk_u32_t) + slots * nk_shapes_slot_bytes_simt_() +
           (team_bytes > team_stride ? team_bytes : team_stride);
}

/** The largest cloud of class @p class_index : 32, 48, 64, 96, 128 and on, two per doubling. */
NUMKONG_CONSTEXPR nk_u32_t nk_shapes_class_ceiling_simt_(nk_u32_t class_index) {
    return (32u << (class_index / 2)) + ((class_index & 1u) ? (16u << (class_index / 2)) : 0u);
}

/** Offset of a Gromov-Wasserstein slot's dense state, after the 8 flips' plans of up to
 *  2 × @p largest arcs each. */
NUMKONG_INLINE nk_size_t nk_gromov_dense_offset_simt_(nk_size_t largest) {
    return nk_size_round_up_to_multiple_(nk_shapes_slot_plans_simt_k + 8 * 3 * 2 * largest * sizeof(nk_u32_t), 128);
}

/** Bytes of a Gromov-Wasserstein pair slot for clouds of up to @p largest points: the records, the
 *  plans, and the 3 starts' dense state. */
NUMKONG_INLINE nk_size_t nk_gromov_slot_bytes_simt_(nk_size_t largest) {
    return nk_gromov_dense_offset_simt_(largest) + 3 * nk_shapes_gromov_bytes_simt_(largest);
}

/** Pair slots of a Gromov-Wasserstein workspace for clouds of up to @p largest points. */
NUMKONG_INLINE nk_size_t nk_gromov_slots_simt_(nk_size_t largest) {
    nk_size_t const slots = nk_gromov_pair_points_simt_k / (largest ? largest : 1);
    return slots < 16 ? 16 : slots > 4096 ? 4096 : slots;
}

/** Bytes of a Gromov-Wasserstein workspace for clouds of up to @p largest points of @p point_bytes
 *  per coordinate: the slots, then the teams, which one-warp blocks reuse as their warp slots, and
 *  last the queue word those blocks take their items from. */
NUMKONG_INLINE nk_size_t nk_gromov_workspace_bytes_simt_(nk_size_t largest, nk_size_t point_bytes) {
    return nk_size_round_up_to_multiple_(nk_gromov_slots_simt_(largest) * nk_gromov_slot_bytes_simt_(largest), 256) +
           nk_shapes_teams_simt_(largest, point_bytes) * nk_shapes_team_stride_simt_(largest, point_bytes) +
           sizeof(nk_u32_t);
}

/** Whether the column pack of an f32 pair goes first in the canonical order of
 *  @c nk_shapes_column_first_f32_serial_ : by points, spreads, radius and then bytes. */
NUMKONG_DEVICE int nk_shapes_column_first_f32_simt_(void const *row_packed, void const *column_packed) {
    nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)row_packed;
    nk_shapes_packed_header_f64_t const *column_header = (nk_shapes_packed_header_f64_t const *)column_packed;
    if (row_header->points != column_header->points) return column_header->points < row_header->points;
    for (int axis = 0; axis != 3; ++axis)
        if (row_header->spreads[axis] != column_header->spreads[axis])
            return column_header->spreads[axis] < row_header->spreads[axis];
    if (row_header->max_radius != column_header->max_radius) return column_header->max_radius < row_header->max_radius;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f64_t),
                                                                 nk_shapes_alignment_k);
    nk_size_t const axis_bytes = nk_size_round_up_to_multiple_(row_header->points * sizeof(nk_f32_t),
                                                               nk_shapes_alignment_k);
    nk_size_t const points_bytes = row_header->points * sizeof(nk_f32_t);
    nk_u8_t const *row_bytes = (nk_u8_t const *)row_packed + header_bytes;
    nk_u8_t const *column_bytes = (nk_u8_t const *)column_packed + header_bytes;
    for (nk_size_t axis_offset = 0; axis_offset != 3 * axis_bytes; axis_offset += axis_bytes)
        for (nk_size_t byte_index = axis_offset; byte_index != axis_offset + points_bytes; ++byte_index)
            if (row_bytes[byte_index] != column_bytes[byte_index])
                return column_bytes[byte_index] < row_bytes[byte_index];
    return column_header->scale < row_header->scale;
}

NUMKONG_DEVICE int nk_shapes_column_first_f16_simt_(void const *row_packed, void const *column_packed) {
    nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_packed;
    nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_packed;
    if (row_header->points != column_header->points) return column_header->points < row_header->points;
    for (int axis = 0; axis != 3; ++axis)
        if (row_header->spreads[axis] != column_header->spreads[axis])
            return column_header->spreads[axis] < row_header->spreads[axis];
    if (row_header->max_radius != column_header->max_radius) return column_header->max_radius < row_header->max_radius;
    nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_f32_t),
                                                                 nk_shapes_alignment_k);
    nk_size_t const axis_bytes = nk_size_round_up_to_multiple_(row_header->points * sizeof(nk_f16_t),
                                                               nk_shapes_alignment_k);
    nk_size_t const points_bytes = row_header->points * sizeof(nk_f16_t);
    nk_u8_t const *row_bytes = (nk_u8_t const *)row_packed + header_bytes;
    nk_u8_t const *column_bytes = (nk_u8_t const *)column_packed + header_bytes;
    for (nk_size_t axis_offset = 0; axis_offset != 3 * axis_bytes; axis_offset += axis_bytes)
        for (nk_size_t byte_index = axis_offset; byte_index != axis_offset + points_bytes; ++byte_index)
            if (row_bytes[byte_index] != column_bytes[byte_index])
                return column_bytes[byte_index] < row_bytes[byte_index];
    return column_header->scale < row_header->scale;
}

/** The rotation 𝑄ₐᵀ × inner × 𝑄ᵦ of @c nk_shapes_rotation_f64_serial_ , taking the column cloud
 *  onto the row cloud. */
NUMKONG_DEVICE void nk_shapes_rotation_f64_simt_(nk_f64_t const *row_frame, nk_f64_t const *inner,
                                                 nk_f64_t const *column_frame, nk_f64_t *rotation) {
    nk_f64_t row_axes[9], column_axes[9], inner_column[9];
    nk_quaternion_to_mat3x3_f64_simt_(row_frame, row_axes);
    nk_quaternion_to_mat3x3_f64_simt_(column_frame, column_axes);
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            inner_column[row * 3 + column] = inner[row * 3] * column_axes[column] +
                                             inner[row * 3 + 1] * column_axes[3 + column] +
                                             inner[row * 3 + 2] * column_axes[6 + column];
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            rotation[row * 3 + column] = row_axes[row] * inner_column[column] +
                                         row_axes[3 + row] * inner_column[3 + column] +
                                         row_axes[6 + row] * inner_column[6 + column];
}

NUMKONG_DEVICE void nk_shapes_rotation_f32_simt_(nk_f32_t const *row_frame, nk_f32_t const *inner,
                                                 nk_f32_t const *column_frame, nk_f32_t *rotation) {
    nk_f32_t row_axes[9], column_axes[9], inner_column[9];
    nk_quaternion_to_mat3x3_f32_simt_(row_frame, row_axes);
    nk_quaternion_to_mat3x3_f32_simt_(column_frame, column_axes);
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            inner_column[row * 3 + column] = inner[row * 3] * column_axes[column] +
                                             inner[row * 3 + 1] * column_axes[3 + column] +
                                             inner[row * 3 + 2] * column_axes[6 + column];
    for (int row = 0; row != 3; ++row)
        for (int column = 0; column != 3; ++column)
            rotation[row * 3 + column] = row_axes[row] * inner_column[column] +
                                         row_axes[3 + row] * inner_column[3 + column] +
                                         row_axes[6 + row] * inner_column[6 + column];
}

/** Whether a pair with @p rows and @p columns points is above the launch's largest cloud. */
NUMKONG_DEVICE int nk_shapes_pair_oversize_simt_(nk_shapes_transport_schedule_simt_t const *schedule, nk_u32_t rows,
                                                 nk_u32_t columns) {
    return (rows > columns ? rows : columns) > schedule->class_ceiling;
}

/** This block's team for a launch of @p items items: itself alone without team states, else as
 *  many blocks per item as the grid spares, up to 16, which every block derives alike. Tells
 *  whether the block has a team, as the grid's last blocks may not fill one. */
NUMKONG_DEVICE int nk_shapes_find_team_simt_(nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t items,
                                             nk_shapes_team_simt_t *team) {
    team->first = blockIdx.x, team->count = gridDim.x, team->blocks = 1, team->rank = 0;
    team->region = NUMKONG_NULL;
    if (!schedule->team_states) return 1;
    nk_size_t const spare = gridDim.x / (items ? items : 1);
    team->blocks = spare >= nk_shapes_team_blocks_simt_k ? nk_shapes_team_blocks_simt_k : spare ? (unsigned)spare : 1;
    team->count = gridDim.x / team->blocks;
    team->count = team->count < schedule->teams ? team->count : schedule->teams;
    team->first = blockIdx.x / team->blocks, team->rank = blockIdx.x % team->blocks;
    team->region = schedule->team_states + team->first * schedule->team_stride;
    return team->first < team->count;
}

/** Carves a team's network over the pair's own clouds, as the warp entries carve theirs, the
 *  block's scratch at @p shared and the state at @p state , and joins the team's blocks. */
NUMKONG_DEVICE void nk_shapes_team_carve_simt_(nk_shapes_team_simt_t const *team, void *shared, void *state,
                                               nk_u32_t rows, nk_u32_t columns, nk_size_t point_bytes,
                                               nk_shapes_network_simt_t *network) {
    nk_shapes_network_carve_simt_(shared, state, rows, columns, rows, columns, point_bytes, network);
    if (team->blocks != 1) nk_shapes_network_join_simt_(network, team->region, team->blocks, team->rank);
}

/** Lists each pair of the chunk under the class of its larger cloud, the last class taking every
 *  cloud above @c class_limit . */
NUMKONG_DEVICE void nk_shapes_classify_simt_(nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t slot_index,
                                             nk_u32_t largest) {
    nk_u32_t class_index = 0;
    while (nk_shapes_class_ceiling_simt_(class_index) < largest &&
           nk_shapes_class_ceiling_simt_(class_index) < schedule->class_limit &&
           class_index + 1 != nk_shapes_classes_simt_k)
        ++class_index;
    nk_u32_t const position = atomicAdd(&schedule->class_counts[class_index], 1u);
    // The classifying launch fills the lists every solving launch then reads through `class_slots`.
    nk_u32_t *const lists = (nk_u32_t *)schedule->class_slots;
    lists[class_index * schedule->pairs + position] = (nk_u32_t)slot_index;
}

/** The slot of a queue launch's @p position th pair, walking the class lists from @c class_count
 *  down so the largest clouds start first, or every pair of the chunk in turn without lists. Past
 *  the last pair, @c pairs . */
NUMKONG_DEVICE nk_size_t nk_shapes_item_slot_simt_(nk_shapes_transport_schedule_simt_t const *schedule,
                                                   nk_size_t position) {
    if (!schedule->class_slots) return position < schedule->pairs ? position : schedule->pairs;
    for (nk_size_t class_index = (nk_size_t)(schedule->class_count - schedule->class_counts) + 1; class_index--;) {
        nk_size_t const count = schedule->class_counts[class_index];
        if (position < count) return schedule->class_slots[class_index * schedule->pairs + position];
        position -= count;
    }
    return schedule->pairs;
}

#pragma endregion Transport Schedules

#pragma region Transport Walks

/** Picks a pair's best flip in the serial order from its 8 records, and writes its distance and
 *  rotation. Runs on one thread of the last block of the pair. */
NUMKONG_DEVICE void nk_wassersteinprocrustes_finish_f32_simt_(nk_shapes_transport_schedule_simt_t const *schedule,
                                                              nk_size_t pair, nk_f64_t const volatile *records) {
    nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;
    void const *a = schedule->a_packed[row], *b = schedule->b_packed[column];
    int const swapped = nk_shapes_column_first_f32_simt_(a, b);
    nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)(swapped ? b : a);
    nk_shapes_packed_header_f64_t const *column_header = (nk_shapes_packed_header_f64_t const *)(swapped ? a : b);
    int best_flip = 0;
    for (int flip = 1; flip != 8; ++flip)
        if (records[flip * nk_shapes_record_simt_k] < records[best_flip * nk_shapes_record_simt_k]) best_flip = flip;
    nk_f64_t const best = records[best_flip * nk_shapes_record_simt_k];
    nk_f64_t *results_row = (nk_f64_t *)((char *)schedule->results + row * schedule->results_stride);
    int const empty = !row_header->points || !column_header->points;
    // A pair over the launch's largest cloud records NaN, which the root would turn into zero
    int const finite = nk_shapes_packs_finite_f32_simt_(a, b);
    results_row[column] = !finite ? nk_f64_nan_()
                          : empty || !nk_shapes_finite_f64_simt_(best)
                              ? best
                              : nk_shapes_unit_f32_simt_(column_header) * nk_sqrt_f64_simt_(best);
    if (!schedule->rotations) return;
    nk_f64_t inner[9], pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int cell = 0; cell != 9; ++cell) inner[cell] = records[best_flip * nk_shapes_record_simt_k + 1 + cell];
    if (!empty) nk_shapes_rotation_f64_simt_(row_header->frame, inner, column_header->frame, pair_rotation);
    nk_f32_t *output = schedule->rotations + pair * 9;
    for (int cell = 0; cell != 9; ++cell)
        output[cell] = finite ? (nk_f32_t)pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_();
}

NUMKONG_DEVICE void nk_wassersteinprocrustes_finish_f16_simt_(nk_shapes_transport_schedule_simt_t const *schedule,
                                                              nk_size_t pair, nk_f32_t const volatile *records) {
    nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;
    void const *a = schedule->a_packed[row], *b = schedule->b_packed[column];
    int const swapped = nk_shapes_column_first_f16_simt_(a, b);
    nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)(swapped ? b : a);
    nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)(swapped ? a : b);
    int best_flip = 0;
    for (int flip = 1; flip != 8; ++flip)
        if (records[flip * nk_shapes_record_simt_k] < records[best_flip * nk_shapes_record_simt_k]) best_flip = flip;
    nk_f32_t const best = records[best_flip * nk_shapes_record_simt_k];
    nk_f32_t *results_row = (nk_f32_t *)((char *)schedule->results + row * schedule->results_stride);
    int const empty = !row_header->points || !column_header->points;
    int const finite = nk_shapes_packs_finite_f16_simt_(a, b);
    results_row[column] = !finite ? nk_f32_nan_()
                          : empty || !nk_shapes_finite_f32_simt_(best)
                              ? best
                              : nk_shapes_unit_f16_simt_(column_header) * nk_sqrt_f32_simt_(best);
    if (!schedule->rotations) return;
    nk_f32_t inner[9], pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int cell = 0; cell != 9; ++cell) inner[cell] = records[best_flip * nk_shapes_record_simt_k + 1 + cell];
    if (!empty) nk_shapes_rotation_f32_simt_(row_header->frame, inner, column_header->frame, pair_rotation);
    nk_f32_t *output = schedule->rotations + pair * 9;
    for (int cell = 0; cell != 9; ++cell)
        output[cell] = finite ? pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_();
}

/** Stores the record of the @p index th of a slot's @p count flips or starts of an f32 pair at
 *  @p offset , and tells whether it was the last of them to arrive, which then resets the slot's
 *  @p counter . */
NUMKONG_DEVICE void nk_shapes_record_f32_simt_(unsigned char *slot, nk_size_t offset, nk_u32_t *counter, int index,
                                               unsigned count, nk_f64_t cost, nk_f64_t const *rotation, int *last) {
    if (threadIdx.x == 0) {
        nk_f64_t *record = (nk_f64_t *)(slot + offset) + index * nk_shapes_record_simt_k;
        record[0] = cost;
        for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];
        __threadfence();
        *last = atomicAdd(counter, 1u) == count - 1;
        if (*last) __threadfence(), *counter = 0;
    }
    __syncthreads();
}

/** The same for an f16 pair, whose records hold F32 in the first half of each slot. */
NUMKONG_DEVICE void nk_shapes_record_f16_simt_(unsigned char *slot, nk_size_t offset, nk_u32_t *counter, int index,
                                               unsigned count, nk_f32_t cost, nk_f32_t const *rotation, int *last) {
    if (threadIdx.x == 0) {
        nk_f32_t *record = (nk_f32_t *)(slot + offset) + index * nk_shapes_record_simt_k;
        record[0] = cost;
        for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];
        __threadfence();
        *last = atomicAdd(counter, 1u) == count - 1;
        if (*last) __threadfence(), *counter = 0;
    }
    __syncthreads();
}

/** The largest cloud a Wasserstein-Procrustes workspace of @p workspace_bytes holds with every pair
 *  slot, as the size queries lay it out, bisected over their bytes, which grow with the cloud. */
NUMKONG_INLINE nk_size_t nk_shapes_workspace_bound_simt_(nk_size_t workspace_bytes, nk_size_t point_bytes) {
    nk_size_t low = 0, high = (nk_size_t)nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1) + 1;
    while (low + 1 < high) {
        nk_size_t const middle = (low + high) / 2;
        if (nk_shapes_workspace_bytes_simt_(nk_shapes_pair_slots_simt_k, middle, point_bytes) <= workspace_bytes)
            low = middle;
        else high = middle;
    }
    return low;
}

/** The flip whose plan starts @p start of an f32 pair, the best proper flip for 0 and mirrored for
 *  1, the first of equal ones as the serial solver keeps it, and the first of its kind when no cost
 *  is below infinity. */
NUMKONG_DEVICE int nk_gromov_start_flip_f32_simt_(nk_f64_t const *records, int start) {
    int best = start;
    nk_f64_t best_cost = NUMKONG_F64_INF;
    for (int flip = 0; flip != 8; ++flip) {
        int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;
        if (mirrored != start || !(records[flip * nk_shapes_record_simt_k] < best_cost)) continue;
        best = flip, best_cost = records[flip * nk_shapes_record_simt_k];
    }
    return best;
}

NUMKONG_DEVICE int nk_gromov_start_flip_f16_simt_(nk_f32_t const *records, int start) {
    int best = start;
    nk_f32_t best_cost = NUMKONG_F32_INF;
    for (int flip = 0; flip != 8; ++flip) {
        int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;
        if (mirrored != start || !(records[flip * nk_shapes_record_simt_k] < best_cost)) continue;
        best = flip, best_cost = records[flip * nk_shapes_record_simt_k];
    }
    return best;
}

/** Picks a pair's best start in the serial order from its 3 records, and writes its distance and
 *  rotation. Runs on one thread of the last block of the pair. */
NUMKONG_DEVICE void nk_gromovwassersteins_finish_f32_simt_(nk_shapes_transport_schedule_simt_t const *schedule,
                                                           nk_size_t pair, nk_f64_t const volatile *records) {
    nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;
    void const *a = schedule->a_packed[row], *b = schedule->b_packed[column];
    int const swapped = nk_shapes_column_first_f32_simt_(a, b);
    nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)(swapped ? b : a);
    nk_shapes_packed_header_f64_t const *column_header = (nk_shapes_packed_header_f64_t const *)(swapped ? a : b);
    nk_f64_t *results_row = (nk_f64_t *)((char *)schedule->results + row * schedule->results_stride);
    nk_f64_t inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int const finite = nk_shapes_packs_finite_f32_simt_(a, b);
    if (!finite) results_row[column] = nk_f64_nan_();
    // A pair over the launch's largest cloud records NaN, which no start's loss would replace
    else if (!row_header->points || !column_header->points || nk_f64_is_nan_simt_(records[0]))
        results_row[column] = records[0];
    else {
        nk_f64_t best = NUMKONG_F64_INF;
        for (int start = 0; start != 3; ++start) {
            if (!(records[start * nk_shapes_record_simt_k] < best)) continue;
            best = records[start * nk_shapes_record_simt_k];
            for (int cell = 0; cell != 9; ++cell) inner[cell] = records[start * nk_shapes_record_simt_k + 1 + cell];
        }
        results_row[column] = nk_shapes_unit_f32_simt_(column_header) * nk_sqrt_f64_simt_(best) / 2;
        nk_shapes_rotation_f64_simt_(row_header->frame, inner, column_header->frame, pair_rotation);
    }
    if (!schedule->rotations) return;
    nk_f32_t *output = schedule->rotations + pair * 9;
    for (int cell = 0; cell != 9; ++cell)
        output[cell] = finite ? (nk_f32_t)pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_();
}

NUMKONG_DEVICE void nk_gromovwassersteins_finish_f16_simt_(nk_shapes_transport_schedule_simt_t const *schedule,
                                                           nk_size_t pair, nk_f32_t const volatile *records) {
    nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;
    void const *a = schedule->a_packed[row], *b = schedule->b_packed[column];
    int const swapped = nk_shapes_column_first_f16_simt_(a, b);
    nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)(swapped ? b : a);
    nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)(swapped ? a : b);
    nk_f32_t *results_row = (nk_f32_t *)((char *)schedule->results + row * schedule->results_stride);
    nk_f32_t inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int const finite = nk_shapes_packs_finite_f16_simt_(a, b);
    if (!finite) results_row[column] = nk_f32_nan_();
    else if (!row_header->points || !column_header->points || (__float_as_uint(records[0]) & 0x7FFFFFFFu) > 0x7F800000u)
        results_row[column] = records[0];
    else {
        nk_f32_t best = NUMKONG_F32_INF;
        for (int start = 0; start != 3; ++start) {
            if (!(records[start * nk_shapes_record_simt_k] < best)) continue;
            best = records[start * nk_shapes_record_simt_k];
            for (int cell = 0; cell != 9; ++cell) inner[cell] = records[start * nk_shapes_record_simt_k + 1 + cell];
        }
        results_row[column] = nk_shapes_unit_f16_simt_(column_header) * nk_sqrt_f32_simt_(best) / 2;
        nk_shapes_rotation_f32_simt_(row_header->frame, inner, column_header->frame, pair_rotation);
    }
    if (!schedule->rotations) return;
    nk_f32_t *output = schedule->rotations + pair * 9;
    for (int cell = 0; cell != 9; ++cell)
        output[cell] = finite ? pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_();
}

/** The largest cloud a Gromov-Wasserstein workspace of @p workspace_bytes holds, as the size
 *  queries lay it out. */
NUMKONG_INLINE nk_size_t nk_gromov_workspace_bound_simt_(nk_size_t workspace_bytes, nk_size_t point_bytes) {
    nk_size_t largest = nk_shapes_class_ceiling_simt_(nk_shapes_classes_simt_k - 1);
    while (largest && nk_gromov_workspace_bytes_simt_(largest, point_bytes) > workspace_bytes) --largest;
    return largest;
}

#pragma endregion Transport Walks

#pragma region Warp Transport

/** Bytes of scratch a warp takes for Wasserstein-Procrustes between two packs of @p input_type
 *  points, @p points at most in either: its transport network and the two point arrays. */
NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(nk_size_t points) {
    return nk_size_round_up_to_multiple_(nk_shapes_state_bytes_simt_(points, points, sizeof(nk_f32_t)),
                                         sizeof(nk_i64_t));
}

NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(nk_size_t points) {
    return nk_size_round_up_to_multiple_(nk_shapes_state_bytes_simt_(points, points, sizeof(nk_f64_t)),
                                         sizeof(nk_f64_t));
}

/** Bytes of scratch a warp takes for Gromov-Wasserstein between two packs of up to @p points
 *  points: the Wasserstein-Procrustes state, the best proper and mirrored plans and the plan of the
 *  flip in flight, then one start's dense matrices. */
NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(nk_size_t points) {
    return nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(points) +
           nk_size_round_up_to_multiple_(3 * 3 * 2 * points * sizeof(nk_u32_t), sizeof(nk_i64_t)) +
           nk_shapes_gromov_bytes_simt_(points);
}

NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(nk_size_t points) {
    return nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(points) +
           nk_size_round_up_to_multiple_(3 * 3 * 2 * points * sizeof(nk_u32_t), sizeof(nk_f64_t)) +
           nk_shapes_gromov_bytes_simt_(points);
}

/** Bytes of the records the warps of a block share when the Wasserstein-Procrustes walker entry
 *  runs on several of them: a cost and rotation per flip of an F16 pair. */
NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_records_bytes_f16_simt_(void) {
    return 8 * nk_shapes_record_simt_k * sizeof(nk_f32_t);
}

NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_records_bytes_f32_simt_(void) {
    return 8 * nk_shapes_record_simt_k * sizeof(nk_f64_t);
}

/** Bytes of the records the warps of a block share for the Gromov-Wasserstein walker entry: the 8
 *  flips', then a loss and fit per start of an F16 pair. */
NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_records_bytes_f16_simt_(void) {
    return (8 + 3) * nk_shapes_record_simt_k * sizeof(nk_f32_t);
}

NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_records_bytes_f32_simt_(void) {
    return (8 + 3) * nk_shapes_record_simt_k * sizeof(nk_f64_t);
}

#pragma endregion Warp Transport

#pragma region Chamfer and Hausdorff Schedules

enum {

    /** Threads of a Chamfer or Hausdorff block: one team of the warp bodies, a pair per block. */
    nk_shapes_lanes_simt_k = 32,

    /** Threads of a block scoring one transport pair on the walker entry, a warp per flip. */
    nk_shapes_pair_threads_simt_k = 8 * nk_shapes_lanes_simt_k,
};

/** One Chamfer, Hausdorff or RMSD launch: the packs, the outputs in the kind's dtype, and the limit
 *  in F32, rounded up from an F64 one so every distance within the caller's limit stays exact. */
typedef struct {
    void const *const *a_packed;
    void const *const *b_packed;
    void *results;
    nk_f32_t *rotations;
    nk_size_t rows, columns, results_stride;
    nk_f32_t limit;
} nk_shapes_schedule_simt_t;

NUMKONG_INLINE nk_shapes_schedule_simt_t nk_shapes_schedule_simt_(void const *const *a_packed, nk_size_t rows,
                                                                  void const *const *b_packed, nk_size_t columns,
                                                                  void *results, nk_size_t results_stride,
                                                                  nk_f32_t *rotations, nk_f32_t limit) {
    nk_shapes_schedule_simt_t schedule;
    schedule.a_packed = a_packed, schedule.b_packed = b_packed, schedule.results = results;
    schedule.rotations = rotations, schedule.rows = rows, schedule.columns = columns;
    schedule.results_stride = results_stride, schedule.limit = limit;
    return schedule;
}

/** The F32 limit of a launch over f32 packs, the least F32 at or above the caller's @p limit . */
NUMKONG_INLINE nk_f32_t nk_shapes_limit_f64_to_f32_simt_(nk_f64_t limit) {
    nk_fui32_t bits;
    bits.f = (nk_f32_t)limit;
    if (!(bits.f < limit)) return bits.f;
    bits.u = bits.f < 0 ? bits.u - 1 : bits.u + 1;
    return bits.f;
}

NUMKONG_DEVICE nk_f64_t nk_shapes_least_flip_f64_simt_(nk_f64_t const *flip_distances) {
    nk_f64_t least = flip_distances[0];
    for (int flip = 1; flip != 8; ++flip) least = flip_distances[flip] < least ? flip_distances[flip] : least;
    return least;
}

NUMKONG_DEVICE nk_f32_t nk_shapes_least_flip_f32_simt_(nk_f32_t const *flip_distances) {
    nk_f32_t least = flip_distances[0];
    for (int flip = 1; flip != 8; ++flip) least = flip_distances[flip] < least ? flip_distances[flip] : least;
    return least;
}

/** Writes a pair's best flip and, when asked, its rotation, or the identity for an empty cloud, as
 *  @c nk_shapes_best_flip_f64_serial_ does. Runs on one thread of the pair's team. */
NUMKONG_DEVICE void nk_shapes_write_best_flip_f64_simt_(nk_shapes_schedule_simt_t const *schedule, nk_size_t row,
                                                        nk_size_t column, nk_f64_t const *flip_distances) {
    int best_flip = 0;
    for (int flip = 1; flip != 8; ++flip)
        if (flip_distances[flip] < flip_distances[best_flip]) best_flip = flip;
    // A non-finite coordinate propagates as NaN, whatever its passes found
    int const finite = nk_shapes_packs_finite_f32_simt_(schedule->a_packed[row], schedule->b_packed[column]);
    ((nk_f64_t *)((nk_byte_t *)schedule->results + row * schedule->results_stride))[column] =
        finite ? flip_distances[best_flip] : nk_f64_nan_();
    if (!schedule->rotations) return;
    nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)schedule->a_packed[row];
    nk_shapes_packed_header_f64_t const *column_header =
        (nk_shapes_packed_header_f64_t const *)schedule->b_packed[column];
    nk_f64_t flip_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (row_header->points && column_header->points) {
        flip_rotation[0] = (best_flip & 1) ? -1 : 1, flip_rotation[4] = (best_flip & 2) ? -1 : 1;
        flip_rotation[8] = (best_flip & 4) ? -1 : 1;
        nk_shapes_rotation_f64_simt_(row_header->frame, flip_rotation, column_header->frame, pair_rotation);
    }
    nk_f32_t *output = schedule->rotations + (row * schedule->columns + column) * 9;
    for (int cell = 0; cell != 9; ++cell) output[cell] = finite ? (nk_f32_t)pair_rotation[cell] : nk_f32_nan_();
}

NUMKONG_DEVICE void nk_shapes_write_best_flip_f32_simt_(nk_shapes_schedule_simt_t const *schedule, nk_size_t row,
                                                        nk_size_t column, nk_f32_t const *flip_distances) {
    int best_flip = 0;
    for (int flip = 1; flip != 8; ++flip)
        if (flip_distances[flip] < flip_distances[best_flip]) best_flip = flip;
    // A non-finite coordinate propagates as NaN, whatever its passes found
    int const finite = nk_shapes_packs_finite_f16_simt_(schedule->a_packed[row], schedule->b_packed[column]);
    ((nk_f32_t *)((nk_byte_t *)schedule->results + row * schedule->results_stride))[column] =
        finite ? flip_distances[best_flip] : nk_f32_nan_();
    if (!schedule->rotations) return;
    nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)schedule->a_packed[row];
    nk_shapes_packed_header_f32_t const *column_header =
        (nk_shapes_packed_header_f32_t const *)schedule->b_packed[column];
    nk_f32_t flip_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (row_header->points && column_header->points) {
        flip_rotation[0] = (best_flip & 1) ? -1 : 1, flip_rotation[4] = (best_flip & 2) ? -1 : 1;
        flip_rotation[8] = (best_flip & 4) ? -1 : 1;
        nk_shapes_rotation_f32_simt_(row_header->frame, flip_rotation, column_header->frame, pair_rotation);
    }
    nk_f32_t *output = schedule->rotations + (row * schedule->columns + column) * 9;
    for (int cell = 0; cell != 9; ++cell) output[cell] = finite ? pair_rotation[cell] : nk_f32_nan_();
}

#pragma endregion Chamfer and Hausdorff Schedules

#pragma region RMSD

enum {

    /** Threads of an RMSD block, each scoring its own pairs a grid stride apart. */
    nk_rmsds_threads_simt_k = 128,
};

/** Σ‖aᵢ − R × bᵢ‖² at the best rotation, folded into Ga + Gb − 2λ and clamped at zero, as
 *  @c nk_rmsds_folded_f32_serial_ computes it from the row-major M = Σ aᵢ × bᵢᵀ. */
NUMKONG_DEVICE nk_f32_t nk_rmsds_folded_f32_simt_(nk_f32_t const *cross_covariance, nk_f32_t norms_squared) {
    nk_f32_t const upper = norms_squared / 2;
    if (!(upper > 0)) return 0;
    nk_f32_t const inverse = 1 / upper;
    nk_f32_t const xx = cross_covariance[0] * inverse, xy = cross_covariance[1] * inverse;
    nk_f32_t const xz = cross_covariance[2] * inverse, yx = cross_covariance[3] * inverse;
    nk_f32_t const yy = cross_covariance[4] * inverse, yz = cross_covariance[5] * inverse;
    nk_f32_t const zx = cross_covariance[6] * inverse, zy = cross_covariance[7] * inverse;
    nk_f32_t const zz = cross_covariance[8] * inverse;
    nk_f32_t const xx2 = xx * xx, yy2 = yy * yy, zz2 = zz * zz, xy2 = xy * xy, yz2 = yz * yz;
    nk_f32_t const xz2 = xz * xz, yx2 = yx * yx, zy2 = zy * zy, zx2 = zx * zx;
    nk_f32_t const xz_plus_zx = xz + zx, yz_plus_zy = yz + zy, xy_plus_yx = xy + yx;
    nk_f32_t const yz_minus_zy = yz - zy, xz_minus_zx = xz - zx, xy_minus_yx = xy - yx;
    nk_f32_t const xx_plus_yy = xx + yy, xx_minus_yy = xx - yy;
    nk_f32_t const off_diagonal = xy2 + xz2 - yx2 - zx2;
    nk_f32_t const quadratic = -2 * (xx2 + yy2 + zz2 + xy2 + yx2 + xz2 + zx2 + yz2 + zy2);
    nk_f32_t const linear = 8 *
                            (xx * yz * zy + yy * zx * xz + zz * xy * yx - xx * yy * zz - yz * zx * xy - zy * yx * xz);
    nk_f32_t const twice_minor = 2 * (yz * zy - yy * zz);
    nk_f32_t const squares = yy2 + zz2 - xx2 + yz2 + zy2;
    nk_f32_t const constant = off_diagonal * off_diagonal + (squares + twice_minor) * (squares - twice_minor) +
                              (-xz_plus_zx * yz_minus_zy + xy_minus_yx * (xx_minus_yy - zz)) *
                                  (-xz_minus_zx * yz_plus_zy + xy_minus_yx * (xx_minus_yy + zz)) +
                              (-xz_plus_zx * yz_plus_zy - xy_plus_yx * (xx_plus_yy - zz)) *
                                  (-xz_minus_zx * yz_minus_zy - xy_plus_yx * (xx_plus_yy + zz)) +
                              (xy_plus_yx * yz_plus_zy + xz_plus_zx * (xx_minus_yy + zz)) *
                                  (-xy_minus_yx * yz_minus_zy + xz_plus_zx * (xx_plus_yy + zz)) +
                              (xy_plus_yx * yz_minus_zy + xz_minus_zx * (xx_minus_yy - zz)) *
                                  (-xy_minus_yx * yz_plus_zy + xz_minus_zx * (xx_plus_yy - zz));
    nk_f32_t const k00 = xx + yy + zz, k01 = yz_minus_zy, k02 = -xz_minus_zx, k03 = xy_minus_yx;
    nk_f32_t const k11 = xx - yy - zz, k12 = xy_plus_yx, k13 = xz_plus_zx;
    nk_f32_t const k22 = -xx + yy - zz, k23 = yz_plus_zy, k33 = -xx - yy + zz;
    // λ never falls below the largest diagonal entry of K, which stops a rounded step running away
    nk_f32_t const floor_01 = k00 > k11 ? k00 : k11, floor_23 = k22 > k33 ? k22 : k33;
    nk_f32_t const floor = floor_01 > floor_23 ? floor_01 : floor_23;
    // ‖M‖ sets the scale of K's eigenvalues, so the adjugate's rounding noise is that cubed
    nk_f32_t const frobenius = __fsqrt_rn(-quadratic / 2),
                   noise = 64 * 0x1p-24f * 8 * frobenius * frobenius * frobenius;
    nk_f32_t eigenvalue = 1, slope = 0;
    for (int iteration = 0; iteration != 50; ++iteration) {
        nk_f32_t const squared = eigenvalue * eigenvalue;
        nk_f32_t const cubic = (squared + quadratic) * eigenvalue;
        nk_f32_t const shifted = cubic + linear;
        nk_f32_t const derivative = 2 * squared * eigenvalue + cubic + shifted;
        // A repeated largest root leaves no slope, and the iterate already sits on it
        if (!(derivative > 0)) break;
        slope = derivative;
        nk_f32_t const step = (shifted * eigenvalue + constant) / derivative;
        eigenvalue -= step;
        if (eigenvalue < floor) {
            eigenvalue = floor;
            break;
        }
        if (!(nk_f32_abs_(step) > 1e-7f)) break;
    }
    // Newton lands within ε of a root as steep as an isotropic or planar frame's, so it stays
    int refined = slope > 4 * frobenius * frobenius * frobenius;
    for (int refinement = refined ? 2 : 0; refinement != 2; ++refinement) {
        nk_f32_t const a00 = k00 - eigenvalue, a11 = k11 - eigenvalue, a22 = k22 - eigenvalue;
        nk_f32_t const a33 = k33 - eigenvalue;
        nk_f32_t const s0 = a00 * a11 - k01 * k01, s1 = a00 * k12 - k01 * k02, s2 = a00 * k13 - k01 * k03;
        nk_f32_t const s3 = k01 * k12 - a11 * k02, s4 = k01 * k13 - a11 * k03, s5 = k02 * k13 - k12 * k03;
        nk_f32_t const c0 = k02 * k13 - k03 * k12, c1 = k02 * k23 - k03 * a22, c2 = k02 * a33 - k03 * k23;
        nk_f32_t const c3 = k12 * k23 - k13 * a22, c4 = k12 * a33 - k13 * k23, c5 = a22 * a33 - k23 * k23;
        nk_f32_t const adjugate[4][4] = {{a11 * c5 - k12 * c4 + k13 * c3, -k01 * c5 + k02 * c4 - k03 * c3,
                                          k13 * s5 - k23 * s4 + a33 * s3, -k12 * s5 + a22 * s4 - k23 * s3},
                                         {-k01 * c5 + k12 * c2 - k13 * c1, a00 * c5 - k02 * c2 + k03 * c1,
                                          -k03 * s5 + k23 * s2 - a33 * s1, k02 * s5 - a22 * s2 + k23 * s1},
                                         {k01 * c4 - a11 * c2 + k13 * c0, -a00 * c4 + k01 * c2 - k03 * c0,
                                          k03 * s4 - k13 * s2 + a33 * s0, -k02 * s4 + k12 * s2 - k23 * s0},
                                         {-k01 * c3 + a11 * c1 - k12 * c0, a00 * c3 - k01 * c1 + k02 * c0,
                                          -k03 * s3 + k13 * s1 - k23 * s0, k02 * s3 - k12 * s1 + a22 * s0}};
        // The eigenvalue nearest λ dominates the adjugate, with either sign once λ lands below it
        int column = 0;
        for (int candidate = 1; candidate != 4; ++candidate)
            if (nk_f32_abs_(adjugate[candidate][candidate]) > nk_f32_abs_(adjugate[column][column])) column = candidate;
        if (!(nk_f32_abs_(adjugate[column][column]) > noise)) break;
        nk_f32_t const *vector = adjugate[column];
        nk_f32_t const image[4] = {k00 * vector[0] + k01 * vector[1] + k02 * vector[2] + k03 * vector[3],
                                   k01 * vector[0] + k11 * vector[1] + k12 * vector[2] + k13 * vector[3],
                                   k02 * vector[0] + k12 * vector[1] + k22 * vector[2] + k23 * vector[3],
                                   k03 * vector[0] + k13 * vector[1] + k23 * vector[2] + k33 * vector[3]};
        nk_f32_t const length = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2] +
                                vector[3] * vector[3];
        nk_f32_t const quotient =
            (vector[0] * image[0] + vector[1] * image[1] + vector[2] * image[2] + vector[3] * image[3]) / length;
        // λ lies between the diagonal bound and the iterate, so a quotient outside is noise
        if (!(quotient >= floor && quotient <= eigenvalue)) break;
        eigenvalue = quotient, refined = 1;
    }
    nk_f32_t residual = 2 * upper * (1 - eigenvalue);
    // Exactly linear frames repeat the root, so they fold over the Kabsch SVD rotation instead
    if (!refined) {
        nk_f32_t const transposed[9] = {cross_covariance[0], cross_covariance[3], cross_covariance[6],
                                        cross_covariance[1], cross_covariance[4], cross_covariance[7],
                                        cross_covariance[2], cross_covariance[5], cross_covariance[8]};
        nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9], rotation[9], trace = 0;
        nk_svd3x3_f32_simt_(transposed, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f32_simt_(svd_left, svd_right, rotation);
        if (nk_det3x3_f32_simt_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f32_simt_(svd_left, svd_right, rotation);
        }
        for (int cell = 0; cell != 9; ++cell) trace += rotation[cell] * cross_covariance[cell];
        residual = norms_squared - 2 * trace;
    }
    return residual < 0 ? 0 : residual;
}

/** The proper rotation R minimizing Σ‖aᵢ − R × bᵢ‖², from the SVD of H = Σ bᵢ × aᵢᵀ, row major, as
 *  @c nk_rmsds_rotation_f64_serial_ fits it. */
NUMKONG_DEVICE void nk_rmsds_rotation_f64_simt_(nk_f64_t const *cross_covariance, nk_f64_t *rotation) {
    nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];
    nk_svd3x3_f64_simt_(cross_covariance, svd_left, svd_diagonal, svd_right);
    nk_rotation_from_svd_f64_simt_(svd_left, svd_right, rotation);
    if (nk_det3x3_f64_simt_(rotation) < 0) {
        svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
        nk_rotation_from_svd_f64_simt_(svd_left, svd_right, rotation);
    }
}

/** Superposed RMSD of one pair of F16 packs on one thread: M and both G in F32, folded. A pair of
 *  unequal sizes reports NaN, as a launch cannot read the packs to refuse it. */
NUMKONG_DEVICE nk_f32_t nk_rmsds_pair_f16_simt_(void const *row_packed, void const *column_packed) {
    nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)row_packed)->points;
    if (count != ((nk_shapes_packed_header_f32_t const *)column_packed)->points) return nk_f32_nan_();
    if (!nk_shapes_packs_finite_f16_simt_(row_packed, column_packed)) return nk_f32_nan_();
    if (!count) return 0;
    // Both frames on the larger of their units, by exact powers of two
    nk_f32_t const a_unit = nk_shapes_unit_f16_simt_(row_packed), b_unit = nk_shapes_unit_f16_simt_(column_packed);
    nk_f32_t const unit = a_unit > b_unit ? a_unit : b_unit, a_factor = a_unit / unit, b_factor = b_unit / unit;
    nk_size_t axis_stride;
    nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(row_packed, &axis_stride);
    nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(column_packed, &axis_stride);
    nk_f32_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, a_norm = 0, b_norm = 0, a[3], b[3];
    for (nk_size_t index = 0; index != count; ++index) {
        for (int axis = 0; axis != 3; ++axis) {
            a[axis] = nk_shapes_coordinate_f16_simt_(a_axes + axis * axis_stride + index) * a_factor;
            b[axis] = nk_shapes_coordinate_f16_simt_(b_axes + axis * axis_stride + index) * b_factor;
            a_norm += a[axis] * a[axis], b_norm += b[axis] * b[axis];
        }
        for (int row = 0; row != 3; ++row)
            for (int column = 0; column != 3; ++column) cross_covariance[row * 3 + column] += a[row] * b[column];
    }
    nk_f32_t const residual = nk_rmsds_folded_f32_simt_(cross_covariance, a_norm + b_norm);
    return unit * __fsqrt_rn(residual / (nk_f32_t)count);
}

/** Superposed RMSD of one pair of F32 packs on one thread: H in plain F64, its Kabsch rotation,
 *  then a second pass summing the residuals directly, as the fold would cancel to √ε once the
 *  frames align. A pair of unequal sizes reports NaN. */
NUMKONG_DEVICE nk_f64_t nk_rmsds_pair_f32_simt_(void const *row_packed, void const *column_packed) {
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (count != (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points) return nk_f64_nan_();
    if (!nk_shapes_packs_finite_f32_simt_(row_packed, column_packed)) return nk_f64_nan_();
    if (!count) return 0;
    // Both frames on the larger of their units, by exact powers of two
    nk_f64_t const a_unit = nk_shapes_unit_f32_simt_(row_packed), b_unit = nk_shapes_unit_f32_simt_(column_packed);
    nk_f64_t const unit = a_unit > b_unit ? a_unit : b_unit, a_factor = a_unit / unit, b_factor = b_unit / unit;
    nk_size_t axis_stride;
    nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(row_packed, &axis_stride);
    nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(column_packed, &axis_stride);
    nk_f64_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, rotation[9], sum = 0;
    for (nk_size_t index = 0; index != count; ++index)
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                cross_covariance[column * 3 + row] += (nk_f64_t)b_axes[column * axis_stride + index] * b_factor *
                                                      ((nk_f64_t)a_axes[row * axis_stride + index] * a_factor);
    nk_rmsds_rotation_f64_simt_(cross_covariance, rotation);
    for (nk_size_t index = 0; index != count; ++index)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t residual = a_axes[axis * axis_stride + index] * a_factor;
            for (int column = 0; column != 3; ++column)
                residual -= rotation[axis * 3 + column] * ((nk_f64_t)b_axes[column * axis_stride + index] * b_factor);
            sum += residual * residual;
        }
    return unit * __dsqrt_rn(sum / (nk_f64_t)count);
}

/** Superposed RMSD of one pair of F64 packs on one thread, like the F32 pair with both sums
 *  compensated. A pair of unequal sizes reports NaN. */
NUMKONG_DEVICE nk_f64_t nk_rmsds_pair_f64_simt_(void const *row_packed, void const *column_packed) {
    nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;
    if (count != (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points) return nk_f64_nan_();
    if (!nk_shapes_packs_finite_f32_simt_(row_packed, column_packed)) return nk_f64_nan_();
    if (!count) return 0;
    // Both frames on the larger of their units, by exact powers of two
    nk_f64_t const a_unit = nk_shapes_unit_f32_simt_(row_packed), b_unit = nk_shapes_unit_f32_simt_(column_packed);
    nk_f64_t const unit = a_unit > b_unit ? a_unit : b_unit, a_factor = a_unit / unit, b_factor = b_unit / unit;
    nk_size_t axis_stride;
    nk_f64_t const *a_axes = nk_shapes_packed_axes_f64_simt_(row_packed, &axis_stride);
    nk_f64_t const *b_axes = nk_shapes_packed_axes_f64_simt_(column_packed, &axis_stride);
    nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, compensations[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (nk_size_t index = 0; index != count; ++index)
        for (int column = 0; column != 3; ++column)
            for (int row = 0; row != 3; ++row)
                nk_dot2_f64_simt_(&sums[column * 3 + row], &compensations[column * 3 + row],
                                  b_axes[column * axis_stride + index] * b_factor,
                                  a_axes[row * axis_stride + index] * a_factor);
    nk_f64_t cross_covariance[9], rotation[9], sum = 0, compensation = 0;
    for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell] + compensations[cell];
    nk_rmsds_rotation_f64_simt_(cross_covariance, rotation);
    for (nk_size_t index = 0; index != count; ++index)
        for (int axis = 0; axis != 3; ++axis) {
            nk_f64_t residual = a_axes[axis * axis_stride + index] * a_factor;
            for (int column = 0; column != 3; ++column)
                residual -= rotation[axis * 3 + column] * (b_axes[column * axis_stride + index] * b_factor);
            nk_dot2_f64_simt_(&sum, &compensation, residual, residual);
        }
    return unit * __dsqrt_rn((sum + compensation) / (nk_f64_t)count);
}

#pragma endregion RMSD

#pragma region Transport Stamp

/** Generates the transport parts that reach a warp's shuffles or barrier, over the primitives of
 *  @p vendor , @c cuda or @c rocm : the team syncs, argmins and sums, the Wasserstein-Procrustes
 *  and Gromov-Wasserstein flips, starts and walks, and the warp entry points, each named for it. */
#define nk_define_shapes_transport_simt_(vendor)                                                                       \
    /* Waits for every thread of the team: the block's barrier, then across blocks an arrival count                    \
     *  in global memory, whose last arrival opens the next generation. */                                             \
    NUMKONG_DEVICE void nk_shapes_team_sync_##vendor##_(nk_shapes_network_simt_t const *network) {                     \
        if (!network->team_values) {                                                                                   \
            nk_shapes_warp_sync_##vendor##_();                                                                         \
            return;                                                                                                    \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        if (!network->team_meeting) return;                                                                            \
        if (threadIdx.x == 0) {                                                                                        \
            nk_u32_t volatile *generation = network->team_meeting + 1;                                                 \
            nk_u32_t const seen = *generation;                                                                         \
            __threadfence();                                                                                           \
            if (atomicAdd(network->team_meeting, 1u) == network->team / blockDim.x - 1) {                              \
                atomicExch(network->team_meeting, 0u);                                                                 \
                __threadfence();                                                                                       \
                atomicAdd(network->team_meeting + 1, 1u);                                                              \
            }                                                                                                          \
            else                                                                                                       \
                while (*generation == seen) {}                                                                         \
            __threadfence();                                                                                           \
        }                                                                                                              \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Empties the plan: every row supplies @c columns units and every column takes @c rows . */                       \
    NUMKONG_DEVICE void nk_shapes_network_reset_##vendor##_(nk_shapes_network_simt_t *network) {                       \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t row = thread; row < network->rows; row += team) network->row_supplies[row] = network->columns;   \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            network->column_demands[column] = network->rows, network->column_arcs[column] = no_node;                   \
        for (nk_u32_t arc = thread; arc < network->arcs; arc += team)                                                  \
            network->arc_next[arc] = arc + 1 < network->arcs ? arc + 1 : no_node;                                      \
        if (thread == 0) network->free_arcs[0] = 0;                                                                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The least @p value over the team, the lower @p index breaking ties, left in every thread. */                    \
    NUMKONG_DEVICE void nk_shapes_team_argmin_i64_##vendor##_(nk_shapes_network_simt_t *network, nk_i64_t *value,      \
                                                              nk_u32_t *index, unsigned *parity) {                     \
        if (!network->team_values) {                                                                                   \
            nk_i64_t best_value = *value;                                                                              \
            nk_u32_t best_index = *index;                                                                              \
            for (unsigned offset = 16; offset; offset >>= 1) {                                                         \
                nk_i64_t const other_value = (nk_i64_t)nk_shapes_warp_xor_u64_##vendor##_((nk_u64_t)best_value,        \
                                                                                          offset);                     \
                nk_u32_t const other_index = nk_shapes_warp_xor_u32_##vendor##_(best_index, offset);                   \
                if (other_value < best_value || (other_value == best_value && other_index < best_index))               \
                    best_value = other_value, best_index = other_index;                                                \
            }                                                                                                          \
            *value = best_value, *index = best_index;                                                                  \
            return;                                                                                                    \
        }                                                                                                              \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                     \
        nk_i64_t *values = (nk_i64_t *)network->team_values + *parity * threads;                                       \
        nk_u32_t *indices = network->team_indices + *parity * threads;                                                 \
        values[thread] = *value, indices[thread] = *index;                                                             \
        __syncthreads();                                                                                               \
        /* Two barriers per step: every eighth thread folds its 8 entries in place, then all fold                      \
         *  those */                                                                                                   \
        if (thread < threads / 8) {                                                                                    \
            nk_i64_t best_value = values[thread * 8];                                                                  \
            nk_u32_t best_index = indices[thread * 8];                                                                 \
            for (unsigned other = thread * 8 + 1; other != thread * 8 + 8; ++other)                                    \
                if (values[other] < best_value || (values[other] == best_value && indices[other] < best_index))        \
                    best_value = values[other], best_index = indices[other];                                           \
            values[thread * 8] = best_value, indices[thread * 8] = best_index;                                         \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        nk_i64_t best_value = values[0];                                                                               \
        nk_u32_t best_index = indices[0];                                                                              \
        for (unsigned group = 8; group < threads; group += 8)                                                          \
            if (values[group] < best_value || (values[group] == best_value && indices[group] < best_index))            \
                best_value = values[group], best_index = indices[group];                                               \
        if (network->team_meeting) {                                                                                   \
            /* The two parities keep a late block's reads apart from the next argmin's writes */                       \
            unsigned const blocks = network->team / threads, block = network->thread / threads;                        \
            nk_i64_t volatile *merges = (nk_i64_t volatile *)nk_shapes_team_merges_simt_(network);                     \
            nk_u32_t volatile *merge_indices = (nk_u32_t volatile *)(merges + (2 + nk_shapes_team_values_simt_k) *     \
                                                                                  nk_shapes_team_blocks_simt_k);       \
            merges += *parity * nk_shapes_team_blocks_simt_k, merge_indices += *parity * nk_shapes_team_blocks_simt_k; \
            if (thread == 0) {                                                                                         \
                merges[block] = best_value;                                                                            \
                merge_indices[block] = best_index;                                                                     \
            }                                                                                                          \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
            best_value = merges[0], best_index = merge_indices[0];                                                     \
            for (unsigned rank = 1; rank != blocks; ++rank) {                                                          \
                nk_i64_t const other_value = merges[rank];                                                             \
                nk_u32_t const other_index = merge_indices[rank];                                                      \
                if (other_value < best_value || (other_value == best_value && other_index < best_index))               \
                    best_value = other_value, best_index = other_index;                                                \
            }                                                                                                          \
        }                                                                                                              \
        *value = best_value, *index = best_index;                                                                      \
        *parity ^= 1u;                                                                                                 \
    }                                                                                                                  \
                                                                                                                       \
    /* The least F64 @p value over the team, the lower @p index breaking ties, left in every thread.                   \
     *  The team folds integer keys: an F64's bits order as a signed integer once the negative ones                    \
     *  flip, with both zeros alike. */                                                                                \
    NUMKONG_DEVICE void nk_shapes_team_argmin_##vendor##_(nk_shapes_network_simt_t *network, nk_f64_t *value,          \
                                                          nk_u32_t *index, unsigned *parity) {                         \
        nk_fui64_t bits;                                                                                               \
        bits.f = *value;                                                                                               \
        nk_i64_t key = bits.i < 0 ? (nk_i64_t)(bits.u ^ 0x7FFFFFFFFFFFFFFFull) : bits.i;                               \
        key = key == -1 ? 0 : key;                                                                                     \
        nk_shapes_team_argmin_i64_##vendor##_(network, &key, index, parity);                                           \
        bits.i = key < 0 ? (nk_i64_t)((nk_u64_t)key ^ 0x7FFFFFFFFFFFFFFFull) : key;                                    \
        *value = bits.f;                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Sums each of the @p count values every thread holds over the team, in one fixed order. */                       \
    NUMKONG_DEVICE void nk_shapes_team_sum_f64_##vendor##_(nk_shapes_network_simt_t *network, nk_f64_t *values,        \
                                                           unsigned count) {                                           \
        if (!network->team_values) {                                                                                   \
            for (unsigned offset = 16; offset; offset >>= 1)                                                           \
                for (unsigned entry = 0; entry != count; ++entry)                                                      \
                    values[entry] += nk_shapes_warp_xor_f64_##vendor##_(values[entry], offset);                        \
            return;                                                                                                    \
        }                                                                                                              \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                     \
        nk_f64_t *scratch = (nk_f64_t *)network->team_values;                                                          \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) scratch[entry * threads + thread] = values[entry];           \
        __syncthreads();                                                                                               \
        if (thread < count) {                                                                                          \
            nk_f64_t total = 0;                                                                                        \
            for (unsigned other = 0; other != threads; ++other) total += scratch[thread * threads + other];            \
            scratch[thread * threads] = total;                                                                         \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) values[entry] = scratch[entry * threads];                    \
        __syncthreads();                                                                                               \
        if (!network->team_meeting) return;                                                                            \
        unsigned const blocks = network->team / threads, block = network->thread / threads;                            \
        nk_f64_t volatile *merges = (nk_f64_t volatile *)(nk_shapes_team_merges_simt_(network) +                       \
                                                          2 * nk_shapes_team_blocks_simt_k);                           \
        if (thread < count) merges[thread * nk_shapes_team_blocks_simt_k + block] = values[thread];                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (unsigned entry = 0; entry != count; ++entry) {                                                            \
            nk_f64_t total = 0;                                                                                        \
            for (unsigned rank = 0; rank != blocks; ++rank)                                                            \
                total += merges[entry * nk_shapes_team_blocks_simt_k + rank];                                          \
            values[entry] = total;                                                                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_team_sum_f32_##vendor##_(nk_shapes_network_simt_t *network, nk_f32_t *values,        \
                                                           unsigned count) {                                           \
        if (!network->team_values) {                                                                                   \
            for (unsigned offset = 16; offset; offset >>= 1)                                                           \
                for (unsigned entry = 0; entry != count; ++entry)                                                      \
                    values[entry] += nk_shapes_warp_xor_f32_##vendor##_(values[entry], offset);                        \
            return;                                                                                                    \
        }                                                                                                              \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                     \
        nk_f32_t *scratch = (nk_f32_t *)network->team_values;                                                          \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) scratch[entry * threads + thread] = values[entry];           \
        __syncthreads();                                                                                               \
        if (thread < count) {                                                                                          \
            nk_f32_t total = 0;                                                                                        \
            for (unsigned other = 0; other != threads; ++other) total += scratch[thread * threads + other];            \
            scratch[thread * threads] = total;                                                                         \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) values[entry] = scratch[entry * threads];                    \
        __syncthreads();                                                                                               \
        if (!network->team_meeting) return;                                                                            \
        unsigned const blocks = network->team / threads, block = network->thread / threads;                            \
        nk_f32_t volatile *merges = (nk_f32_t volatile *)(nk_shapes_team_merges_simt_(network) +                       \
                                                          2 * nk_shapes_team_blocks_simt_k);                           \
        if (thread < count) merges[thread * nk_shapes_team_blocks_simt_k + block] = values[thread];                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (unsigned entry = 0; entry != count; ++entry) {                                                            \
            nk_f32_t total = 0;                                                                                        \
            for (unsigned rank = 0; rank != blocks; ++rank)                                                            \
                total += merges[entry * nk_shapes_team_blocks_simt_k + rank];                                          \
            values[entry] = total;                                                                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_team_sum_i64_##vendor##_(nk_shapes_network_simt_t *network, nk_i64_t *values,        \
                                                           unsigned count) {                                           \
        if (!network->team_values) {                                                                                   \
            for (unsigned offset = 16; offset; offset >>= 1)                                                           \
                for (unsigned entry = 0; entry != count; ++entry)                                                      \
                    values[entry] += (nk_i64_t)nk_shapes_warp_xor_u64_##vendor##_((nk_u64_t)values[entry], offset);    \
            return;                                                                                                    \
        }                                                                                                              \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                     \
        nk_i64_t *scratch = (nk_i64_t *)network->team_values;                                                          \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) scratch[entry * threads + thread] = values[entry];           \
        __syncthreads();                                                                                               \
        if (thread < count) {                                                                                          \
            nk_i64_t total = 0;                                                                                        \
            for (unsigned other = 0; other != threads; ++other) total += scratch[thread * threads + other];            \
            scratch[thread * threads] = total;                                                                         \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) values[entry] = scratch[entry * threads];                    \
        __syncthreads();                                                                                               \
        if (!network->team_meeting) return;                                                                            \
        unsigned const blocks = network->team / threads, block = network->thread / threads;                            \
        nk_i64_t volatile *merges = (nk_i64_t volatile *)(nk_shapes_team_merges_simt_(network) +                       \
                                                          2 * nk_shapes_team_blocks_simt_k);                           \
        if (thread < count) merges[thread * nk_shapes_team_blocks_simt_k + block] = values[thread];                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (unsigned entry = 0; entry != count; ++entry) {                                                            \
            nk_i64_t total = 0;                                                                                        \
            for (unsigned rank = 0; rank != blocks; ++rank)                                                            \
                total += merges[entry * nk_shapes_team_blocks_simt_k + rank];                                          \
            values[entry] = total;                                                                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Copies the plan's arcs to @p saved as rows, columns and flows, @c arcs apart, empty slots                       \
     *  without flow, for Gromov-Wasserstein to start from. */                                                         \
    NUMKONG_DEVICE void nk_shapes_network_save_##vendor##_(nk_shapes_network_simt_t const *network, nk_u32_t *saved) { \
        nk_u32_t const no_node = 0xFFFFFFFFu, arcs = network->arcs;                                                    \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t arc = thread; arc < arcs; arc += team) saved[2 * arcs + arc] = 0;                                \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                saved[arc] = network->arc_rows[arc], saved[arcs + arc] = column,                                       \
                saved[2 * arcs + arc] = network->arc_flows[arc];                                                       \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Shifts the potentials by the distances of a Dijkstra that reached a sink at @p nearest ,                        \
     *  which leaves every arc of the tree tight and none negative. */                                                 \
    NUMKONG_DEVICE void nk_shapes_network_lift_f32_##vendor##_(                                                        \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials, nk_f64_t nearest) {            \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            if (network->column_closed[column])                                                                        \
                potentials->column_potentials[column] -= nearest - potentials->distances[column];                      \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_u32_t const reached = network->row_reached_columns[row];                                                \
            if (reached == no_node) continue;                                                                          \
            potentials->row_potentials[row] += nearest -                                                               \
                                               (reached == source_marker ? 0 : potentials->distances[reached]);        \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_network_lift_f16_##vendor##_(nk_shapes_network_simt_t *network, nk_i64_t nearest) {  \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            if (network->column_closed[column])                                                                        \
                network->fixed_column_potentials[column] -= nearest - network->fixed_distances[column];                \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_u32_t const reached = network->row_reached_columns[row];                                                \
            if (reached == no_node) continue;                                                                          \
            network->fixed_row_potentials[row] += nearest -                                                            \
                                                  (reached == source_marker ? 0 : network->fixed_distances[reached]);  \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Rotates the column pack's points by @p rotation into the team's state like the serial                           \
     *  solver. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_rotate_columns_f32_##vendor##_(                                                      \
        nk_shapes_network_simt_t const *network, nk_shapes_points_f32_simt_t *points, nk_f32_t const *axes,            \
        nk_size_t axis_stride, nk_u32_t columns, nk_f64_t const *rotation) {                                           \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f64_t const x = axes[column], y = axes[axis_stride + column], z = axes[2 * axis_stride + column];       \
            points->column_x[column] = __dadd_rn(__dadd_rn(__dmul_rn(rotation[0], x), __dmul_rn(rotation[1], y)),      \
                                                 __dmul_rn(rotation[2], z));                                           \
            points->column_y[column] = __dadd_rn(__dadd_rn(__dmul_rn(rotation[3], x), __dmul_rn(rotation[4], y)),      \
                                                 __dmul_rn(rotation[5], z));                                           \
            points->column_z[column] = __dadd_rn(__dadd_rn(__dmul_rn(rotation[6], x), __dmul_rn(rotation[7], y)),      \
                                                 __dmul_rn(rotation[8], z));                                           \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The first solve's start: column then row reductions, shipping along each arc left tight. */                     \
    NUMKONG_DEVICE void nk_shapes_seed_f32_##vendor##_(nk_shapes_network_simt_t *network,                              \
                                                       nk_shapes_potentials_f64_simt_t *potentials,                    \
                                                       nk_shapes_points_f32_simt_t const *points) {                    \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t column = thread; column < network->columns; column += team) {                                    \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            nk_u32_t best_row = 0;                                                                                     \
            for (nk_u32_t row = 0; row != network->rows; ++row) {                                                      \
                nk_f64_t const cost = nk_shapes_point_cost_f32_simt_(points, row, column);                             \
                if (cost < best) best = cost, best_row = row;                                                          \
            }                                                                                                          \
            potentials->column_potentials[column] = best, network->column_predecessors[column] = best_row;             \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_f64_t const reduced = nk_shapes_point_cost_f32_simt_(points, row, column) -                         \
                                         potentials->column_potentials[column];                                        \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            potentials->row_potentials[row] = best;                                                                    \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0)                                                                                               \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_u32_t const row = network->column_predecessors[column];                                             \
                nk_f64_t const reduced = nk_shapes_point_cost_f32_simt_(points, row, column) -                         \
                                         potentials->column_potentials[column] - potentials->row_potentials[row];      \
                nk_u32_t const supply = network->row_supplies[row], demand = network->column_demands[column];          \
                nk_u32_t const amount = supply < demand ? supply : demand;                                             \
                if (!(reduced <= 0) || !amount) continue;                                                              \
                nk_shapes_network_ship_simt_(network, row, column, amount);                                            \
                network->row_supplies[row] -= amount, network->column_demands[column] -= amount;                       \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* A later round's start from the last plan: potentials that leave every arc of the plan tight                     \
     *  under the new rotation, walked out from each tree's first row, which keeps its potential.                      \
     *  Rows that a cheaper column now undercuts return their flows and drop to their least reduced                    \
     *  cost. */                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_reseed_f32_##vendor##_(nk_shapes_network_simt_t *network,                            \
                                                         nk_shapes_potentials_f64_simt_t *potentials,                  \
                                                         nk_shapes_points_f32_simt_t const *points) {                  \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const rows = network->rows;                                                                           \
        if (thread == 0) nk_shapes_network_index_rows_simt_(network);                                                  \
        /* One thread walks the plan, and an empty queue takes the next unreached root with arcs */                    \
        for (nk_u32_t root = 0, head = 0, tail = 0; thread == 0 && (head != tail || root != rows);) {                  \
            if (head == tail) {                                                                                        \
                if (!network->row_reached_columns[root] && network->row_arcs[root] != no_node)                         \
                    network->row_reached_columns[root] = 1, network->visits[tail++] = root;                            \
                ++root;                                                                                                \
                continue;                                                                                              \
            }                                                                                                          \
            nk_u32_t const node = network->visits[head++];                                                             \
            /* A row node walks its arcs to columns, a column node its arcs to rows */                                 \
            for (nk_u32_t arc = node < rows ? network->row_arcs[node] : no_node; arc != no_node;                       \
                 arc = network->arc_row_next[arc]) {                                                                   \
                nk_u32_t const column = network->arc_columns[arc];                                                     \
                if (network->column_closed[column]) continue;                                                          \
                network->column_closed[column] = 1, network->visits[tail++] = rows + column;                           \
                potentials->column_potentials[column] = nk_shapes_point_cost_f32_simt_(points, node, column) -         \
                                                        potentials->row_potentials[node];                              \
            }                                                                                                          \
            for (nk_u32_t column = node - rows, arc = node < rows ? no_node : network->column_arcs[column];            \
                 arc != no_node; arc = network->arc_next[arc]) {                                                       \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (network->row_reached_columns[row]) continue;                                                       \
                network->row_reached_columns[row] = 1, network->visits[tail++] = row;                                  \
                potentials->row_potentials[row] = nk_shapes_point_cost_f32_simt_(points, row, column) -                \
                                                  potentials->column_potentials[column];                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < rows; row += team) {                                                         \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_f64_t const reduced = nk_shapes_point_cost_f32_simt_(points, row, column) -                         \
                                         potentials->column_potentials[column];                                        \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            nk_f64_t const potential = potentials->row_potentials[row];                                                \
            int const undercut = best < potential - potentials->tolerance;                                             \
            network->row_reached_columns[row] = undercut ? 2 : 0;                                                      \
            potentials->row_potentials[row] = best < potential ? best : potential;                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0) nk_shapes_network_drop_rows_simt_(network);                                                   \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Dijkstra from @p source over the reduced costs until it closes a column with demand, which it                   \
     *  returns with its distance in @p nearest . Closing a column without demand reaches every row                    \
     *  shipping into it at the same distance, as their arcs are tight. Returns no node once no open                   \
     *  column compares below infinity. */                                                                             \
    NUMKONG_DEVICE nk_u32_t nk_shapes_shortest_path_f32_##vendor##_(                                                   \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_points_f32_simt_t const *points, nk_u32_t source, nk_f64_t *nearest, unsigned *parity) {             \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const columns = network->columns;                                                                     \
        nk_f64_t const source_potential = potentials->row_potentials[source];                                          \
        for (nk_u32_t column = thread; column < columns; column += team) {                                             \
            potentials->distances[column] = nk_shapes_point_cost_f32_simt_(points, source, column) -                   \
                                            potentials->column_potentials[column] - source_potential;                  \
            network->column_predecessors[column] = source, network->column_closed[column] = 0;                         \
        }                                                                                                              \
        for (nk_u32_t row = thread; row < network->rows; row += team)                                                  \
            network->row_reached_columns[row] = row == source ? source_marker : no_node;                               \
        for (;;) {                                                                                                     \
            nk_f64_t value = NUMKONG_F64_INF;                                                                          \
            nk_u32_t index = no_node;                                                                                  \
            for (nk_u32_t column = thread; column < columns; column += team)                                           \
                if (!network->column_closed[column] && potentials->distances[column] < value)                          \
                    value = potentials->distances[column], index = column;                                             \
            nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                        \
            if (index == no_node) return no_node;                                                                      \
            if (index % team == thread) network->column_closed[index] = 1;                                             \
            if (network->column_demands[index]) {                                                                      \
                *nearest = value;                                                                                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
                return index;                                                                                          \
            }                                                                                                          \
            for (nk_u32_t arc = network->column_arcs[index]; arc != no_node; arc = network->arc_next[arc]) {           \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (thread == 0 && network->row_reached_columns[row] == no_node)                                       \
                    network->row_reached_columns[row] = index, network->row_reached_arcs[row] = arc;                   \
                nk_shapes_relax_row_f32_simt_(network, potentials, points, row, value);                                \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The optimal plan for the current rotation, from the reductions on the first round or from the                   \
     *  last plan after. Tells whether every path reached a column. */                                                 \
    NUMKONG_DEVICE int nk_shapes_transport_f32_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_points_f32_simt_t const *points, int first, unsigned *parity) {                                      \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        if (first) nk_shapes_seed_f32_##vendor##_(network, potentials, points);                                        \
        else nk_shapes_reseed_f32_##vendor##_(network, potentials, points);                                            \
        for (nk_u32_t source = 0; source != network->rows; ++source)                                                   \
            while (network->row_supplies[source]) {                                                                    \
                nk_f64_t nearest;                                                                                      \
                nk_u32_t const sink = nk_shapes_shortest_path_f32_##vendor##_(network, potentials, points, source,     \
                                                                              &nearest, parity);                       \
                if (sink == no_node) return 0;                                                                         \
                nk_shapes_network_lift_f32_##vendor##_(network, potentials, nearest);                                  \
                if (network->thread == 0) nk_shapes_network_augment_simt_(network, source, sink);                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
            }                                                                                                          \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The plan's mean cost, Σ flow × cost / (n × m), and its cross-covariance, Σ flow / (n × m) ×               \
     *  bⱼ × aᵢᵀ over the unrotated column points at @p column_axes , summed in F64 like the serial             \
     *  ones. */                                                                                                       \
    NUMKONG_DEVICE nk_f64_t nk_shapes_plan_moments_f32_##vendor##_(                                                    \
        nk_shapes_network_simt_t *network, nk_shapes_points_f32_simt_t const *points, nk_f32_t const *column_axes,     \
        nk_size_t axis_stride, nk_f64_t *cross_covariance) {                                                           \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)network->rows * network->columns);                                 \
        nk_f64_t sums[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};                                                            \
        for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {                  \
            nk_f64_t const column_point[3] = {column_axes[column], column_axes[axis_stride + column],                  \
                                              column_axes[2 * axis_stride + column]};                                  \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                nk_f64_t const flow = (nk_f64_t)network->arc_flows[arc];                                               \
                nk_f64_t const row_point[3] = {points->row_x[row], points->row_y[row], points->row_z[row]};            \
                sums[9] = __dadd_rn(sums[9], __dmul_rn(flow, nk_shapes_point_cost_f32_simt_(points, row, column)));    \
                nk_f64_t const weight = flow / mass;                                                                   \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] = __dadd_rn(sums[axes],                                                                 \
                                           __dmul_rn(weight * column_point[axes / 3], row_point[axes % 3]));           \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f64_##vendor##_(network, sums, 10);                                                         \
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell];                                     \
        return sums[9] / mass;                                                                                         \
    }                                                                                                                  \
                                                                                                                       \
    /* The exact plan by the serial network simplex from the tree in @p network : the team prices                      \
     *  each block of √(n × m) arcs from the cursor at once, entering the first arc within the                      \
     *  tolerance of the block's least, as every solver orders ties, and one thread pivots. Leaves                     \
     *  the plan's arcs in the column lists. */                                                                        \
    NUMKONG_DEVICE void nk_shapes_simplex_f32_##vendor##_(                                                             \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_points_f32_simt_t const *points, unsigned *parity) {                                                 \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_f64_t const tolerance = potentials->tolerance;                                                              \
        nk_size_t block = 10, cursor = 0;                                                                              \
        while (block * block < arcs) ++block;                                                                          \
        if (thread == 0) nk_shapes_tree_potentials_f32_simt_(network, potentials, points);                             \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;;) {                                                                                                     \
            nk_size_t entering = arcs;                                                                                 \
            for (nk_size_t scanned = 0; scanned < arcs;) {                                                             \
                nk_size_t const count = arcs - scanned < block ? arcs - scanned : block;                               \
                nk_f64_t value = -tolerance;                                                                           \
                nk_u32_t index = no_node;                                                                              \
                nk_shapes_price_block_f32_simt_(network, potentials, points, cursor, count, &value, &index);           \
                nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                    \
                nk_size_t const block_start = cursor;                                                                  \
                cursor += count, cursor = cursor >= arcs ? cursor - arcs : cursor;                                     \
                scanned += count;                                                                                      \
                if (!(value < -tolerance)) continue;                                                                   \
                /* Keyed by offset, the least's own standing when no earlier arc ties */                               \
                nk_f64_t const tie_cost = value + tolerance;                                                           \
                nk_size_t offset = thread;                                                                             \
                while (offset < index && !(nk_shapes_reduced_cost_f32_simt_(network, potentials, points, block_start,  \
                                                                            offset) < tie_cost))                       \
                    offset += team;                                                                                    \
                nk_f64_t tied_key = offset < index ? (nk_f64_t)offset : NUMKONG_F64_INF;                               \
                nk_u32_t tied = offset < index ? (nk_u32_t)offset : index;                                             \
                nk_shapes_team_argmin_##vendor##_(network, &tied_key, &tied, parity);                                  \
                entering = block_start + tied;                                                                         \
                entering = entering >= arcs ? entering - arcs : entering;                                              \
                break;                                                                                                 \
            }                                                                                                          \
            if (entering == arcs) break;                                                                               \
            if (thread == 0) {                                                                                         \
                nk_u32_t const row = (nk_u32_t)(entering / columns), column = (nk_u32_t)(entering % columns);          \
                nk_shapes_tree_pivot_f32_simt_(network, potentials, row, column,                                       \
                                               nk_shapes_point_cost_f32_simt_(points, row, column) -                   \
                                                   potentials->tree_potentials[row] +                                  \
                                                   potentials->tree_potentials[rows + column]);                        \
            }                                                                                                          \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
        }                                                                                                              \
        if (thread == 0) nk_shapes_tree_plan_simt_(network);                                                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* One flip of Wasserstein-Procrustes: exact transport alternating with the Kabsch fit of its                      \
     *  plan while the mean cost falls, from the axis signs of @p flip . Leaves the least cost and                     \
     *  its rotation of the column points in @p best and @p best_rotation , and its plan in                            \
     *  @p saved_plan unless null. Every thread fits the same rotation, as the team leaves each the                    \
     *  same moments. */                                                                                               \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_flip_f32_##vendor##_(                                                 \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_points_f32_simt_t *points, nk_f32_t const *column_axes, nk_size_t axis_stride, int flip,             \
        nk_f64_t *best, nk_f64_t *best_rotation, nk_u32_t *saved_plan, unsigned *parity) {                             \
        nk_f64_t current[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
        current[0] = (flip & 1) ? -1 : 1, current[4] = (flip & 2) ? -1 : 1, current[8] = (flip & 4) ? -1 : 1;          \
        nk_f64_t const flip_determinant = current[0] * current[4] * current[8];                                        \
        *best = NUMKONG_F64_INF;                                                                                       \
        for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                     \
        /* Unequal clouds make staircases of small flows, which one pivot ships but paths take steps                   \
         *  for */                                                                                                     \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) nk_shapes_tree_northwest_simt_(network);                                  \
        for (int round = 0;; ++round) {                                                                                \
            nk_shapes_rotate_columns_f32_##vendor##_(network, points, column_axes, axis_stride, network->columns,      \
                                                     current);                                                         \
            if (simplex) nk_shapes_simplex_f32_##vendor##_(network, potentials, points, parity);                       \
            /* A path to no column, as no open column is left to reach, ends the flip unimproved */                    \
            else if (!nk_shapes_transport_f32_##vendor##_(network, potentials, points, round == 0, parity)) return;    \
            nk_f64_t cross_covariance[9];                                                                              \
            nk_f64_t const cost = nk_shapes_plan_moments_f32_##vendor##_(network, points, column_axes, axis_stride,    \
                                                                         cross_covariance);                            \
            if (!(cost < *best)) return;                                                                               \
            *best = cost;                                                                                              \
            for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                 \
            if (saved_plan) nk_shapes_network_save_##vendor##_(network, saved_plan);                                   \
            nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];                                                       \
            nk_svd3x3_f64_simt_(cross_covariance, svd_left, svd_diagonal, svd_right);                                  \
            nk_rotation_from_svd_f64_simt_(svd_left, svd_right, current);                                              \
            /* Each start stays among the rotations, or among the reflections, it began with */                        \
            if (nk_det3x3_f64_simt_(current) * flip_determinant < 0) {                                                 \
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];              \
                nk_rotation_from_svd_f64_simt_(svd_left, svd_right, current);                                          \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_rotate_columns_f16_##vendor##_(                                                      \
        nk_shapes_network_simt_t const *network, nk_shapes_points_f16_simt_t *points, nk_f16_t const *axes,            \
        nk_size_t axis_stride, nk_u32_t columns, nk_f32_t const *rotation) {                                           \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f32_t x, y, z;                                                                                          \
            nk_f16_to_f32_simt_(axes + column, &x);                                                                    \
            nk_f16_to_f32_simt_(axes + axis_stride + column, &y);                                                      \
            nk_f16_to_f32_simt_(axes + 2 * axis_stride + column, &z);                                                  \
            points->column_x[column] = __fadd_rn(__fadd_rn(__fmul_rn(rotation[0], x), __fmul_rn(rotation[1], y)),      \
                                                 __fmul_rn(rotation[2], z));                                           \
            points->column_y[column] = __fadd_rn(__fadd_rn(__fmul_rn(rotation[3], x), __fmul_rn(rotation[4], y)),      \
                                                 __fmul_rn(rotation[5], z));                                           \
            points->column_z[column] = __fadd_rn(__fadd_rn(__fmul_rn(rotation[6], x), __fmul_rn(rotation[7], y)),      \
                                                 __fmul_rn(rotation[8], z));                                           \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_seed_f16_##vendor##_(nk_shapes_network_simt_t *network,                              \
                                                       nk_shapes_points_f16_simt_t const *points) {                    \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t column = thread; column < network->columns; column += team) {                                    \
            nk_i64_t best = NUMKONG_I64_MAX;                                                                           \
            nk_u32_t best_row = 0;                                                                                     \
            for (nk_u32_t row = 0; row != network->rows; ++row) {                                                      \
                nk_i64_t const cost = nk_shapes_fixed_cost_f16_simt_(network, points, row, column);                    \
                if (cost < best) best = cost, best_row = row;                                                          \
            }                                                                                                          \
            network->fixed_column_potentials[column] = best, network->column_predecessors[column] = best_row;          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_i64_t best = NUMKONG_I64_MAX;                                                                           \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_i64_t const reduced = nk_shapes_fixed_cost_f16_simt_(network, points, row, column) -                \
                                         network->fixed_column_potentials[column];                                     \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            network->fixed_row_potentials[row] = best;                                                                 \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0)                                                                                               \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_u32_t const row = network->column_predecessors[column];                                             \
                nk_i64_t const reduced = nk_shapes_fixed_cost_f16_simt_(network, points, row, column) -                \
                                         network->fixed_column_potentials[column] -                                    \
                                         network->fixed_row_potentials[row];                                           \
                nk_u32_t const supply = network->row_supplies[row], demand = network->column_demands[column];          \
                nk_u32_t const amount = supply < demand ? supply : demand;                                             \
                if (!(reduced <= 0) || !amount) continue;                                                              \
                nk_shapes_network_ship_simt_(network, row, column, amount);                                            \
                network->row_supplies[row] -= amount, network->column_demands[column] -= amount;                       \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_reseed_f16_##vendor##_(nk_shapes_network_simt_t *network,                            \
                                                         nk_shapes_points_f16_simt_t const *points) {                  \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const rows = network->rows;                                                                           \
        if (thread == 0) nk_shapes_network_index_rows_simt_(network);                                                  \
        /* One thread walks the plan, and an empty queue takes the next unreached root with arcs */                    \
        for (nk_u32_t root = 0, head = 0, tail = 0; thread == 0 && (head != tail || root != rows);) {                  \
            if (head == tail) {                                                                                        \
                if (!network->row_reached_columns[root] && network->row_arcs[root] != no_node)                         \
                    network->row_reached_columns[root] = 1, network->visits[tail++] = root;                            \
                ++root;                                                                                                \
                continue;                                                                                              \
            }                                                                                                          \
            nk_u32_t const node = network->visits[head++];                                                             \
            /* A row node walks its arcs to columns, a column node its arcs to rows */                                 \
            for (nk_u32_t arc = node < rows ? network->row_arcs[node] : no_node; arc != no_node;                       \
                 arc = network->arc_row_next[arc]) {                                                                   \
                nk_u32_t const column = network->arc_columns[arc];                                                     \
                if (network->column_closed[column]) continue;                                                          \
                network->column_closed[column] = 1, network->visits[tail++] = rows + column;                           \
                network->fixed_column_potentials[column] = nk_shapes_fixed_cost_f16_simt_(network, points, node,       \
                                                                                          column) -                    \
                                                           network->fixed_row_potentials[node];                        \
            }                                                                                                          \
            for (nk_u32_t column = node - rows, arc = node < rows ? no_node : network->column_arcs[column];            \
                 arc != no_node; arc = network->arc_next[arc]) {                                                       \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (network->row_reached_columns[row]) continue;                                                       \
                network->row_reached_columns[row] = 1, network->visits[tail++] = row;                                  \
                network->fixed_row_potentials[row] = nk_shapes_fixed_cost_f16_simt_(network, points, row, column) -    \
                                                     network->fixed_column_potentials[column];                         \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < rows; row += team) {                                                         \
            nk_i64_t best = NUMKONG_I64_MAX;                                                                           \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_i64_t const reduced = nk_shapes_fixed_cost_f16_simt_(network, points, row, column) -                \
                                         network->fixed_column_potentials[column];                                     \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            nk_i64_t const potential = network->fixed_row_potentials[row];                                             \
            int const undercut = best < potential - network->fixed_tolerance;                                          \
            network->row_reached_columns[row] = undercut ? 2 : 0;                                                      \
            network->fixed_row_potentials[row] = best < potential ? best : potential;                                  \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0) nk_shapes_network_drop_rows_simt_(network);                                                   \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_shapes_shortest_path_f16_##vendor##_(                                                   \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, nk_u32_t source,                 \
        nk_i64_t *nearest, unsigned *parity) {                                                                         \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const columns = network->columns;                                                                     \
        nk_i64_t const source_potential = network->fixed_row_potentials[source];                                       \
        for (nk_u32_t column = thread; column < columns; column += team) {                                             \
            network->fixed_distances[column] = nk_shapes_fixed_cost_f16_simt_(network, points, source, column) -       \
                                               network->fixed_column_potentials[column] - source_potential;            \
            network->column_predecessors[column] = source, network->column_closed[column] = 0;                         \
        }                                                                                                              \
        for (nk_u32_t row = thread; row < network->rows; row += team)                                                  \
            network->row_reached_columns[row] = row == source ? source_marker : no_node;                               \
        for (;;) {                                                                                                     \
            nk_i64_t value = NUMKONG_I64_MAX;                                                                          \
            nk_u32_t index = no_node;                                                                                  \
            for (nk_u32_t column = thread; column < columns; column += team)                                           \
                if (!network->column_closed[column] && network->fixed_distances[column] < value)                       \
                    value = network->fixed_distances[column], index = column;                                          \
            nk_shapes_team_argmin_i64_##vendor##_(network, &value, &index, parity);                                    \
            if (index == no_node) return no_node;                                                                      \
            if (index % team == thread) network->column_closed[index] = 1;                                             \
            if (network->column_demands[index]) {                                                                      \
                *nearest = value;                                                                                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
                return index;                                                                                          \
            }                                                                                                          \
            for (nk_u32_t arc = network->column_arcs[index]; arc != no_node; arc = network->arc_next[arc]) {           \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (thread == 0 && network->row_reached_columns[row] == no_node)                                       \
                    network->row_reached_columns[row] = index, network->row_reached_arcs[row] = arc;                   \
                nk_shapes_relax_row_f16_simt_(network, points, row, value);                                            \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE int nk_shapes_transport_f16_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, int first, unsigned *parity) {   \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        if (first) nk_shapes_seed_f16_##vendor##_(network, points);                                                    \
        else nk_shapes_reseed_f16_##vendor##_(network, points);                                                        \
        for (nk_u32_t source = 0; source != network->rows; ++source)                                                   \
            while (network->row_supplies[source]) {                                                                    \
                nk_i64_t nearest;                                                                                      \
                nk_u32_t const sink = nk_shapes_shortest_path_f16_##vendor##_(network, points, source, &nearest,       \
                                                                              parity);                                 \
                if (sink == no_node) return 0;                                                                         \
                nk_shapes_network_lift_f16_##vendor##_(network, nearest);                                              \
                if (network->thread == 0) nk_shapes_network_augment_simt_(network, source, sink);                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
            }                                                                                                          \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The plan's mean cost and cross-covariance over the unrotated column points, summed in F32                       \
     *  like the serial ones of f16 inputs. */                                                                         \
    NUMKONG_DEVICE nk_f32_t nk_shapes_plan_moments_f16_##vendor##_(                                                    \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, nk_f16_t const *column_axes,     \
        nk_size_t axis_stride, nk_f32_t *cross_covariance) {                                                           \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        nk_f32_t const mass = (nk_f32_t)((nk_size_t)network->rows * network->columns);                                 \
        nk_f32_t sums[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};                                                            \
        for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {                  \
            nk_f32_t column_point[3];                                                                                  \
            nk_f16_to_f32_simt_(column_axes + column, &column_point[0]);                                               \
            nk_f16_to_f32_simt_(column_axes + axis_stride + column, &column_point[1]);                                 \
            nk_f16_to_f32_simt_(column_axes + 2 * axis_stride + column, &column_point[2]);                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                nk_f32_t const flow = (nk_f32_t)network->arc_flows[arc];                                               \
                nk_f32_t const row_point[3] = {points->row_x[row], points->row_y[row], points->row_z[row]};            \
                sums[9] = __fadd_rn(sums[9], __fmul_rn(flow, nk_shapes_point_cost_f16_simt_(points, row, column)));    \
                nk_f32_t const weight = flow / mass;                                                                   \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] = __fadd_rn(sums[axes],                                                                 \
                                           __fmul_rn(weight * column_point[axes / 3], row_point[axes % 3]));           \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f32_##vendor##_(network, sums, 10);                                                         \
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell];                                     \
        return sums[9] / mass;                                                                                         \
    }                                                                                                                  \
                                                                                                                       \
    /* One pivot of the serial simplex on the arc of reduced cost @p entering_cost . A team of one                     \
     *  warp keeps the tree in preorder: lane 0 walks the cycle, re-hangs the path and lists its old                   \
     *  ranges, then the warp rotates the span of the preorder that the subtree leaves and lands in,                   \
     *  and shifts the potentials of the nodes it moves. A wider team pivots on one thread. */                         \
    NUMKONG_DEVICE void nk_shapes_tree_pivot_f16_##vendor##_(nk_shapes_network_simt_t *network, nk_u32_t entering_row, \
                                                             nk_u32_t entering_column, nk_i64_t entering_cost) {       \
        if (network->team_values) {                                                                                    \
            if (network->thread == 0)                                                                                  \
                nk_shapes_tree_pivot_f16_simt_(network, entering_row, entering_column, entering_cost);                 \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
            return;                                                                                                    \
        }                                                                                                              \
        nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows;                                               \
        unsigned const lane = network->thread, team = network->team;                                                   \
        nk_u32_t *parent = network->tree_parents, *flow = network->tree_flows, *order = network->tree_order;           \
        nk_u32_t *position = network->tree_positions, *size = network->tree_sizes, *spare = network->tree_spare;       \
        /* The path's old ranges, two words a node, over the arcs the plan rewrites after pivots */                    \
        nk_u32_t *segments = network->arc_rows;                                                                        \
        nk_u32_t path = 0, moved = 0, subtree_start = 0, landing = 0, leaves_column_side = 0;                          \
        if (lane == 0) {                                                                                               \
            nk_u32_t const row_node = entering_row, column_node = row_nodes + entering_column;                         \
            nk_u32_t const column_position = position[column_node];                                                    \
            /* The join is the first ancestor of the row's end whose range holds the column's end */                   \
            nk_u32_t join = row_node;                                                                                  \
            while (column_position < position[join] || column_position >= position[join] + size[join])                 \
                join = parent[join];                                                                                   \
            nk_u32_t row_side_flow = no_node, row_side_leaving = no_node;                                              \
            nk_u32_t column_side_flow = no_node, column_side_leaving = no_node;                                        \
            for (nk_u32_t node = row_node; node != join; node = parent[node])                                          \
                if (node < row_nodes && flow[node] < row_side_flow)                                                    \
                    row_side_flow = flow[node], row_side_leaving = node;                                               \
            for (nk_u32_t node = column_node; node != join; node = parent[node])                                       \
                if (node >= row_nodes && flow[node] <= column_side_flow)                                               \
                    column_side_flow = flow[node], column_side_leaving = node;                                         \
            leaves_column_side = column_side_flow <= row_side_flow;                                                    \
            nk_u32_t const delta = leaves_column_side ? column_side_flow : row_side_flow;                              \
            nk_u32_t const leaving = leaves_column_side ? column_side_leaving : row_side_leaving;                      \
            for (nk_u32_t node = row_node; node != join; node = parent[node])                                          \
                flow[node] = node < row_nodes ? flow[node] - delta : flow[node] + delta;                               \
            for (nk_u32_t node = column_node; node != join; node = parent[node])                                       \
                flow[node] = node < row_nodes ? flow[node] + delta : flow[node] - delta;                               \
            nk_u32_t const moved_root = leaves_column_side ? column_node : row_node;                                   \
            nk_u32_t const new_parent = leaves_column_side ? row_node : column_node;                                   \
            moved = size[leaving], subtree_start = position[leaving], landing = position[new_parent] + 1;              \
            for (nk_u32_t node = parent[leaving]; node != join; node = parent[node]) size[node] -= moved;              \
            for (nk_u32_t node = new_parent; node != join; node = parent[node]) size[node] += moved;                   \
            /* Up the path, each node's old range, then its size, parent and flow once re-rooted */                    \
            nk_u32_t node = moved_root, above = new_parent, carried_flow = delta, below_size = 0;                      \
            for (;;) {                                                                                                 \
                nk_u32_t const old_parent = parent[node], old_flow = flow[node], old_size = size[node];                \
                segments[2 * path] = position[node], segments[2 * path + 1] = position[node] + old_size, ++path;       \
                size[node] = moved - below_size, below_size = old_size;                                                \
                parent[node] = above, flow[node] = carried_flow;                                                       \
                if (node == leaving) break;                                                                            \
                above = node, carried_flow = old_flow, node = old_parent;                                              \
            }                                                                                                          \
        }                                                                                                              \
        path = nk_shapes_warp_first_u32_##vendor##_(path);                                                             \
        moved = nk_shapes_warp_first_u32_##vendor##_(moved);                                                           \
        subtree_start = nk_shapes_warp_first_u32_##vendor##_(subtree_start);                                           \
        landing = nk_shapes_warp_first_u32_##vendor##_(landing);                                                       \
        leaves_column_side = nk_shapes_warp_first_u32_##vendor##_(leaves_column_side);                                 \
        nk_shapes_warp_sync_##vendor##_();                                                                             \
        /* The subtree and the nodes between it and its landing trade places within one span */                        \
        int const lands_before = landing <= subtree_start;                                                             \
        nk_u32_t const subtree_end = subtree_start + moved;                                                            \
        nk_u32_t const span_start = lands_before ? landing : subtree_start;                                            \
        nk_u32_t const span_end = lands_before ? subtree_end : landing;                                                \
        for (nk_u32_t at = span_start + lane; at < span_end; at += team) spare[at] = order[at];                        \
        nk_shapes_warp_sync_##vendor##_();                                                                             \
        /* The subtree's new preorder runs up the path, each node's old range less its child's */                      \
        nk_i64_t const shift = leaves_column_side ? -entering_cost : entering_cost;                                    \
        nk_u32_t written = lands_before ? landing : landing - moved;                                                   \
        for (nk_u32_t index = 0; index != path; ++index) {                                                             \
            nk_u32_t const start = segments[2 * index], end = segments[2 * index + 1];                                 \
            nk_u32_t const hole_start = index ? segments[2 * index - 2] : end;                                         \
            nk_u32_t const hole_end = index ? segments[2 * index - 1] : end;                                           \
            for (int piece = 0; piece != 2; ++piece) {                                                                 \
                nk_u32_t const from = piece ? hole_end : start, until = piece ? end : hole_start;                      \
                for (nk_u32_t offset = lane; offset < until - from; offset += team) {                                  \
                    nk_u32_t const node = spare[from + offset];                                                        \
                    order[written + offset] = node, position[node] = written + offset;                                 \
                    network->fixed_tree_potentials[node] += shift;                                                     \
                }                                                                                                      \
                written += until - from;                                                                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_u32_t const rest_start = lands_before ? landing : subtree_end;                                              \
        nk_u32_t const rest_end = lands_before ? subtree_start : landing;                                              \
        nk_u32_t const rest_target = lands_before ? landing + moved : subtree_start;                                   \
        for (nk_u32_t at = rest_start + lane; at < rest_end; at += team) {                                             \
            nk_u32_t const node = spare[at];                                                                           \
            order[rest_target + at - rest_start] = node, position[node] = rest_target + at - rest_start;               \
        }                                                                                                              \
        nk_shapes_warp_sync_##vendor##_();                                                                             \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_simplex_f16_##vendor##_(                                                             \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, unsigned *parity) {              \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_i64_t const tolerance = network->fixed_tolerance;                                                           \
        nk_size_t block = 10, cursor = 0;                                                                              \
        while (block * block < arcs) ++block;                                                                          \
        if (thread == 0) nk_shapes_tree_potentials_f16_simt_(network, points);                                         \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;;) {                                                                                                     \
            nk_size_t entering = arcs;                                                                                 \
            for (nk_size_t scanned = 0; scanned < arcs;) {                                                             \
                nk_size_t const count = arcs - scanned < block ? arcs - scanned : block;                               \
                nk_i64_t value = -tolerance;                                                                           \
                nk_u32_t index = no_node;                                                                              \
                nk_shapes_price_block_f16_simt_(network, points, cursor, count, &value, &index);                       \
                nk_shapes_team_argmin_i64_##vendor##_(network, &value, &index, parity);                                \
                nk_size_t const block_start = cursor;                                                                  \
                cursor += count, cursor = cursor >= arcs ? cursor - arcs : cursor;                                     \
                scanned += count;                                                                                      \
                if (!(value < -tolerance)) continue;                                                                   \
                /* Keyed by offset, the least's own standing when no earlier arc ties */                               \
                nk_i64_t const tie_cost = value + tolerance;                                                           \
                nk_size_t offset = thread;                                                                             \
                while (offset < index &&                                                                               \
                       !(nk_shapes_reduced_cost_f16_simt_(network, points, block_start, offset) < tie_cost))           \
                    offset += team;                                                                                    \
                nk_i64_t tied_key = offset < index ? (nk_i64_t)offset : NUMKONG_I64_MAX;                               \
                nk_u32_t tied = offset < index ? (nk_u32_t)offset : index;                                             \
                nk_shapes_team_argmin_i64_##vendor##_(network, &tied_key, &tied, parity);                              \
                entering = block_start + tied;                                                                         \
                entering = entering >= arcs ? entering - arcs : entering;                                              \
                break;                                                                                                 \
            }                                                                                                          \
            if (entering == arcs) break;                                                                               \
            nk_u32_t const row = (nk_u32_t)(entering / columns), column = (nk_u32_t)(entering % columns);              \
            /* A wider team's thread 0 shifts potentials before a barrier, so only it reads them */                    \
            nk_i64_t const entering_cost = !network->team_values || thread == 0                                        \
                                               ? nk_shapes_reduced_cost_f16_simt_(network, points, entering, 0)        \
                                               : 0;                                                                    \
            nk_shapes_tree_pivot_f16_##vendor##_(network, row, column, entering_cost);                                 \
        }                                                                                                              \
        if (thread == 0) nk_shapes_tree_plan_simt_(network);                                                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_flip_f16_##vendor##_(                                                 \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t *points, nk_f16_t const *column_axes,           \
        nk_size_t axis_stride, int flip, nk_f32_t *best, nk_f32_t *best_rotation, nk_u32_t *saved_plan,                \
        unsigned *parity) {                                                                                            \
        nk_f32_t current[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
        current[0] = (flip & 1) ? -1 : 1, current[4] = (flip & 2) ? -1 : 1, current[8] = (flip & 4) ? -1 : 1;          \
        nk_f32_t const flip_determinant = current[0] * current[4] * current[8];                                        \
        *best = NUMKONG_F32_INF;                                                                                       \
        for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                     \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) {                                                                         \
            nk_shapes_tree_northwest_simt_(network);                                                                   \
            if (!network->team_values) nk_shapes_tree_order_simt_(network);                                            \
        }                                                                                                              \
        for (int round = 0;; ++round) {                                                                                \
            nk_shapes_rotate_columns_f16_##vendor##_(network, points, column_axes, axis_stride, network->columns,      \
                                                     current);                                                         \
            if (simplex) nk_shapes_simplex_f16_##vendor##_(network, points, parity);                                   \
            /* A path to no column, as no open column is left to reach, ends the flip unimproved */                    \
            else if (!nk_shapes_transport_f16_##vendor##_(network, points, round == 0, parity)) return;                \
            nk_f32_t cross_covariance[9];                                                                              \
            nk_f32_t const cost = nk_shapes_plan_moments_f16_##vendor##_(network, points, column_axes, axis_stride,    \
                                                                         cross_covariance);                            \
            if (!(cost < *best)) return;                                                                               \
            *best = cost;                                                                                              \
            for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                 \
            if (saved_plan) nk_shapes_network_save_##vendor##_(network, saved_plan);                                   \
            nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];                                                       \
            nk_svd3x3_f32_simt_(cross_covariance, svd_left, svd_diagonal, svd_right);                                  \
            nk_rotation_from_svd_f32_simt_(svd_left, svd_right, current);                                              \
            /* Each start stays among the rotations, or among the reflections, it began with */                        \
            if (nk_det3x3_f32_simt_(current) * flip_determinant < 0) {                                                 \
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];              \
                nk_rotation_from_svd_f32_simt_(svd_left, svd_right, current);                                          \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_seed_gradient_f32_##vendor##_(nk_shapes_network_simt_t *network,                     \
                                                                nk_shapes_potentials_f64_simt_t *potentials,           \
                                                                nk_shapes_gromov_f32_simt_t const *gromov) {           \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const columns = network->columns;                                                                     \
        for (nk_u32_t column = thread; column < columns; column += team) {                                             \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            nk_u32_t best_row = 0;                                                                                     \
            for (nk_u32_t row = 0; row != network->rows; ++row) {                                                      \
                nk_f64_t const cost = nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column);                 \
                if (cost < best) best = cost, best_row = row;                                                          \
            }                                                                                                          \
            potentials->column_potentials[column] = best, network->column_predecessors[column] = best_row;             \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                nk_f64_t const reduced = nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) -             \
                                         potentials->column_potentials[column];                                        \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            potentials->row_potentials[row] = best;                                                                    \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0)                                                                                               \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                nk_u32_t const row = network->column_predecessors[column];                                             \
                nk_f64_t const reduced = nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) -             \
                                         potentials->column_potentials[column] - potentials->row_potentials[row];      \
                nk_u32_t const supply = network->row_supplies[row], demand = network->column_demands[column];          \
                nk_u32_t const amount = supply < demand ? supply : demand;                                             \
                if (!(reduced <= 0) || !amount) continue;                                                              \
                nk_shapes_network_ship_simt_(network, row, column, amount);                                            \
                network->row_supplies[row] -= amount, network->column_demands[column] -= amount;                       \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_reseed_gradient_f32_##vendor##_(nk_shapes_network_simt_t *network,                   \
                                                                  nk_shapes_potentials_f64_simt_t *potentials,         \
                                                                  nk_shapes_gromov_f32_simt_t const *gromov) {         \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        if (thread == 0) nk_shapes_network_index_rows_simt_(network);                                                  \
        /* One thread walks the plan, and an empty queue takes the next unreached root with arcs */                    \
        for (nk_u32_t root = 0, head = 0, tail = 0; thread == 0 && (head != tail || root != rows);) {                  \
            if (head == tail) {                                                                                        \
                if (!network->row_reached_columns[root] && network->row_arcs[root] != no_node)                         \
                    network->row_reached_columns[root] = 1, network->visits[tail++] = root;                            \
                ++root;                                                                                                \
                continue;                                                                                              \
            }                                                                                                          \
            nk_u32_t const node = network->visits[head++];                                                             \
            /* A row node walks its arcs to columns, a column node its arcs to rows */                                 \
            for (nk_u32_t arc = node < rows ? network->row_arcs[node] : no_node; arc != no_node;                       \
                 arc = network->arc_row_next[arc]) {                                                                   \
                nk_u32_t const column = network->arc_columns[arc];                                                     \
                if (network->column_closed[column]) continue;                                                          \
                network->column_closed[column] = 1, network->visits[tail++] = rows + column;                           \
                potentials->column_potentials[column] = nk_shapes_gradient_cost_f32_simt_(gromov, columns, node,       \
                                                                                          column) -                    \
                                                        potentials->row_potentials[node];                              \
            }                                                                                                          \
            for (nk_u32_t column = node - rows, arc = node < rows ? no_node : network->column_arcs[column];            \
                 arc != no_node; arc = network->arc_next[arc]) {                                                       \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (network->row_reached_columns[row]) continue;                                                       \
                network->row_reached_columns[row] = 1, network->visits[tail++] = row;                                  \
                potentials->row_potentials[row] = nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) -    \
                                                  potentials->column_potentials[column];                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < rows; row += team) {                                                         \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                nk_f64_t const reduced = nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) -             \
                                         potentials->column_potentials[column];                                        \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            nk_f64_t const potential = potentials->row_potentials[row];                                                \
            int const undercut = best < potential - potentials->tolerance;                                             \
            network->row_reached_columns[row] = undercut ? 2 : 0;                                                      \
            potentials->row_potentials[row] = best < potential ? best : potential;                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0) nk_shapes_network_drop_rows_simt_(network);                                                   \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_shapes_shortest_path_gradient_f32_##vendor##_(                                          \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, nk_u32_t source, nk_f64_t *nearest, unsigned *parity) {             \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const columns = network->columns;                                                                     \
        nk_f64_t const source_potential = potentials->row_potentials[source];                                          \
        for (nk_u32_t column = thread; column < columns; column += team) {                                             \
            potentials->distances[column] = nk_shapes_gradient_cost_f32_simt_(gromov, columns, source, column) -       \
                                            potentials->column_potentials[column] - source_potential;                  \
            network->column_predecessors[column] = source, network->column_closed[column] = 0;                         \
        }                                                                                                              \
        for (nk_u32_t row = thread; row < network->rows; row += team)                                                  \
            network->row_reached_columns[row] = row == source ? source_marker : no_node;                               \
        for (;;) {                                                                                                     \
            nk_f64_t value = NUMKONG_F64_INF;                                                                          \
            nk_u32_t index = no_node;                                                                                  \
            for (nk_u32_t column = thread; column < columns; column += team)                                           \
                if (!network->column_closed[column] && potentials->distances[column] < value)                          \
                    value = potentials->distances[column], index = column;                                             \
            nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                        \
            if (index == no_node) return no_node;                                                                      \
            if (index % team == thread) network->column_closed[index] = 1;                                             \
            if (network->column_demands[index]) {                                                                      \
                *nearest = value;                                                                                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
                return index;                                                                                          \
            }                                                                                                          \
            for (nk_u32_t arc = network->column_arcs[index]; arc != no_node; arc = network->arc_next[arc]) {           \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (thread == 0 && network->row_reached_columns[row] == no_node)                                       \
                    network->row_reached_columns[row] = index, network->row_reached_arcs[row] = arc;                   \
                nk_shapes_relax_row_gradient_f32_simt_(network, potentials, gromov, row, value);                       \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The transport plan of least cost −G, the vertex of a Frank-Wolfe step. Tells whether every                    \
     *  path reached a column. */                                                                                      \
    NUMKONG_DEVICE int nk_shapes_transport_gradient_f32_##vendor##_(                                                   \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, int first, unsigned *parity) {                                      \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        if (first) nk_shapes_seed_gradient_f32_##vendor##_(network, potentials, gromov);                               \
        else nk_shapes_reseed_gradient_f32_##vendor##_(network, potentials, gromov);                                   \
        for (nk_u32_t source = 0; source != network->rows; ++source)                                                   \
            while (network->row_supplies[source]) {                                                                    \
                nk_f64_t nearest;                                                                                      \
                nk_u32_t const sink = nk_shapes_shortest_path_gradient_f32_##vendor##_(network, potentials, gromov,    \
                                                                                       source, &nearest, parity);      \
                if (sink == no_node) return 0;                                                                         \
                nk_shapes_network_lift_f32_##vendor##_(network, potentials, nearest);                                  \
                if (network->thread == 0) nk_shapes_network_augment_simt_(network, source, sink);                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
            }                                                                                                          \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The Frank-Wolfe vertex by the serial network simplex over the costs −G, team-priced. */                         \
    NUMKONG_DEVICE void nk_shapes_simplex_gradient_f32_##vendor##_(                                                    \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, unsigned *parity) {                                                 \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_f64_t const tolerance = potentials->tolerance;                                                              \
        nk_size_t block = 10, cursor = 0;                                                                              \
        while (block * block < arcs) ++block;                                                                          \
        if (thread == 0) nk_shapes_tree_potentials_gradient_f32_simt_(network, potentials, gromov);                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;;) {                                                                                                     \
            nk_size_t entering = arcs;                                                                                 \
            for (nk_size_t scanned = 0; scanned < arcs;) {                                                             \
                nk_size_t const count = arcs - scanned < block ? arcs - scanned : block;                               \
                nk_f64_t value = -tolerance;                                                                           \
                nk_u32_t index = no_node;                                                                              \
                nk_shapes_price_block_gradient_f32_simt_(network, potentials, gromov, cursor, count, &value, &index);  \
                nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                    \
                nk_size_t const block_start = cursor;                                                                  \
                cursor += count, cursor = cursor >= arcs ? cursor - arcs : cursor;                                     \
                scanned += count;                                                                                      \
                if (!(value < -tolerance)) continue;                                                                   \
                /* Keyed by offset, the least's own standing when no earlier arc ties */                               \
                nk_f64_t const tie_cost = value + tolerance;                                                           \
                nk_size_t offset = thread;                                                                             \
                while (offset < index && !(nk_shapes_reduced_cost_gradient_f32_simt_(network, potentials, gromov,      \
                                                                                     block_start, offset) < tie_cost)) \
                    offset += team;                                                                                    \
                nk_f64_t tied_key = offset < index ? (nk_f64_t)offset : NUMKONG_F64_INF;                               \
                nk_u32_t tied = offset < index ? (nk_u32_t)offset : index;                                             \
                nk_shapes_team_argmin_##vendor##_(network, &tied_key, &tied, parity);                                  \
                entering = block_start + tied;                                                                         \
                entering = entering >= arcs ? entering - arcs : entering;                                              \
                break;                                                                                                 \
            }                                                                                                          \
            if (entering == arcs) break;                                                                               \
            if (thread == 0) {                                                                                         \
                nk_u32_t const row = (nk_u32_t)(entering / columns), column = (nk_u32_t)(entering % columns);          \
                nk_shapes_tree_pivot_f32_simt_(network, potentials, row, column,                                       \
                                               nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) -       \
                                                   potentials->tree_potentials[row] +                                  \
                                                   potentials->tree_potentials[rows + column]);                        \
            }                                                                                                          \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
        }                                                                                                              \
        if (thread == 0) nk_shapes_tree_plan_simt_(network);                                                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Dx × V × Dy into @c vertex_gradient for the plan V in @p network : first V × Dy into                         \
     *  @c products from the arcs, then the product by the symmetric Dx, each thread a 4 × 4                          \
     *  tile. */                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_vertex_gradient_f32_##vendor##_(nk_shapes_network_simt_t const *network,             \
                                                                  nk_shapes_gromov_f32_simt_t *gromov) {               \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)rows * columns);                                                   \
        for (nk_size_t cell = thread; cell < (nk_size_t)rows * columns; cell += team) gromov->products[cell] = 0;      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = thread; column < columns; column += team)                                               \
            for (nk_u32_t arc_column = 0; arc_column != columns; ++arc_column)                                         \
                for (nk_u32_t arc = network->column_arcs[arc_column]; arc != no_node; arc = network->arc_next[arc]) {  \
                    nk_f64_t const weight = (nk_f64_t)network->arc_flows[arc] / mass;                                  \
                    gromov->products[(nk_size_t)network->arc_rows[arc] * columns + column] +=                          \
                        weight * gromov->column_distances[(nk_size_t)arc_column * columns + column];                   \
                }                                                                                                      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u32_t const tile_rows = (nk_u32_t)nk_size_divide_round_up_(rows, 4),                                        \
                       tile_columns = (nk_u32_t)nk_size_divide_round_up_(columns, 4);                                  \
        for (nk_u32_t tile = thread; tile < tile_rows * tile_columns; tile += team) {                                  \
            nk_u32_t const row_begin = tile / tile_columns * 4, column_begin = tile % tile_columns * 4;                \
            nk_f64_t sums[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};                            \
            for (nk_u32_t inner = 0; inner != rows; ++inner) {                                                         \
                nk_f64_t left[4], right[4];                                                                            \
                for (int lane = 0; lane != 4; ++lane) {                                                                \
                    left[lane] = row_begin + lane < rows                                                               \
                                     ? gromov->row_distances[(nk_size_t)inner * rows + row_begin + lane]               \
                                     : 0;                                                                              \
                    right[lane] = column_begin + lane < columns                                                        \
                                      ? gromov->products[(nk_size_t)inner * columns + column_begin + lane]             \
                                      : 0;                                                                             \
                }                                                                                                      \
                for (int cell = 0; cell != 16; ++cell) sums[cell / 4][cell % 4] += left[cell / 4] * right[cell % 4];   \
            }                                                                                                          \
            for (int cell = 0; cell != 16; ++cell) {                                                                   \
                nk_u32_t const row = row_begin + cell / 4, column = column_begin + cell % 4;                           \
                if (row < rows && column < columns)                                                                    \
                    gromov->vertex_gradient[(nk_size_t)row * columns + column] = sums[cell / 4][cell % 4];             \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* ⟨G, P⟩ over the dense plan and gradient, the same in every thread. */                                           \
    NUMKONG_DEVICE nk_f64_t nk_shapes_plan_score_f32_##vendor##_(nk_shapes_network_simt_t *network,                    \
                                                                 nk_shapes_gromov_f32_simt_t const *gromov) {          \
        nk_f64_t score[1] = {0};                                                                                       \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * network->columns;                     \
             cell += network->team)                                                                                    \
            score[0] += gromov->gradient[cell] * gromov->plan[cell];                                                   \
        nk_shapes_team_sum_f64_##vendor##_(network, score, 1);                                                         \
        return score[0];                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ G × w and Σ G_vertex × w over the vertex's arcs, the line search's score and curvature. */                    \
    NUMKONG_DEVICE void nk_shapes_vertex_scores_f32_##vendor##_(                                                       \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f32_simt_t const *gromov, nk_f64_t *scores) {              \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)network->rows * columns);                                          \
        scores[0] = 0, scores[1] = 0;                                                                                  \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_size_t const cell = (nk_size_t)network->arc_rows[arc] * columns + column;                           \
                nk_f64_t const weight = (nk_f64_t)network->arc_flows[arc] / mass;                                      \
                scores[0] += gromov->gradient[cell] * weight, scores[1] += gromov->vertex_gradient[cell] * weight;     \
            }                                                                                                          \
        nk_shapes_team_sum_f64_##vendor##_(network, scores, 2);                                                        \
    }                                                                                                                  \
                                                                                                                       \
    /* Moves the plan and its gradient a Frank-Wolfe @p step toward the vertex in @p network . */                      \
    NUMKONG_DEVICE void nk_shapes_plan_step_f32_##vendor##_(nk_shapes_network_simt_t const *network,                   \
                                                            nk_shapes_gromov_f32_simt_t *gromov, nk_f64_t step) {      \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t const keep = 1 - step, mass = (nk_f64_t)((nk_size_t)network->rows * columns);                         \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * columns; cell += network->team)       \
            gromov->plan[cell] *= keep,                                                                                \
                gromov->gradient[cell] = keep * gromov->gradient[cell] + step * gromov->vertex_gradient[cell];         \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] +=                                  \
                    step * ((nk_f64_t)network->arc_flows[arc] / mass);                                                 \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The product plan and its gradient, the outer product of the two matrices' row sums. */                          \
    NUMKONG_DEVICE void nk_shapes_product_start_f32_##vendor##_(nk_shapes_network_simt_t const *network,               \
                                                                nk_shapes_gromov_f32_simt_t *gromov) {                 \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)rows * columns);                                                   \
        /* The vertex gradient holds the column sums until the steps need it */                                        \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f64_t column_sum = 0;                                                                                   \
            for (nk_u32_t other = 0; other != columns; ++other)                                                        \
                column_sum += gromov->column_distances[(nk_size_t)other * columns + column];                           \
            gromov->vertex_gradient[column] = column_sum;                                                              \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = network->thread; row < rows; row += network->team) {                                       \
            nk_f64_t row_sum = 0;                                                                                      \
            for (nk_u32_t other = 0; other != rows; ++other)                                                           \
                row_sum += gromov->row_distances[(nk_size_t)row * rows + other];                                       \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                gromov->plan[(nk_size_t)row * columns + column] = 1 / mass;                                            \
                gromov->gradient[(nk_size_t)row * columns + column] = row_sum * gromov->vertex_gradient[column] /      \
                                                                      mass;                                            \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Starts from the plan in @p network : its dense copy and its gradient. */                                        \
    NUMKONG_DEVICE void nk_shapes_plan_start_f32_##vendor##_(nk_shapes_network_simt_t const *network,                  \
                                                             nk_shapes_gromov_f32_simt_t *gromov) {                    \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)network->rows * columns);                                          \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * columns; cell += network->team)       \
            gromov->plan[cell] = 0;                                                                                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] =                                   \
                    (nk_f64_t)network->arc_flows[arc] / mass;                                                          \
        nk_shapes_vertex_gradient_f32_##vendor##_(network, gromov);                                                    \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * columns; cell += network->team)       \
            gromov->gradient[cell] = gromov->vertex_gradient[cell];                                                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Loads a plan the team's save left at @p saved into the emptied @p network . */                                  \
    NUMKONG_DEVICE void nk_shapes_network_load_##vendor##_(nk_shapes_network_simt_t *network, nk_u32_t const *saved,   \
                                                           nk_u32_t saved_arcs) {                                      \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (network->thread == 0)                                                                                      \
            for (nk_u32_t arc = 0; arc != saved_arcs; ++arc) {                                                         \
                nk_u32_t const flow = saved[2 * saved_arcs + arc];                                                     \
                if (!flow) continue;                                                                                   \
                nk_u32_t const row = saved[arc], column = saved[saved_arcs + arc];                                     \
                nk_shapes_network_ship_simt_(network, row, column, flow);                                              \
                network->row_supplies[row] -= flow, network->column_demands[column] -= flow;                           \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Frank-Wolfe from the start already in @p gromov : up to 32 steps toward exact transport                         \
     *  vertices with closed-form line searches, until the gap in loss units is within the network's                   \
     *  tolerance, as the serial solver takes them. Returns ⟨G, P⟩, or NaN once a path reaches                     \
     *  none. */                                                                                                       \
    NUMKONG_DEVICE nk_f64_t nk_shapes_frank_wolfe_f32_##vendor##_(                                                     \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t *gromov, unsigned *parity) {                                                       \
        nk_f64_t plan_score = nk_shapes_plan_score_f32_##vendor##_(network, gromov);                                   \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) nk_shapes_tree_northwest_simt_(network);                                  \
        for (int step_index = 0; step_index != 32; ++step_index) {                                                     \
            if (simplex) nk_shapes_simplex_gradient_f32_##vendor##_(network, potentials, gromov, parity);              \
            else if (!nk_shapes_transport_gradient_f32_##vendor##_(network, potentials, gromov, step_index == 0,       \
                                                                   parity))                                            \
                return nk_f64_nan_();                                                                                  \
            nk_shapes_vertex_gradient_f32_##vendor##_(network, gromov);                                                \
            nk_f64_t scores[2];                                                                                        \
            nk_shapes_vertex_scores_f32_##vendor##_(network, gromov, scores);                                          \
            if (4 * (scores[0] - plan_score) <= potentials->tolerance) break;                                          \
            nk_f64_t const slope = scores[0] - plan_score;                                                             \
            nk_f64_t const curvature = scores[1] - 2 * scores[0] + plan_score;                                         \
            nk_f64_t const quadratic = -2 * curvature, linear = -4 * slope;                                            \
            nk_f64_t step = quadratic + linear < 0 ? 1 : 0;                                                            \
            if (quadratic > 0) {                                                                                       \
                step = -linear / (2 * quadratic);                                                                      \
                step = step < 0 ? 0 : step > 1 ? 1 : step;                                                             \
            }                                                                                                          \
            if (step == 0) break;                                                                                      \
            nk_shapes_plan_step_f32_##vendor##_(network, gromov, step);                                                \
            plan_score = nk_shapes_plan_score_f32_##vendor##_(network, gromov);                                        \
        }                                                                                                              \
        return plan_score;                                                                                             \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ Dᵢⱼ² / count² of one cloud's distances, the same in every thread. */                                          \
    NUMKONG_DEVICE nk_f64_t nk_shapes_distance_spread_f32_##vendor##_(nk_shapes_network_simt_t *network,               \
                                                                      nk_f64_t const *distances, nk_u32_t count) {     \
        nk_f64_t spread[1] = {0};                                                                                      \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team)                 \
            spread[0] += distances[cell] * distances[cell];                                                            \
        nk_shapes_team_sum_f64_##vendor##_(network, spread, 1);                                                        \
        return spread[0] / (nk_f64_t)((nk_size_t)count * count);                                                       \
    }                                                                                                                  \
                                                                                                                       \
    /* The distances within a cloud of f32 points, as @c nk_shapes_distances_f64_serial_ sums                          \
     *  them, times @p factor , the power of two moving them onto the pair's unit. */                                  \
    NUMKONG_DEVICE void nk_shapes_distances_f32_##vendor##_(nk_shapes_network_simt_t const *network,                   \
                                                            nk_f32_t const *axes, nk_size_t axis_stride,               \
                                                            nk_u32_t count, nk_f64_t factor, nk_f64_t *distances) {    \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team) {               \
            nk_size_t const first = cell / count, second = cell % count;                                               \
            nk_f64_t const delta_x = (nk_f64_t)axes[first] - (nk_f64_t)axes[second];                                   \
            nk_f64_t const delta_y = (nk_f64_t)axes[axis_stride + first] - (nk_f64_t)axes[axis_stride + second];       \
            nk_f64_t const delta_z = (nk_f64_t)axes[2 * axis_stride + first] -                                         \
                                     (nk_f64_t)axes[2 * axis_stride + second];                                         \
            distances[cell] = factor * nk_sqrt_f64_simt_(__dadd_rn(                                                    \
                                           __dadd_rn(__dmul_rn(delta_x, delta_x), __dmul_rn(delta_y, delta_y)),        \
                                           __dmul_rn(delta_z, delta_z)));                                              \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The orthogonal Procrustes fit of the dense plan over f32 points, in F64 with the                                \
     *  determinant's sign moved into V, as the serial fit takes it. Left in @p fit in every                           \
     *  thread. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_plan_fit_f32_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f32_simt_t const *gromov, nk_f32_t const *row_axes,        \
        nk_size_t row_stride, nk_f32_t const *column_axes, nk_size_t column_stride, nk_f64_t *fit) {                   \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};                                                                \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f64_t const column_point[3] = {column_axes[column], column_axes[column_stride + column],                \
                                              column_axes[2 * column_stride + column]};                                \
            for (nk_u32_t row = 0; row != rows; ++row) {                                                               \
                nk_f64_t const weight = gromov->plan[(nk_size_t)row * columns + column];                               \
                nk_f64_t const row_point[3] = {row_axes[row], row_axes[row_stride + row],                              \
                                               row_axes[2 * row_stride + row]};                                        \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] += weight * column_point[axes / 3] * row_point[axes % 3];                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f64_##vendor##_(network, sums, 9);                                                          \
        nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];                                                           \
        nk_svd3x3_f64_simt_(sums, svd_left, svd_diagonal, svd_right);                                                  \
        /* The McAdams factors are proper, so det H's sign moves into V to fit over O(3) */                            \
        if (nk_det3x3_f64_simt_(sums) < 0)                                                                             \
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];                  \
        nk_rotation_from_svd_f64_simt_(svd_left, svd_right, fit);                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The distances within a cloud of f16 points at @p distance_scale , rounded to integers. */                       \
    NUMKONG_DEVICE void nk_shapes_distances_f16_##vendor##_(                                                           \
        nk_shapes_network_simt_t const *network, nk_f16_t const *axes, nk_size_t axis_stride, nk_u32_t count,          \
        nk_f32_t distance_scale, nk_u32_t *distances) {                                                                \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team) {               \
            nk_size_t const first = cell / count, second = cell % count;                                               \
            nk_f32_t first_x, first_y, first_z, second_x, second_y, second_z;                                          \
            nk_f16_to_f32_simt_(axes + first, &first_x);                                                               \
            nk_f16_to_f32_simt_(axes + axis_stride + first, &first_y);                                                 \
            nk_f16_to_f32_simt_(axes + 2 * axis_stride + first, &first_z);                                             \
            nk_f16_to_f32_simt_(axes + second, &second_x);                                                             \
            nk_f16_to_f32_simt_(axes + axis_stride + second, &second_y);                                               \
            nk_f16_to_f32_simt_(axes + 2 * axis_stride + second, &second_z);                                           \
            nk_f32_t const delta_x = first_x - second_x, delta_y = first_y - second_y, delta_z = first_z - second_z;   \
            nk_f32_t const squares = __fadd_rn(__fadd_rn(__fmul_rn(delta_x, delta_x), __fmul_rn(delta_y, delta_y)),    \
                                               __fmul_rn(delta_z, delta_z));                                           \
            distances[cell] = __float2uint_rn(__fsqrt_rn(squares) * distance_scale);                                   \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ Dᵢⱼ² / count² of one cloud's fixed-point distances, the same in every thread. */                              \
    NUMKONG_DEVICE nk_i64_t nk_shapes_distance_spread_f16_##vendor##_(nk_shapes_network_simt_t *network,               \
                                                                      nk_u32_t const *distances, nk_u32_t count) {     \
        nk_i64_t spread[1] = {0};                                                                                      \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team)                 \
            spread[0] += (nk_i64_t)distances[cell] * distances[cell];                                                  \
        nk_shapes_team_sum_i64_##vendor##_(network, spread, 1);                                                        \
        return spread[0] / ((nk_i64_t)count * count);                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Dx × V × Dy into @p target for the plan V in @p network , in sums of flow × Dx × Dy: V × Dy                \
     *  into @c products from the arcs first, then its product by the symmetric Dx, 4 × 4 per                         \
     *  thread. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_distance_gradient_f16_##vendor##_(                                                   \
        nk_shapes_network_simt_t const *network, nk_shapes_gromov_f16_simt_t const *gromov, nk_i64_t *target) {        \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_size_t cell = thread; cell < (nk_size_t)rows * columns; cell += team) gromov->products[cell] = 0;      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = thread; column < columns; column += team)                                               \
            for (nk_u32_t arc_column = 0; arc_column != columns; ++arc_column)                                         \
                for (nk_u32_t arc = network->column_arcs[arc_column]; arc != no_node; arc = network->arc_next[arc])    \
                    gromov->products[(nk_size_t)network->arc_rows[arc] * columns + column] +=                          \
                        (nk_i64_t)network->arc_flows[arc] *                                                            \
                        gromov->column_distances[(nk_size_t)arc_column * columns + column];                            \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u32_t const tile_rows = (nk_u32_t)nk_size_divide_round_up_(rows, 4),                                        \
                       tile_columns = (nk_u32_t)nk_size_divide_round_up_(columns, 4);                                  \
        for (nk_u32_t tile = thread; tile < tile_rows * tile_columns; tile += team) {                                  \
            nk_u32_t const row_begin = tile / tile_columns * 4, column_begin = tile % tile_columns * 4;                \
            nk_i64_t sums[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};                            \
            for (nk_u32_t inner = 0; inner != rows; ++inner) {                                                         \
                nk_i64_t left[4], right[4];                                                                            \
                for (int lane = 0; lane != 4; ++lane) {                                                                \
                    left[lane] = row_begin + lane < rows                                                               \
                                     ? gromov->row_distances[(nk_size_t)inner * rows + row_begin + lane]               \
                                     : 0;                                                                              \
                    right[lane] = column_begin + lane < columns                                                        \
                                      ? gromov->products[(nk_size_t)inner * columns + column_begin + lane]             \
                                      : 0;                                                                             \
                }                                                                                                      \
                for (int cell = 0; cell != 16; ++cell) sums[cell / 4][cell % 4] += left[cell / 4] * right[cell % 4];   \
            }                                                                                                          \
            for (int cell = 0; cell != 16; ++cell) {                                                                   \
                nk_u32_t const row = row_begin + cell / 4, column = column_begin + cell % 4;                           \
                if (row < rows && column < columns)                                                                    \
                    target[(nk_size_t)row * columns + column] = sums[cell / 4][cell % 4];                              \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ flow × G and Σ flow × G_vertex over the arcs in @p network , on the transport's shifted                   \
     *  scale, the line search's score and curvature, the same in every thread. */                                     \
    NUMKONG_DEVICE void nk_shapes_vertex_scores_f16_##vendor##_(                                                       \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f16_simt_t const *gromov, nk_i64_t *scores) {              \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        int const shift = network->gradient_shift;                                                                     \
        scores[0] = 0, scores[1] = 0;                                                                                  \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_size_t const cell = (nk_size_t)network->arc_rows[arc] * columns + column;                           \
                nk_i64_t const flow = network->arc_flows[arc];                                                         \
                scores[0] += flow * (gromov->gradient[cell] >> shift);                                                 \
                scores[1] += flow * (gromov->vertex_gradient[cell] >> shift);                                          \
            }                                                                                                          \
        nk_shapes_team_sum_i64_##vendor##_(network, scores, 2);                                                        \
    }                                                                                                                  \
                                                                                                                       \
    /* Moves the gradient and the dense plan a Frank-Wolfe step of @p step_fraction / 2³² toward the                 \
     *  vertex in @p network , returning the moved ⟨G, P⟩. ⟨V, G⟩ = ⟨P, Gᵥ⟩, as Dx and Dy are            \
     *  symmetric, so the score needs no sum over the cells. */                                                        \
    NUMKONG_DEVICE nk_i64_t nk_shapes_plan_step_f16_##vendor##_(                                                       \
        nk_shapes_network_simt_t const *network, nk_shapes_gromov_f16_simt_t *gromov, nk_u64_t step_fraction,          \
        nk_i64_t plan_score, nk_i64_t const *scores) {                                                                 \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_size_t const cells = (nk_size_t)network->rows * columns;                                                    \
        nk_u64_t const keep_fraction = (1ull << 32) - step_fraction;                                                   \
        nk_f32_t const keep = (nk_f32_t)keep_fraction * 0x1p-32f, step = (nk_f32_t)step_fraction * 0x1p-32f;           \
        for (nk_size_t cell = network->thread; cell < cells; cell += network->team)                                    \
            gromov->gradient[cell] = (nk_i64_t)(nk_shapes_mix_simt_((nk_u64_t)gromov->gradient[cell], keep_fraction) + \
                                                nk_shapes_mix_simt_((nk_u64_t)gromov->vertex_gradient[cell],           \
                                                                    step_fraction)),                                   \
            gromov->plan[cell] *= keep;                                                                                \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] +=                                  \
                    step * ((nk_f32_t)network->arc_flows[arc] / (nk_f32_t)cells);                                      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u64_t const towards = nk_shapes_mix_simt_((nk_u64_t)plan_score, keep_fraction) +                            \
                                 nk_shapes_mix_simt_((nk_u64_t)scores[0], step_fraction);                              \
        nk_u64_t const away = nk_shapes_mix_simt_((nk_u64_t)scores[0], keep_fraction) +                                \
                              nk_shapes_mix_simt_((nk_u64_t)scores[1], step_fraction);                                 \
        return (nk_i64_t)(nk_shapes_mix_simt_(towards, keep_fraction) + nk_shapes_mix_simt_(away, step_fraction));     \
    }                                                                                                                  \
                                                                                                                       \
    /* The product plan, whose gradient is the outer product of the two matrices' row sums,                            \
     *  returning its ⟨G, P⟩. */                                                                                   \
    NUMKONG_DEVICE nk_i64_t nk_shapes_product_start_f16_##vendor##_(nk_shapes_network_simt_t *network,                 \
                                                                    nk_shapes_gromov_f16_simt_t *gromov) {             \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f32_t const weight = 1.0f / (nk_f32_t)((nk_size_t)rows * columns);                                          \
        /* The products hold the column sums until the steps need them */                                              \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_i64_t column_sum = 0;                                                                                   \
            for (nk_u32_t other = 0; other != columns; ++other)                                                        \
                column_sum += gromov->column_distances[(nk_size_t)other * columns + column];                           \
            gromov->products[column] = column_sum;                                                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_i64_t score[1] = {0};                                                                                       \
        for (nk_u32_t row = network->thread; row < rows; row += network->team) {                                       \
            nk_i64_t row_sum = 0;                                                                                      \
            for (nk_u32_t other = 0; other != rows; ++other)                                                           \
                row_sum += gromov->row_distances[(nk_size_t)row * rows + other];                                       \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                nk_i64_t const gradient = row_sum * gromov->products[column];                                          \
                gromov->plan[(nk_size_t)row * columns + column] = weight;                                              \
                gromov->gradient[(nk_size_t)row * columns + column] = gradient;                                        \
                score[0] += gradient >> network->gradient_shift;                                                       \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_i64_##vendor##_(network, score, 1);                                                         \
        return score[0];                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Starts from the plan in @p network : its dense copy and its gradient, returning its ⟨G,                       \
     *  P⟩. */                                                                                                       \
    NUMKONG_DEVICE nk_i64_t nk_shapes_plan_start_f16_##vendor##_(nk_shapes_network_simt_t *network,                    \
                                                                 nk_shapes_gromov_f16_simt_t *gromov) {                \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_size_t const cells = (nk_size_t)network->rows * columns;                                                    \
        for (nk_size_t cell = network->thread; cell < cells; cell += network->team) gromov->plan[cell] = 0;            \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] =                                   \
                    (nk_f32_t)network->arc_flows[arc] / (nk_f32_t)cells;                                               \
        nk_shapes_distance_gradient_f16_##vendor##_(network, gromov, gromov->gradient);                                \
        nk_i64_t scores[2];                                                                                            \
        nk_shapes_vertex_scores_f16_##vendor##_(network, gromov, scores);                                              \
        return scores[0];                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Frank-Wolfe from the start already in @p gromov , of ⟨G, P⟩ @p plan_score : up to 32 steps                  \
     *  toward exact transport vertices with closed-form line searches, until the gap is within the                    \
     *  pair's tolerance, as the serial solver takes them. Leaves the last ⟨G, P⟩ in @p plan_score ,               \
     *  and tells whether every path reached a column. */                                                              \
    NUMKONG_DEVICE int nk_shapes_frank_wolfe_f16_##vendor##_(nk_shapes_network_simt_t *network,                        \
                                                             nk_shapes_gromov_f16_simt_t *gromov,                      \
                                                             nk_i64_t *plan_score, unsigned *parity) {                 \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) {                                                                         \
            nk_shapes_tree_northwest_simt_(network);                                                                   \
            if (!network->team_values) nk_shapes_tree_order_simt_(network);                                            \
        }                                                                                                              \
        for (int step_index = 0; step_index != 32; ++step_index) {                                                     \
            if (simplex) nk_shapes_simplex_f16_##vendor##_(network, NUMKONG_NULL, parity);                             \
            else if (!nk_shapes_transport_f16_##vendor##_(network, NUMKONG_NULL, step_index == 0, parity)) return 0;   \
            nk_shapes_distance_gradient_f16_##vendor##_(network, gromov, gromov->vertex_gradient);                     \
            nk_i64_t scores[2];                                                                                        \
            nk_shapes_vertex_scores_f16_##vendor##_(network, gromov, scores);                                          \
            nk_f32_t const slope = (nk_f32_t)(scores[0] - *plan_score);                                                \
            if (4 * slope <= gromov->gap_tolerance) break;                                                             \
            nk_f32_t const curvature = (nk_f32_t)(scores[1] - 2 * scores[0] + *plan_score);                            \
            nk_f32_t const quadratic = -2 * curvature, linear = -4 * slope;                                            \
            nk_f32_t step = quadratic + linear < 0 ? 1 : 0;                                                            \
            if (quadratic > 0) {                                                                                       \
                step = -linear / (2 * quadratic);                                                                      \
                step = step < 0 ? 0 : step > 1 ? 1 : step;                                                             \
            }                                                                                                          \
            nk_u64_t const step_fraction = (nk_u64_t)(step * 0x1p32f);                                                 \
            if (!step_fraction) break;                                                                                 \
            *plan_score = nk_shapes_plan_step_f16_##vendor##_(network, gromov, step_fraction, *plan_score, scores);    \
        }                                                                                                              \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The orthogonal Procrustes fit of the dense plan over f16 points, in F32 with the                                \
     *  determinant's sign moved into V, as the serial fit takes it. Left in @p fit in every                           \
     *  thread. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_plan_fit_f16_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f16_simt_t const *gromov, nk_f16_t const *row_axes,        \
        nk_size_t row_stride, nk_f16_t const *column_axes, nk_size_t column_stride, nk_f32_t *fit) {                   \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f32_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};                                                                \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f32_t column_point[3];                                                                                  \
            nk_f16_to_f32_simt_(column_axes + column, &column_point[0]);                                               \
            nk_f16_to_f32_simt_(column_axes + column_stride + column, &column_point[1]);                               \
            nk_f16_to_f32_simt_(column_axes + 2 * column_stride + column, &column_point[2]);                           \
            for (nk_u32_t row = 0; row != rows; ++row) {                                                               \
                nk_f32_t const weight = gromov->plan[(nk_size_t)row * columns + column];                               \
                nk_f32_t row_point[3];                                                                                 \
                nk_f16_to_f32_simt_(row_axes + row, &row_point[0]);                                                    \
                nk_f16_to_f32_simt_(row_axes + row_stride + row, &row_point[1]);                                       \
                nk_f16_to_f32_simt_(row_axes + 2 * row_stride + row, &row_point[2]);                                   \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] += weight * column_point[axes / 3] * row_point[axes % 3];                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f32_##vendor##_(network, sums, 9);                                                          \
        nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];                                                           \
        nk_svd3x3_f32_simt_(sums, svd_left, svd_diagonal, svd_right);                                                  \
        /* The McAdams factors are proper, so det H's sign moves into V to fit over O(3) */                            \
        if (nk_det3x3_f32_simt_(sums) < 0)                                                                             \
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];                  \
        nk_rotation_from_svd_f32_simt_(svd_left, svd_right, fit);                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Solves the team's flips of a launch's @p items items, the block's scratch at @p shared and                      \
     *  the team's state at @p state . Wasserstein-Procrustes finishes each pair in its last flip;                     \
     *  for Gromov-Wasserstein, each flip only leaves its record and best plan. */                                     \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_walk_f32_##vendor##_(                                                 \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, nk_size_t items,       \
        void *shared, void *state, int *last) {                                                                        \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t step = team->first;; step += team->count) {                                                     \
            /* Teams of blocks walk their class in step, one-warp blocks take queue items */                           \
            nk_size_t const item = team->region ? step : nk_shapes_next_item_##vendor##_(schedule);                    \
            if (item >= items) break;                                                                                  \
            nk_size_t const slot_index = team->region && schedule->class_slots                                         \
                                             ? schedule->class_slots[item >> 3]                                        \
                                             : nk_shapes_item_slot_simt_(schedule, item >> 3);                         \
            if (slot_index >= schedule->pairs) break;                                                                  \
            nk_size_t const pair = schedule->pair_begin + slot_index;                                                  \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const flip = (int)(item & 7);                                                                          \
            void const *a = schedule->a_packed[pair / schedule->columns];                                              \
            void const *b = schedule->b_packed[pair % schedule->columns];                                              \
            int const swapped = nk_shapes_column_first_f32_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);    \
            nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                 \
            nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;           \
            nk_f64_t cost, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                  \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns) ||                                              \
                !nk_shapes_packs_finite_f32_simt_(row_pack, column_pack))                                              \
                cost = nk_f64_nan_();                                                                                  \
            else if (!rows || !columns) cost = rows == columns ? 0 : NUMKONG_F64_INF;                                  \
            else {                                                                                                     \
                nk_shapes_points_f32_simt_t points;                                                                    \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, sizeof(nk_f64_t), &network);            \
                nk_shapes_points_carve_f32_simt_(state, rows, columns, &points);                                       \
                nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +    \
                                       ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;               \
                nk_shapes_potentials_f64_simt_t potentials;                                                            \
                nk_shapes_potentials_carve_f64_simt_(                                                                  \
                    &network, radii * radii * nk_shapes_transport_tolerance_(nk_f32_k, rows + columns), &potentials);  \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                     \
                nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);            \
                nk_u32_t *saved_plan = schedule->gromov                                                                \
                                           ? (nk_u32_t *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs        \
                                           : NUMKONG_NULL;                                                             \
                nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);              \
                nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes,             \
                                                              column_stride, flip, &cost, rotation, saved_plan,        \
                                                              &parity);                                                \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f32_simt_(slot, nk_shapes_slot_records_simt_k, (nk_u32_t *)slot, flip, 8, cost, rotation, \
                                       last);                                                                          \
            if (*last && !schedule->gromov && threadIdx.x == 0)                                                        \
                nk_wassersteinprocrustes_finish_f32_simt_(schedule, pair,                                              \
                                                          (nk_f64_t *)(slot + nk_shapes_slot_records_simt_k));         \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_walk_f16_##vendor##_(                                                 \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, nk_size_t items,       \
        void *shared, void *state, int *last) {                                                                        \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t step = team->first;; step += team->count) {                                                     \
            /* Teams of blocks walk their class in step, one-warp blocks take queue items */                           \
            nk_size_t const item = team->region ? step : nk_shapes_next_item_##vendor##_(schedule);                    \
            if (item >= items) break;                                                                                  \
            nk_size_t const slot_index = team->region && schedule->class_slots                                         \
                                             ? schedule->class_slots[item >> 3]                                        \
                                             : nk_shapes_item_slot_simt_(schedule, item >> 3);                         \
            if (slot_index >= schedule->pairs) break;                                                                  \
            nk_size_t const pair = schedule->pair_begin + slot_index;                                                  \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const flip = (int)(item & 7);                                                                          \
            void const *a = schedule->a_packed[pair / schedule->columns];                                              \
            void const *b = schedule->b_packed[pair % schedule->columns];                                              \
            int const swapped = nk_shapes_column_first_f16_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);    \
            nk_u32_t const rows = ((nk_shapes_packed_header_f32_t const *)row_pack)->points;                           \
            nk_u32_t const columns = ((nk_shapes_packed_header_f32_t const *)column_pack)->points;                     \
            nk_f32_t cost, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                  \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns) ||                                              \
                !nk_shapes_packs_finite_f16_simt_(row_pack, column_pack))                                              \
                cost = nk_f32_nan_();                                                                                  \
            else if (!rows || !columns) cost = rows == columns ? 0 : NUMKONG_F32_INF;                                  \
            else {                                                                                                     \
                nk_shapes_points_f16_simt_t points;                                                                    \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, sizeof(nk_f32_t), &network);            \
                nk_shapes_points_carve_f16_simt_(state, rows, columns, &points);                                       \
                nk_f32_t const radii = ((nk_shapes_packed_header_f32_t const *)row_pack)->max_radius * row_factor +    \
                                       ((nk_shapes_packed_header_f32_t const *)column_pack)->max_radius;               \
                nk_shapes_network_fix_simt_(&network, radii * radii,                                                   \
                                            nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns));           \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                     \
                nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);            \
                nk_u32_t *saved_plan = schedule->gromov                                                                \
                                           ? (nk_u32_t *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs        \
                                           : NUMKONG_NULL;                                                             \
                nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);              \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride, flip,     \
                                                              &cost, rotation, saved_plan, &parity);                   \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f16_simt_(slot, nk_shapes_slot_records_simt_k, (nk_u32_t *)slot, flip, 8, cost, rotation, \
                                       last);                                                                          \
            if (*last && !schedule->gromov && threadIdx.x == 0)                                                        \
                nk_wassersteinprocrustes_finish_f16_simt_(schedule, pair,                                              \
                                                          (nk_f32_t *)(slot + nk_shapes_slot_records_simt_k));         \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Solves the team's starts of a launch's pairs, the block's scratch at @p shared and the team's                   \
     *  network at @p state , after the Wasserstein-Procrustes launch left every flip's record and                     \
     *  best plan in the pair's slot. */                                                                               \
    NUMKONG_DEVICE void nk_gromovwassersteins_walk_f32_##vendor##_(                                                    \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, void *shared,          \
        void *state, int *last) {                                                                                      \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t item = team->first; item < schedule->pairs * 3; item += team->count) {                          \
            nk_size_t const slot_index = item / 3, pair = schedule->pair_begin + slot_index;                           \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const start = (int)(item % 3);                                                                         \
            void const *a = schedule->a_packed[pair / schedule->columns];                                              \
            void const *b = schedule->b_packed[pair % schedule->columns];                                              \
            int const swapped = nk_shapes_column_first_f32_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);    \
            nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                 \
            nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;           \
            nk_f64_t const *flip_records = (nk_f64_t const *)(slot + nk_shapes_slot_records_simt_k);                   \
            nk_f64_t loss, fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                       \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns) ||                                              \
                !nk_shapes_packs_finite_f32_simt_(row_pack, column_pack))                                              \
                loss = nk_f64_nan_();                                                                                  \
            else if (!rows || !columns) loss = rows == columns ? 0 : NUMKONG_F64_INF;                                  \
            /* Costs that compare with nothing, as NaN points give, leave no start */                                  \
            else if (!(flip_records[nk_gromov_start_flip_f32_simt_(flip_records, 0) * nk_shapes_record_simt_k] <       \
                       NUMKONG_F64_INF) &&                                                                             \
                     !(flip_records[nk_gromov_start_flip_f32_simt_(flip_records, 1) * nk_shapes_record_simt_k] <       \
                       NUMKONG_F64_INF))                                                                               \
                loss = NUMKONG_F64_INF;                                                                                \
            else {                                                                                                     \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_potentials_f64_simt_t potentials;                                                            \
                nk_shapes_gromov_f32_simt_t gromov;                                                                    \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, 0, &network);                           \
                nk_shapes_gromov_carve_f32_simt_(slot + schedule->gromov_offset + start * schedule->gromov_stride,     \
                                                 schedule->class_ceiling, &gromov);                                    \
                nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +    \
                                       ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;               \
                nk_shapes_potentials_carve_f64_simt_(                                                                  \
                    &network, radii * radii * nk_shapes_transport_tolerance_(nk_f32_k, rows + columns), &potentials);  \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                     \
                nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);            \
                nk_shapes_distances_f32_##vendor##_(&network, row_axes, row_stride, rows, row_factor,                  \
                                                    gromov.row_distances);                                             \
                nk_shapes_distances_f32_##vendor##_(&network, column_axes, column_stride, columns, 1,                  \
                                                    gromov.column_distances);                                          \
                nk_f64_t const row_spread = nk_shapes_distance_spread_f32_##vendor##_(&network, gromov.row_distances,  \
                                                                                      rows);                           \
                nk_f64_t const column_spread = nk_shapes_distance_spread_f32_##vendor##_(                              \
                    &network, gromov.column_distances, columns);                                                       \
                if (start == 2) nk_shapes_product_start_f32_##vendor##_(&network, &gromov);                            \
                else {                                                                                                 \
                    int const flip = nk_gromov_start_flip_f32_simt_(flip_records, start);                              \
                    nk_shapes_network_load_##vendor##_(                                                                \
                        &network, (nk_u32_t const *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs,            \
                        network.arcs);                                                                                 \
                    nk_shapes_plan_start_f32_##vendor##_(&network, &gromov);                                           \
                }                                                                                                      \
                nk_f64_t const plan_score = nk_shapes_frank_wolfe_f32_##vendor##_(&network, &potentials, &gromov,      \
                                                                                  &parity);                            \
                loss = row_spread + column_spread - 2 * plan_score;                                                    \
                nk_shapes_plan_fit_f32_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,               \
                                                   column_stride, fit);                                                \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f32_simt_(slot, nk_shapes_slot_starts_simt_k, (nk_u32_t *)slot + 1, start, 3, loss, fit,  \
                                       last);                                                                          \
            if (*last && threadIdx.x == 0)                                                                             \
                nk_gromovwassersteins_finish_f32_simt_(schedule, pair,                                                 \
                                                       (nk_f64_t *)(slot + nk_shapes_slot_starts_simt_k));             \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_gromovwassersteins_walk_f16_##vendor##_(                                                    \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, void *shared,          \
        void *state, int *last) {                                                                                      \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t item = team->first; item < schedule->pairs * 3; item += team->count) {                          \
            nk_size_t const slot_index = item / 3, pair = schedule->pair_begin + slot_index;                           \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const start = (int)(item % 3);                                                                         \
            void const *a = schedule->a_packed[pair / schedule->columns];                                              \
            void const *b = schedule->b_packed[pair % schedule->columns];                                              \
            int const swapped = nk_shapes_column_first_f16_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);    \
            nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_pack;         \
            nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_pack;   \
            nk_u32_t const rows = row_header->points, columns = column_header->points;                                 \
            nk_f32_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                    \
            nk_f32_t const *flip_records = (nk_f32_t const *)(slot + nk_shapes_slot_records_simt_k);                   \
            nk_f32_t loss, fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                       \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns) ||                                              \
                !nk_shapes_packs_finite_f16_simt_(row_pack, column_pack))                                              \
                loss = nk_f32_nan_();                                                                                  \
            else if (!rows || !columns) loss = rows == columns ? 0 : NUMKONG_F32_INF;                                  \
            /* Costs that compare with nothing, as points past the f16 range or NaN give, leave no                     \
             *  start */                                                                                               \
            else if (!(flip_records[nk_gromov_start_flip_f16_simt_(flip_records, 0) * nk_shapes_record_simt_k] <       \
                       NUMKONG_F32_INF) &&                                                                             \
                     !(flip_records[nk_gromov_start_flip_f16_simt_(flip_records, 1) * nk_shapes_record_simt_k] <       \
                       NUMKONG_F32_INF))                                                                               \
                loss = NUMKONG_F32_INF;                                                                                \
            else {                                                                                                     \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_gromov_f16_simt_t gromov;                                                                    \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, 0, &network);                           \
                nk_f32_t const larger_radius = row_header->max_radius * row_factor > column_header->max_radius         \
                                                   ? row_header->max_radius * row_factor                               \
                                                   : column_header->max_radius;                                        \
                nk_shapes_gromov_carve_f16_simt_(slot + schedule->gromov_offset + start * schedule->gromov_stride,     \
                                                 schedule->class_ceiling, 2 * larger_radius,                           \
                                                 nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns),       \
                                                 &network, &gromov);                                                   \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                     \
                nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);            \
                nk_shapes_distances_f16_##vendor##_(&network, row_axes, row_stride, rows,                              \
                                                    gromov.distance_scale * row_factor, gromov.row_distances);         \
                nk_shapes_distances_f16_##vendor##_(&network, column_axes, column_stride, columns,                     \
                                                    gromov.distance_scale, gromov.column_distances);                   \
                nk_i64_t const spreads =                                                                               \
                    nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.row_distances, rows) +                  \
                    nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.column_distances, columns);             \
                nk_i64_t plan_score;                                                                                   \
                if (start == 2) plan_score = nk_shapes_product_start_f16_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    int const flip = nk_gromov_start_flip_f16_simt_(flip_records, start);                              \
                    nk_shapes_network_load_##vendor##_(                                                                \
                        &network, (nk_u32_t const *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs,            \
                        network.arcs);                                                                                 \
                    plan_score = nk_shapes_plan_start_f16_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                loss = nk_shapes_frank_wolfe_f16_##vendor##_(&network, &gromov, &plan_score, &parity)                  \
                           ? nk_shapes_gromov_loss_f16_simt_(&network, &gromov, spreads, plan_score)                   \
                           : NUMKONG_F32_INF;                                                                          \
                nk_shapes_plan_fit_f16_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,               \
                                                   column_stride, fit);                                                \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f16_simt_(slot, nk_shapes_slot_starts_simt_k, (nk_u32_t *)slot + 1, start, 3, loss, fit,  \
                                       last);                                                                          \
            if (*last && threadIdx.x == 0)                                                                             \
                nk_gromovwassersteins_finish_f16_simt_(schedule, pair,                                                 \
                                                       (nk_f32_t *)(slot + nk_shapes_slot_starts_simt_k));             \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Solves flips rank, rank + warps, … of a pair of F16 packs on one warp, over its own                           \
     *  @p scratch of @c nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_ bytes for the larger                    \
     *  cloud. When @p records is set, lane 0 leaves each flip's cost and rotation at its record,                      \
     *  records + flip * nk_shapes_record_simt_k. Every lane returns the least cost over its flips.                    \
     *  An empty pair solves nothing and still records every one of its flips, so no warp of the                       \
     *  block leaves before a meeting. */                                                                              \
    NUMKONG_DEVICE nk_f32_t nk_wassersteinprocrustes_flips_packed_f16_##vendor##_(                                     \
        void const *a_packed, void const *b_packed, void *scratch, nk_f32_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);        \
        nk_u32_t const rows = ((nk_shapes_packed_header_f32_t const *)row_pack)->points;                               \
        nk_u32_t const columns = ((nk_shapes_packed_header_f32_t const *)column_pack)->points;                         \
        int const finite = nk_shapes_packs_finite_f16_simt_(row_pack, column_pack),                                    \
                  solvable = finite && rows && columns;                                                                \
        nk_shapes_points_f16_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_size_t column_stride = 0;                                                                                   \
        nk_f16_t const *column_axes = NUMKONG_NULL;                                                                    \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f32_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f16_simt_(scratch, rows, columns, &points);                                         \
            nk_f32_t const radii = ((nk_shapes_packed_header_f32_t const *)row_pack)->max_radius * row_factor +        \
                                   ((nk_shapes_packed_header_f32_t const *)column_pack)->max_radius;                   \
            nk_shapes_network_fix_simt_(&network, radii * radii,                                                       \
                                        nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns));               \
            nk_size_t row_stride;                                                                                      \
            nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                         \
            column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f32_t best = NUMKONG_F32_INF;                                                                               \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            nk_f32_t cost = !finite           ? nk_f32_nan_()                                                          \
                            : rows == columns ? 0                                                                      \
                                              : NUMKONG_F32_INF,                                                       \
                     rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                        \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride,           \
                                                              (int)flip, &cost, rotation, NUMKONG_NULL, &parity);      \
            if (records && lane == 0) {                                                                                \
                nk_f32_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            best = cost < best ? cost : best;                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* The Wasserstein-Procrustes distance between two packs of F16 points on @p warps warps: 1, or                    \
     *  every warp of the block, warp @p rank solving flips rank, rank + warps, … over its own                       \
     *  @p scratch. Whenever set, @p records of 8 · nk_shapes_record_simt_k floats take each flip's                   \
     *  cost and rotation, and several warps meet through them; one warp may pass NULL. Every                          \
     *  lane of every warp returns the distance. */                                                                    \
    NUMKONG_DEVICE nk_f32_t nk_wassersteinprocrustes_warp_packed_f16_##vendor##_(                                      \
        void const *a_packed, void const *b_packed, void *scratch, nk_f32_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();                               \
        nk_f32_t const unit = nk_shapes_unit_f16_simt_(                                                                \
            nk_shapes_column_first_f16_simt_(a_packed, b_packed) ? a_packed : b_packed);                               \
        nk_f32_t best = nk_wassersteinprocrustes_flips_packed_f16_##vendor##_(a_packed, b_packed, scratch, records,    \
                                                                              rank, warps, lane);                      \
        if (warps == 1) return unit * nk_sqrt_f32_simt_(best);                                                         \
        __syncthreads();                                                                                               \
        best = NUMKONG_F32_INF;                                                                                        \
        for (int flip = 0; flip != 8; ++flip)                                                                          \
            best = records[flip * nk_shapes_record_simt_k] < best ? records[flip * nk_shapes_record_simt_k] : best;    \
        /* No warp scores its next pair into records before every warp has read them */                                \
        __syncthreads();                                                                                               \
        return unit * nk_sqrt_f32_simt_(best);                                                                         \
    }                                                                                                                  \
                                                                                                                       \
    /* The same flips of a pair of F32 packs, with F64 records, over its own @p scratch of                             \
     *  @c nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_ bytes for the larger cloud. */                        \
    NUMKONG_DEVICE nk_f64_t nk_wassersteinprocrustes_flips_packed_f32_##vendor##_(                                     \
        void const *a_packed, void const *b_packed, void *scratch, nk_f64_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);        \
        nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                     \
        nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;               \
        int const finite = nk_shapes_packs_finite_f32_simt_(row_pack, column_pack),                                    \
                  solvable = finite && rows && columns;                                                                \
        nk_shapes_points_f32_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_shapes_potentials_f64_simt_t potentials;                                                                    \
        nk_size_t column_stride = 0;                                                                                   \
        nk_f32_t const *column_axes = NUMKONG_NULL;                                                                    \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f64_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f32_simt_(scratch, rows, columns, &points);                                         \
            nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +        \
                                   ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;                   \
            nk_shapes_potentials_carve_f64_simt_(                                                                      \
                &network, radii * radii * nk_shapes_transport_tolerance_(nk_f32_k, rows + columns), &potentials);      \
            nk_size_t row_stride;                                                                                      \
            nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                         \
            column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f64_t best = NUMKONG_F64_INF;                                                                               \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            nk_f64_t cost = !finite           ? nk_f64_nan_()                                                          \
                            : rows == columns ? 0                                                                      \
                                              : NUMKONG_F64_INF,                                                       \
                     rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                        \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes,             \
                                                              column_stride, (int)flip, &cost, rotation, NUMKONG_NULL, \
                                                              &parity);                                                \
            if (records && lane == 0) {                                                                                \
                nk_f64_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            best = cost < best ? cost : best;                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* The Wasserstein-Procrustes distance between two packs of F32 points on @p warps warps, as the                   \
     *  F16 entry shares its flips, over F64 @p records . */                                                           \
    NUMKONG_DEVICE nk_f64_t nk_wassersteinprocrustes_warp_packed_f32_##vendor##_(                                      \
        void const *a_packed, void const *b_packed, void *scratch, nk_f64_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();                               \
        nk_f64_t const unit = nk_shapes_unit_f32_simt_(                                                                \
            nk_shapes_column_first_f32_simt_(a_packed, b_packed) ? a_packed : b_packed);                               \
        nk_f64_t best = nk_wassersteinprocrustes_flips_packed_f32_##vendor##_(a_packed, b_packed, scratch, records,    \
                                                                              rank, warps, lane);                      \
        if (warps == 1) return unit * nk_sqrt_f64_simt_(best);                                                         \
        __syncthreads();                                                                                               \
        best = NUMKONG_F64_INF;                                                                                        \
        for (int flip = 0; flip != 8; ++flip)                                                                          \
            best = records[flip * nk_shapes_record_simt_k] < best ? records[flip * nk_shapes_record_simt_k] : best;    \
        /* No warp scores its next pair into records before every warp has read them */                                \
        __syncthreads();                                                                                               \
        return unit * nk_sqrt_f64_simt_(best);                                                                         \
    }                                                                                                                  \
                                                                                                                       \
    /* Keeps the plan a flip left at @p flight as the best of its kind at @p kept , @p arcs arcs of                    \
     *  rows, columns and flows, every lane copying its share. */                                                      \
    NUMKONG_DEVICE void nk_shapes_keep_plan_##vendor##_(nk_u32_t *kept, nk_u32_t const *flight, nk_u32_t arcs,         \
                                                        unsigned lane) {                                               \
        for (nk_u32_t word = lane; word < 3 * arcs; word += 32) kept[word] = flight[word];                             \
        nk_shapes_warp_sync_##vendor##_();                                                                             \
    }                                                                                                                  \
                                                                                                                       \
    /* Every start of Gromov-Wasserstein between two packs of F16 points on a whole warp: the 8                        \
     *  flips of Wasserstein-Procrustes, then Frank-Wolfe from the best proper plan, the best                          \
     *  mirrored one and the product plan. Leaves each start's loss in @p records , and with                           \
     *  @p fitted its orthogonal fit in the 9 entries after it, and tells whether the pair had                         \
     *  points to solve; else the first record holds its distance, or NaN for a cloud above                            \
     *  @p ceiling points. */                                                                                          \
    NUMKONG_DEVICE int nk_gromovwassersteins_warp_starts_f16_##vendor##_(                                              \
        void const *a_packed, void const *b_packed, nk_u32_t ceiling, void *scratch, unsigned lane, int fitted,        \
        nk_f32_t *records) {                                                                                           \
        for (int cell = 0; cell != 3 * nk_shapes_record_simt_k; ++cell)                                                \
            records[cell] = cell % nk_shapes_record_simt_k % 4 == 1 ? 1 : 0;                                           \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);        \
        nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_pack;             \
        nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_pack;       \
        nk_u32_t const rows = row_header->points, columns = column_header->points;                                     \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        nk_f32_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                        \
        if (largest > ceiling || !nk_shapes_packs_finite_f16_simt_(row_pack, column_pack)) records[0] = nk_f32_nan_(); \
        else if (!rows || !columns) records[0] = rows == columns ? 0 : NUMKONG_F32_INF;                                \
        else {                                                                                                         \
            nk_shapes_points_f16_simt_t points;                                                                        \
            nk_shapes_network_simt_t network;                                                                          \
            nk_shapes_gromov_f16_simt_t gromov;                                                                        \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f32_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f16_simt_(scratch, rows, columns, &points);                                         \
            nk_u32_t *kept_plans = (nk_u32_t *)((char *)scratch +                                                      \
                                                nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(largest));       \
            nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                         \
            nk_f32_t const tolerance = nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns);                 \
            nk_shapes_network_fix_simt_(&network, radii * radii, tolerance);                                           \
            nk_size_t row_stride, column_stride;                                                                       \
            nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                         \
            nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);                \
            nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
            nk_f32_t kept_costs[2] = {NUMKONG_F32_INF, NUMKONG_F32_INF};                                               \
            unsigned parity = 0;                                                                                       \
            for (int flip = 0; flip != 8; ++flip) {                                                                    \
                int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                         \
                nk_f32_t cost, rotation[9];                                                                            \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride, flip,     \
                                                              &cost, rotation, flight_plan, &parity);                  \
                if (!(cost < kept_costs[mirrored])) continue;                                                          \
                kept_costs[mirrored] = cost;                                                                           \
                nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);            \
            }                                                                                                          \
            /* Costs that compare with nothing, as points past the f16 range or NaN give, leave no                     \
             *  start */                                                                                               \
            if (!(kept_costs[0] < NUMKONG_F32_INF) && !(kept_costs[1] < NUMKONG_F32_INF)) {                            \
                for (int start = 0; start != 3; ++start) records[start * nk_shapes_record_simt_k] = NUMKONG_F32_INF;   \
                return 1;                                                                                              \
            }                                                                                                          \
            nk_f32_t const larger_radius = row_header->max_radius * row_factor > column_header->max_radius             \
                                               ? row_header->max_radius * row_factor                                   \
                                               : column_header->max_radius;                                            \
            nk_shapes_gromov_carve_f16_simt_(                                                                          \
                (char *)kept_plans +                                                                                   \
                    nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_i64_t)),           \
                largest, 2 * larger_radius, tolerance, &network, &gromov);                                             \
            nk_shapes_distances_f16_##vendor##_(&network, row_axes, row_stride, rows,                                  \
                                                gromov.distance_scale * row_factor, gromov.row_distances);             \
            nk_shapes_distances_f16_##vendor##_(&network, column_axes, column_stride, columns, gromov.distance_scale,  \
                                                gromov.column_distances);                                              \
            nk_i64_t const spreads = nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.row_distances, rows) + \
                                     nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.column_distances,      \
                                                                               columns);                               \
            for (int start = 0; start != 3; ++start) {                                                                 \
                nk_f32_t *record = records + start * nk_shapes_record_simt_k;                                          \
                nk_i64_t plan_score;                                                                                   \
                if (start != 2 && !(kept_costs[start] < NUMKONG_F32_INF)) {                                            \
                    record[0] = NUMKONG_F32_INF;                                                                       \
                    continue;                                                                                          \
                }                                                                                                      \
                if (start == 2) plan_score = nk_shapes_product_start_f16_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                 \
                    plan_score = nk_shapes_plan_start_f16_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                record[0] = nk_shapes_frank_wolfe_f16_##vendor##_(&network, &gromov, &plan_score, &parity)             \
                                ? nk_shapes_gromov_loss_f16_simt_(&network, &gromov, spreads, plan_score)              \
                                : NUMKONG_F32_INF;                                                                     \
                if (fitted)                                                                                            \
                    nk_shapes_plan_fit_f16_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,           \
                                                       column_stride, record + 1);                                     \
            }                                                                                                          \
            return 1;                                                                                                  \
        }                                                                                                              \
        return 0;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Every start of Gromov-Wasserstein between two packs of F32 points on a whole warp: the 8                        \
     *  flips of Wasserstein-Procrustes, then Frank-Wolfe from the best proper plan, the best                          \
     *  mirrored one and the product plan. Leaves each start's loss in @p records , and with                           \
     *  @p fitted its orthogonal fit in the 9 entries after it, and tells whether the pair had                         \
     *  points to solve; else the first record holds its distance, or NaN for a cloud above                            \
     *  @p ceiling points. */                                                                                          \
    NUMKONG_DEVICE int nk_gromovwassersteins_warp_starts_f32_##vendor##_(                                              \
        void const *a_packed, void const *b_packed, nk_u32_t ceiling, void *scratch, unsigned lane, int fitted,        \
        nk_f64_t *records) {                                                                                           \
        for (int cell = 0; cell != 3 * nk_shapes_record_simt_k; ++cell)                                                \
            records[cell] = cell % nk_shapes_record_simt_k % 4 == 1 ? 1 : 0;                                           \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);        \
        nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                     \
        nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;               \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        if (largest > ceiling || !nk_shapes_packs_finite_f32_simt_(row_pack, column_pack)) {                           \
            records[0] = nk_f64_nan_();                                                                                \
            return 0;                                                                                                  \
        }                                                                                                              \
        if (!rows || !columns) {                                                                                       \
            records[0] = rows == columns ? 0 : NUMKONG_F64_INF;                                                        \
            return 0;                                                                                                  \
        }                                                                                                              \
        nk_shapes_points_f32_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_shapes_potentials_f64_simt_t potentials;                                                                    \
        nk_shapes_gromov_f32_simt_t gromov;                                                                            \
        nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f64_t),           \
                                      &network);                                                                       \
        nk_shapes_network_warp_simt_(&network, lane);                                                                  \
        nk_shapes_points_carve_f32_simt_(scratch, rows, columns, &points);                                             \
        nk_u32_t *kept_plans = (nk_u32_t *)((char *)scratch +                                                          \
                                            nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(largest));           \
        nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                             \
        nk_shapes_gromov_carve_f32_simt_(                                                                              \
            (char *)kept_plans +                                                                                       \
                nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_f64_t)),               \
            largest, &gromov);                                                                                         \
        nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +            \
                               ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;                       \
        nk_shapes_potentials_carve_f64_simt_(                                                                          \
            &network, radii * radii * nk_shapes_transport_tolerance_(nk_f32_k, rows + columns), &potentials);          \
        nk_size_t row_stride, column_stride;                                                                           \
        nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                             \
        nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);                    \
        nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                      \
        nk_f64_t kept_costs[2] = {NUMKONG_F64_INF, NUMKONG_F64_INF};                                                   \
        unsigned parity = 0;                                                                                           \
        for (int flip = 0; flip != 8; ++flip) {                                                                        \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                             \
            nk_f64_t cost, rotation[9];                                                                                \
            nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes, column_stride,  \
                                                          flip, &cost, rotation, flight_plan, &parity);                \
            if (!(cost < kept_costs[mirrored])) continue;                                                              \
            kept_costs[mirrored] = cost;                                                                               \
            nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);                \
        }                                                                                                              \
        /* Costs that compare with nothing, as NaN points give, leave no start */                                      \
        if (!(kept_costs[0] < NUMKONG_F64_INF) && !(kept_costs[1] < NUMKONG_F64_INF)) {                                \
            for (int start = 0; start != 3; ++start) records[start * nk_shapes_record_simt_k] = NUMKONG_F64_INF;       \
            return 1;                                                                                                  \
        }                                                                                                              \
        nk_shapes_distances_f32_##vendor##_(&network, row_axes, row_stride, rows, row_factor, gromov.row_distances);   \
        nk_shapes_distances_f32_##vendor##_(&network, column_axes, column_stride, columns, 1,                          \
                                            gromov.column_distances);                                                  \
        nk_f64_t const row_spread = nk_shapes_distance_spread_f32_##vendor##_(&network, gromov.row_distances, rows);   \
        nk_f64_t const column_spread = nk_shapes_distance_spread_f32_##vendor##_(&network, gromov.column_distances,    \
                                                                                 columns);                             \
        for (int start = 0; start != 3; ++start) {                                                                     \
            nk_f64_t *record = records + start * nk_shapes_record_simt_k;                                              \
            if (start != 2 && !(kept_costs[start] < NUMKONG_F64_INF)) {                                                \
                record[0] = NUMKONG_F64_INF;                                                                           \
                continue;                                                                                              \
            }                                                                                                          \
            if (start == 2) nk_shapes_product_start_f32_##vendor##_(&network, &gromov);                                \
            else {                                                                                                     \
                nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                     \
                nk_shapes_plan_start_f32_##vendor##_(&network, &gromov);                                               \
            }                                                                                                          \
            record[0] = row_spread + column_spread -                                                                   \
                        2 * nk_shapes_frank_wolfe_f32_##vendor##_(&network, &potentials, &gromov, &parity);            \
            if (fitted)                                                                                                \
                nk_shapes_plan_fit_f32_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,               \
                                                   column_stride, record + 1);                                         \
        }                                                                                                              \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The Gromov-Wasserstein distance between two packs of F16 points on @p warps warps: 1, or                        \
     *  every warp of the block, warp @p rank solving flips rank, rank + warps, … and keeping its                    \
     *  best proper and best mirrored plans in its own @p scratch of                                                   \
     *  @c nk_gromovwassersteins_warp_scratch_bytes_f16_simt_ bytes. Frank-Wolfe then starts from                      \
     *  the best proper plan on the warp that solved it, from the best mirrored one likewise, and                      \
     *  from the product plan on warp 2 % warps. Whenever set, @p records of                                           \
     *  (8 + 3) · nk_shapes_record_simt_k floats take each flip's record, then each start's loss and                  \
     *  orthogonal fit, and several warps meet through them; one warp may pass NULL. Every lane of                     \
     *  every warp returns the pair's distance. */                                                                     \
    NUMKONG_DEVICE nk_f32_t nk_gromovwassersteins_warp_packed_f16_##vendor##_(                                         \
        void const *a_packed, void const *b_packed, void *scratch, nk_f32_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();                               \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);        \
        nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_pack;             \
        nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_pack;       \
        nk_u32_t const rows = row_header->points, columns = column_header->points;                                     \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        nk_f32_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                        \
        nk_f32_t const tolerance = nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns);                     \
        int const solvable = rows && columns;                                                                          \
        nk_shapes_points_f16_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_u32_t *kept_plans = (nk_u32_t *)((nk_byte_t *)scratch +                                                     \
                                            nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(largest));           \
        nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                             \
        nk_size_t row_stride = 0, column_stride = 0;                                                                   \
        nk_f16_t const *row_axes = NUMKONG_NULL, *column_axes = NUMKONG_NULL;                                          \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f32_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f16_simt_(scratch, rows, columns, &points);                                         \
            nk_shapes_network_fix_simt_(&network, radii * radii, tolerance);                                           \
            row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                                         \
            column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f32_t kept_costs[2] = {NUMKONG_F32_INF, NUMKONG_F32_INF};                                                   \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                             \
            nk_f32_t cost = rows == columns ? 0 : NUMKONG_F32_INF, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};          \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride,           \
                                                              (int)flip, &cost, rotation, flight_plan, &parity);       \
            if (records && lane == 0) {                                                                                \
                nk_f32_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            if (!(cost < kept_costs[mirrored])) continue;                                                              \
            kept_costs[mirrored] = cost;                                                                               \
            if (solvable) nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);  \
        }                                                                                                              \
        /* A start runs on the warp that kept its plan, tied flips going to the first one */                           \
        unsigned owners[3] = {0, 0, 2 % warps};                                                                        \
        if (warps != 1) {                                                                                              \
            __syncthreads();                                                                                           \
            for (int start = 0; start != 2; ++start) {                                                                 \
                int const flip = nk_gromov_start_flip_f16_simt_(records, start);                                       \
                kept_costs[start] = records[flip * nk_shapes_record_simt_k], owners[start] = (unsigned)flip % warps;   \
            }                                                                                                          \
        }                                                                                                              \
        /* Costs that compare with nothing, as f16 overflow or NaN gives, leave no start */                            \
        int const started = solvable && (kept_costs[0] < NUMKONG_F32_INF || kept_costs[1] < NUMKONG_F32_INF);          \
        nk_shapes_gromov_f16_simt_t gromov;                                                                            \
        nk_i64_t spreads = 0;                                                                                          \
        if (started && (owners[0] == rank || owners[1] == rank || owners[2] == rank)) {                                \
            nk_f32_t const larger_radius = row_header->max_radius * row_factor > column_header->max_radius             \
                                               ? row_header->max_radius * row_factor                                   \
                                               : column_header->max_radius;                                            \
            nk_shapes_gromov_carve_f16_simt_(                                                                          \
                (nk_byte_t *)kept_plans +                                                                              \
                    nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_i64_t)),           \
                largest, 2 * larger_radius, tolerance, &network, &gromov);                                             \
            nk_shapes_distances_f16_##vendor##_(&network, row_axes, row_stride, rows,                                  \
                                                gromov.distance_scale * row_factor, gromov.row_distances);             \
            nk_shapes_distances_f16_##vendor##_(&network, column_axes, column_stride, columns, gromov.distance_scale,  \
                                                gromov.column_distances);                                              \
            spreads = nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.row_distances, rows) +                \
                      nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.column_distances, columns);           \
        }                                                                                                              \
        nk_f32_t losses[3];                                                                                            \
        for (int start = 0; start != 3; ++start) {                                                                     \
            if (owners[start] != rank) continue;                                                                       \
            nk_f32_t fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
            losses[start] = solvable ? NUMKONG_F32_INF : rows == columns ? 0 : NUMKONG_F32_INF;                        \
            if (started && (start == 2 || kept_costs[start] < NUMKONG_F32_INF)) {                                      \
                nk_i64_t plan_score;                                                                                   \
                if (start == 2) plan_score = nk_shapes_product_start_f16_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                 \
                    plan_score = nk_shapes_plan_start_f16_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                losses[start] = nk_shapes_frank_wolfe_f16_##vendor##_(&network, &gromov, &plan_score, &parity)         \
                                    ? nk_shapes_gromov_loss_f16_simt_(&network, &gromov, spreads, plan_score)          \
                                    : NUMKONG_F32_INF;                                                                 \
                if (records)                                                                                           \
                    nk_shapes_plan_fit_f16_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,           \
                                                       column_stride, fit);                                            \
            }                                                                                                          \
            if (records && lane == 0) {                                                                                \
                nk_f32_t *record = records + (8 + start) * nk_shapes_record_simt_k;                                    \
                record[0] = losses[start];                                                                             \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = fit[cell];                                    \
            }                                                                                                          \
        }                                                                                                              \
        if (warps != 1) {                                                                                              \
            __syncthreads();                                                                                           \
            for (int start = 0; start != 3; ++start) losses[start] = records[(8 + start) * nk_shapes_record_simt_k];   \
            /* No warp scores its next pair into records before every warp has read them */                            \
            __syncthreads();                                                                                           \
        }                                                                                                              \
        nk_f32_t best = NUMKONG_F32_INF;                                                                               \
        for (int start = 0; start != 3; ++start) best = losses[start] < best ? losses[start] : best;                   \
        return nk_shapes_unit_f16_simt_(column_pack) * nk_sqrt_f32_simt_(best) / 2;                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The Gromov-Wasserstein distance between two packs of F32 points on @p warps warps, as the                       \
     *  F16 entry spreads its flips and starts, with F64 @p records , over its own @p scratch of                       \
     *  @c nk_gromovwassersteins_warp_scratch_bytes_f32_simt_ bytes. */                                                \
    NUMKONG_DEVICE nk_f64_t nk_gromovwassersteins_warp_packed_f32_##vendor##_(                                         \
        void const *a_packed, void const *b_packed, void *scratch, nk_f64_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();                               \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);        \
        nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)row_pack;             \
        nk_shapes_packed_header_f64_t const *column_header = (nk_shapes_packed_header_f64_t const *)column_pack;       \
        nk_u32_t const rows = (nk_u32_t)row_header->points, columns = (nk_u32_t)column_header->points;                 \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        int const solvable = rows && columns;                                                                          \
        nk_shapes_points_f32_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_shapes_potentials_f64_simt_t potentials;                                                                    \
        nk_u32_t *kept_plans = (nk_u32_t *)((nk_byte_t *)scratch +                                                     \
                                            nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(largest));           \
        nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                             \
        nk_size_t row_stride = 0, column_stride = 0;                                                                   \
        nk_f32_t const *row_axes = NUMKONG_NULL, *column_axes = NUMKONG_NULL;                                          \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f64_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f32_simt_(scratch, rows, columns, &points);                                         \
            nk_f64_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                    \
            nk_shapes_potentials_carve_f64_simt_(                                                                      \
                &network, radii * radii * nk_shapes_transport_tolerance_(nk_f32_k, rows + columns), &potentials);      \
            row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                                         \
            column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f64_t kept_costs[2] = {NUMKONG_F64_INF, NUMKONG_F64_INF};                                                   \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                             \
            nk_f64_t cost = rows == columns ? 0 : NUMKONG_F64_INF, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};          \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes,             \
                                                              column_stride, (int)flip, &cost, rotation, flight_plan,  \
                                                              &parity);                                                \
            if (records && lane == 0) {                                                                                \
                nk_f64_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            if (!(cost < kept_costs[mirrored])) continue;                                                              \
            kept_costs[mirrored] = cost;                                                                               \
            if (solvable) nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);  \
        }                                                                                                              \
        unsigned owners[3] = {0, 0, 2 % warps};                                                                        \
        if (warps != 1) {                                                                                              \
            __syncthreads();                                                                                           \
            for (int start = 0; start != 2; ++start) {                                                                 \
                int const flip = nk_gromov_start_flip_f32_simt_(records, start);                                       \
                kept_costs[start] = records[flip * nk_shapes_record_simt_k], owners[start] = (unsigned)flip % warps;   \
            }                                                                                                          \
        }                                                                                                              \
        /* Costs that compare with nothing, as NaN points give, leave no start */                                      \
        int const started = solvable && (kept_costs[0] < NUMKONG_F64_INF || kept_costs[1] < NUMKONG_F64_INF);          \
        nk_shapes_gromov_f32_simt_t gromov;                                                                            \
        nk_f64_t spreads = 0;                                                                                          \
        if (started && (owners[0] == rank || owners[1] == rank || owners[2] == rank)) {                                \
            nk_shapes_gromov_carve_f32_simt_(                                                                          \
                (nk_byte_t *)kept_plans +                                                                              \
                    nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_f64_t)),           \
                largest, &gromov);                                                                                     \
            nk_shapes_distances_f32_##vendor##_(&network, row_axes, row_stride, rows, row_factor,                      \
                                                gromov.row_distances);                                                 \
            nk_shapes_distances_f32_##vendor##_(&network, column_axes, column_stride, columns, 1,                      \
                                                gromov.column_distances);                                              \
            nk_f64_t const row_spread = nk_shapes_distance_spread_f32_##vendor##_(&network, gromov.row_distances,      \
                                                                                  rows);                               \
            spreads = row_spread +                                                                                     \
                      nk_shapes_distance_spread_f32_##vendor##_(&network, gromov.column_distances, columns);           \
        }                                                                                                              \
        nk_f64_t losses[3];                                                                                            \
        for (int start = 0; start != 3; ++start) {                                                                     \
            if (owners[start] != rank) continue;                                                                       \
            nk_f64_t fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
            losses[start] = solvable ? NUMKONG_F64_INF : rows == columns ? 0 : NUMKONG_F64_INF;                        \
            if (started && (start == 2 || kept_costs[start] < NUMKONG_F64_INF)) {                                      \
                if (start == 2) nk_shapes_product_start_f32_##vendor##_(&network, &gromov);                            \
                else {                                                                                                 \
                    nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                 \
                    nk_shapes_plan_start_f32_##vendor##_(&network, &gromov);                                           \
                }                                                                                                      \
                losses[start] = spreads -                                                                              \
                                2 * nk_shapes_frank_wolfe_f32_##vendor##_(&network, &potentials, &gromov, &parity);    \
                if (records)                                                                                           \
                    nk_shapes_plan_fit_f32_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,           \
                                                       column_stride, fit);                                            \
            }                                                                                                          \
            if (records && lane == 0) {                                                                                \
                nk_f64_t *record = records + (8 + start) * nk_shapes_record_simt_k;                                    \
                record[0] = losses[start];                                                                             \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = fit[cell];                                    \
            }                                                                                                          \
        }                                                                                                              \
        if (warps != 1) {                                                                                              \
            __syncthreads();                                                                                           \
            for (int start = 0; start != 3; ++start) losses[start] = records[(8 + start) * nk_shapes_record_simt_k];   \
            /* No warp scores its next pair into records before every warp has read them */                            \
            __syncthreads();                                                                                           \
        }                                                                                                              \
        nk_f64_t best = NUMKONG_F64_INF;                                                                               \
        for (int start = 0; start != 3; ++start) best = losses[start] < best ? losses[start] : best;                   \
        return nk_shapes_unit_f32_simt_(column_pack) * nk_sqrt_f64_simt_(best) / 2;                                    \
    }

#pragma endregion Transport Stamp

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SHAPES_SIMT_CUH
