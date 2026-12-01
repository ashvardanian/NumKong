/**
 *  @file include/numkong/alignments/metal.metal
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief Alignments, dynamic time warping and superpositions of @c f32 chains on the SIMT cores of
 *      every Apple GPU, one simdgroup per call, as the CUDA warp entries run them.
 *
 *  @sa include/numkong/alignments/metal.h, the launcher that embeds this
 *  @sa include/numkong/alignments/simt.cuh, the CUDA and ROCm sibling
 *
 *  The McAdams SVD lives here, as the superpositions need it and the shapes kernels build on this
 *  source. Apple GPUs have no @c f64 , so every reduction runs in @c f32 , and the @c f64 outputs
 *  are written as their bits.
 */

/** Whether @p x is finite, read from its exponent bits, which fast-math flags can't fold. */
inline bool nk_alignments_finite_f32_metal_(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }

/** Whether @p x is NaN, read from its bits, which fast-math flags can't fold. */
inline bool nk_alignments_nan_f32_metal_(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; }

/*  The McAdams SVD of @c nk_svd3x3_f32_serial_ , step for step, with the square roots of this
 *  GPU's own instructions. */
#pragma region SVD F32

inline float nk_sum_two_products_f32_metal_(float left_0, float right_0, float left_1, float right_1) {
#pragma clang fp contract(off) reassociate(off)
    return left_0 * right_0 + left_1 * right_1;
}

inline float nk_sum_three_products_f32_metal_(float left_0, float right_0, float left_1, float right_1, float left_2,
                                              float right_2) {
#pragma clang fp contract(off) reassociate(off)
    return left_0 * right_0 + left_1 * right_1 + left_2 * right_2;
}

inline void nk_approximate_givens_quaternion_f32_metal_(float a11, float a12, float a22, thread float &cos_half,
                                                        thread float &sin_half) {
#pragma clang fp contract(off) reassociate(off)
    cos_half = 2 * (a11 - a22), sin_half = a12;
    bool const use_givens = 5.828427124f * sin_half * sin_half < cos_half * cos_half;
    float const w = rsqrt(nk_sum_two_products_f32_metal_(cos_half, cos_half, sin_half, sin_half));
    cos_half = use_givens ? w * cos_half : 0.923879532f;
    sin_half = use_givens ? w * sin_half : 0.3826834323f;
}

inline void nk_jacobi_conjugation_f32_metal_(uint index_x, uint index_y, uint index_z, thread float *s,
                                             thread float *quaternion) {
#pragma clang fp contract(off) reassociate(off)
    // `s` holds s11, s21, s22, s31, s32, s33 in that order
    float cos_half, sin_half;
    nk_approximate_givens_quaternion_f32_metal_(s[0], s[1], s[2], cos_half, sin_half);
    float const scale = nk_sum_two_products_f32_metal_(cos_half, cos_half, sin_half, sin_half);
    float const cos_theta = nk_sum_two_products_f32_metal_(cos_half, cos_half, -sin_half, sin_half) / scale;
    float const sin_theta = (2 * sin_half * cos_half) / scale;
    float const s11 = s[0], s21 = s[1], s22 = s[2], s31 = s[3], s32 = s[4], s33 = s[5];
    float const left_11 = nk_sum_two_products_f32_metal_(cos_theta, s11, sin_theta, s21);
    float const left_12 = nk_sum_two_products_f32_metal_(cos_theta, s21, sin_theta, s22);
    float const left_21 = nk_sum_two_products_f32_metal_(-sin_theta, s11, cos_theta, s21);
    float const left_22 = nk_sum_two_products_f32_metal_(-sin_theta, s21, cos_theta, s22);
    float const new_11 = nk_sum_two_products_f32_metal_(cos_theta, left_11, sin_theta, left_12);
    float const new_21 = nk_sum_two_products_f32_metal_(cos_theta, left_21, sin_theta, left_22);
    float const new_22 = nk_sum_two_products_f32_metal_(-sin_theta, left_21, cos_theta, left_22);
    float const new_31 = nk_sum_two_products_f32_metal_(cos_theta, s31, sin_theta, s32);
    float const new_32 = nk_sum_two_products_f32_metal_(-sin_theta, s31, cos_theta, s32);
    float quaternion_sines[3];
    quaternion_sines[0] = quaternion[0] * sin_half;
    quaternion_sines[1] = quaternion[1] * sin_half;
    quaternion_sines[2] = quaternion[2] * sin_half;
    sin_half *= quaternion[3];
    quaternion[0] *= cos_half, quaternion[1] *= cos_half;
    quaternion[2] *= cos_half, quaternion[3] *= cos_half;
    quaternion[index_z] += sin_half, quaternion[3] -= quaternion_sines[index_z];
    quaternion[index_x] += quaternion_sines[index_y], quaternion[index_y] -= quaternion_sines[index_x];
    // The next sweep pivots on the following pair, so the matrix cycles its axes
    s[0] = new_22, s[1] = new_32, s[2] = s33, s[3] = new_21, s[4] = new_31, s[5] = new_11;
}

inline void nk_quaternion_to_mat3x3_f32_metal_(thread float const *quaternion, thread float *matrix) {
#pragma clang fp contract(off) reassociate(off)
    float const w = quaternion[3], x = quaternion[0], y = quaternion[1], z = quaternion[2];
    float const xx = x * x, yy = y * y, zz = z * z, xz = x * z, xy = x * y, yz = y * z;
    float const wx = w * x, wy = w * y, wz = w * z;
    matrix[0] = 1 - 2 * (yy + zz), matrix[1] = 2 * (xy - wz), matrix[2] = 2 * (xz + wy);
    matrix[3] = 2 * (xy + wz), matrix[4] = 1 - 2 * (xx + zz), matrix[5] = 2 * (yz - wx);
    matrix[6] = 2 * (xz - wy), matrix[7] = 2 * (yz + wx), matrix[8] = 1 - 2 * (xx + yy);
}

inline void nk_qr_givens_quaternion_f32_metal_(float a1, float a2, thread float &cos_half, thread float &sin_half) {
#pragma clang fp contract(off) reassociate(off)
    float const epsilon = 1e-6f;
    float const squares = a1 * a1 + a2 * a2;
    float rho = squares * rsqrt(squares);
    rho = squares > epsilon ? rho : 0;
    sin_half = rho > epsilon ? a2 : 0;
    cos_half = fabs(a1) + (rho > epsilon ? rho : epsilon);
    if (a1 < 0) {
        float const swapped = sin_half;
        sin_half = cos_half, cos_half = swapped;
    }
    float const w = rsqrt(cos_half * cos_half + sin_half * sin_half);
    cos_half *= w, sin_half *= w;
}

/** Swaps columns @p first and @p second of both 3 × 3 matrices, negating the column moved to
 *  @p second . */
inline void nk_negating_swap_columns_f32_metal_(thread float *b, thread float *v, uint first, uint second) {
    for (uint row = 0; row != 9; row += 3) {
        float const b_first = b[row + first], v_first = v[row + first];
        b[row + first] = b[row + second], b[row + second] = -b_first;
        v[row + first] = v[row + second], v[row + second] = -v_first;
    }
}

inline void nk_sort_singular_values_f32_metal_(thread float *b, thread float *v) {
#pragma clang fp contract(off) reassociate(off)
    float norm_0 = b[0] * b[0] + b[3] * b[3] + b[6] * b[6];
    float norm_1 = b[1] * b[1] + b[4] * b[4] + b[7] * b[7];
    float norm_2 = b[2] * b[2] + b[5] * b[5] + b[8] * b[8];
    if (norm_0 < norm_1) {
        nk_negating_swap_columns_f32_metal_(b, v, 0, 1);
        float const kept = norm_0;
        norm_0 = norm_1, norm_1 = kept;
    }
    if (norm_0 < norm_2) {
        nk_negating_swap_columns_f32_metal_(b, v, 0, 2);
        float const kept = norm_0;
        norm_0 = norm_2, norm_2 = kept;
    }
    if (norm_1 < norm_2) nk_negating_swap_columns_f32_metal_(b, v, 1, 2);
}

inline void nk_qr_orthogonal_factor_f32_metal_(thread float const *input, thread float *q) {
#pragma clang fp contract(off) reassociate(off)
    float cos_half_1, sin_half_1, cos_half_2, sin_half_2, cos_half_3, sin_half_3;
    nk_qr_givens_quaternion_f32_metal_(input[0], input[3], cos_half_1, sin_half_1);
    float cos_theta = 1 - 2 * sin_half_1 * sin_half_1;
    float sin_theta = 2 * cos_half_1 * sin_half_1;
    float const rotated_1 = cos_theta * input[1] + sin_theta * input[4];
    float const rotated_4 = -sin_theta * input[1] + cos_theta * input[4];
    float const rotated_7 = input[7];
    nk_qr_givens_quaternion_f32_metal_(input[0] * cos_theta + sin_theta * input[3], input[6], cos_half_2, sin_half_2);
    cos_theta = 1 - 2 * sin_half_2 * sin_half_2;
    sin_theta = 2 * cos_half_2 * sin_half_2;
    float const remaining_7 = -sin_theta * rotated_1 + cos_theta * rotated_7;
    nk_qr_givens_quaternion_f32_metal_(rotated_4, remaining_7, cos_half_3, sin_half_3);
    float const sin_half_1_squared = sin_half_1 * sin_half_1;
    float const sin_half_2_squared = sin_half_2 * sin_half_2;
    float const sin_half_3_squared = sin_half_3 * sin_half_3;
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

/** The left factor, the singular values on the diagonal positions, and the right factor of the
 *  row-major @p a . */
inline void nk_svd3x3_f32_metal_(thread float const *input, thread float *svd_left, thread float *svd_diagonal,
                                 thread float *svd_right) {
#pragma clang fp contract(off) reassociate(off)
    // Past 2²⁹ Jacobi's squares of Aᵀ × A overflow, so A shrinks by a power of two, as in serial
    float scaled[9], largest = 0, shrink = 1;
    for (uint cell = 0; cell != 9; ++cell) largest = fmax(largest, fabs(input[cell]));
    while (largest * shrink > 0x1p29f) shrink *= 0x1p-16f;
    thread float const *a = input;
    if (shrink != 1) {
        for (uint cell = 0; cell != 9; ++cell) scaled[cell] = input[cell] * shrink;
        a = scaled;
    }
    float ata[9], quaternion[4] = {0, 0, 0, 1}, product[9];
    for (uint row = 0; row != 3; ++row)
        for (uint column = row; column != 3; ++column)
            ata[row * 3 + column] = nk_sum_three_products_f32_metal_(a[row], a[column], a[3 + row], a[3 + column],
                                                                     a[6 + row], a[6 + column]);
    float s[6] = {ata[0], ata[1], ata[4], ata[2], ata[5], ata[8]};
    for (uint iteration = 0; iteration != 16; ++iteration) {
        nk_jacobi_conjugation_f32_metal_(0, 1, 2, s, quaternion);
        nk_jacobi_conjugation_f32_metal_(1, 2, 0, s, quaternion);
        nk_jacobi_conjugation_f32_metal_(2, 0, 1, s, quaternion);
        float const off_diagonal = s[1] * s[1] + s[3] * s[3] + s[4] * s[4];
        float const diagonal = s[0] * s[0] + s[2] * s[2] + s[5] * s[5];
        if (off_diagonal <= 0x1p-24f * 0x1p-24f * diagonal) break;
    }
    float const norm = rsqrt(
        nk_sum_two_products_f32_metal_(quaternion[0], quaternion[0], quaternion[1], quaternion[1]) +
        nk_sum_two_products_f32_metal_(quaternion[2], quaternion[2], quaternion[3], quaternion[3]));
    quaternion[0] *= norm, quaternion[1] *= norm, quaternion[2] *= norm, quaternion[3] *= norm;
    nk_quaternion_to_mat3x3_f32_metal_(quaternion, svd_right);
    for (uint row = 0; row != 3; ++row)
        for (uint column = 0; column != 3; ++column)
            product[row * 3 + column] = nk_sum_three_products_f32_metal_(a[row * 3], svd_right[column], a[row * 3 + 1],
                                                                         svd_right[3 + column], a[row * 3 + 2],
                                                                         svd_right[6 + column]);
    nk_sort_singular_values_f32_metal_(product, svd_right);
    float const squared_0 = product[0] * product[0] + product[3] * product[3] + product[6] * product[6];
    float const squared_1 = product[1] * product[1] + product[4] * product[4] + product[7] * product[7];
    float const squared_2 = product[2] * product[2] + product[5] * product[5] + product[8] * product[8];
    nk_qr_orthogonal_factor_f32_metal_(product, svd_left);
    svd_diagonal[0] = sqrt(squared_0) / shrink, svd_diagonal[4] = sqrt(squared_1) / shrink;
    svd_diagonal[8] = sqrt(squared_2) / shrink;
}

inline float nk_det3x3_f32_metal_(thread float const *m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

inline void nk_rotation_from_svd_f32_metal_(thread float const *svd_left, thread float const *svd_right,
                                            thread float *rotation) {
    for (uint row = 0; row != 3; ++row)
        for (uint column = 0; column != 3; ++column)
            rotation[row * 3 + column] = nk_sum_three_products_f32_metal_(
                svd_right[row * 3], svd_left[column * 3], svd_right[row * 3 + 1], svd_left[column * 3 + 1],
                svd_right[row * 3 + 2], svd_left[column * 3 + 2]);
}

#pragma endregion SVD F32

#pragma region Dynamic Programs

/** Lanes of every Apple simdgroup, which runs each call. */
constant uint nk_alignments_lanes_metal_k = 32;

/** The step bits a cell records, as @c serial.h numbers them. */
constant uchar nk_alignments_diagonal_metal_k = 1, nk_alignments_up_metal_k = 2, nk_alignments_left_metal_k = 3,
               nk_alignments_left_extends_metal_k = 4, nk_alignments_up_extends_metal_k = 8;

/** The launch record of a program, laid out as the launcher's record of the same name. */
struct nk_alignments_arguments_metal_t {
    ulong rows, columns, stride;
    float gap_open, gap_extend;
    uint warping, banded;
};

/** Orders the simdgroup's writes to the scratch before any lane reads them. */
inline void nk_alignments_sync_metal_() { simdgroup_barrier(mem_flags::mem_device); }

/** The bits of the @c f64 equal to @p value , which Apple GPUs cannot form in hardware: exact for
 *  every finite value, the infinities and NaN. */
inline ulong nk_alignments_f64_bits_metal_(float value) {
    uint const bits = as_type<uint>(value);
    ulong const sign = ulong(bits >> 31) << 63;
    uint const exponent = (bits >> 23) & 0xFFu, mantissa = bits & 0x7FFFFFu;
    if (exponent == 0xFFu) return sign | (0x7FFull << 52) | (ulong(mantissa) << 29);
    if (exponent) return sign | (ulong(exponent + 896) << 52) | (ulong(mantissa) << 29);
    if (!mantissa) return sign;
    // A subnormal f32 is a normal f64 once its leading bit moves into the implicit one
    uint const shift = clz(mantissa) - 8;
    return sign | (ulong(897 - shift) << 52) | (ulong((mantissa << shift) & 0x7FFFFFu) << 29);
}

/** The power of two whose product with @p largest lands in [1, 2), or [2, 4) in the top binade, and
 *  1 for zero or non-finite magnitudes, as @c nk_alignments_rebase_serial_ picks it in @c f32 . */
inline float nk_alignments_rebase_metal_(float largest) {
    uint exponent = (as_type<uint>(largest) >> 23) & 0xFFu;
    if (!(largest > 0) || exponent == 0xFFu) return 1;
    if (exponent == 0) exponent = 1;
    // The top binade takes 2⁻¹²⁶ rather than a subnormal 2⁻¹²⁷, which Apple GPUs flush to zero
    uint const inverse = 254 - exponent;
    return as_type<float>((inverse ? inverse : 1u) << 23);
}

/** The bits of the @c f64 equal to @p value over the power of two @p rebase , restored in the
 *  @c f64 exponent, where a finite result past the @c f32 range stays finite. */
inline ulong nk_alignments_restore_f64_bits_metal_(float value, float rebase) {
    ulong const bits = nk_alignments_f64_bits_metal_(value);
    long const exponent = long((bits >> 52) & 0x7FFull);
    if (!exponent || exponent == 0x7FF) return bits;
    long const shift = long((as_type<uint>(rebase) >> 23) & 0xFFu) - 127;
    return (bits & ~(0x7FFull << 52)) | (ulong(exponent - shift) << 52);
}

/** The scratch of a program over @p rows × @p columns : the exchange of 8 values per lane, two
 *  carried rows each of values and upper gaps, the last column and row, and the step bytes. */
inline ulong nk_alignments_scratch_bytes_metal_(ulong rows, ulong columns) {
    ulong const carry_bytes = nk::round_up_to_multiple((columns + 1) * 4, 64ul);
    return 8 * nk_alignments_lanes_metal_k * 4 + 4 * carry_bytes + nk::round_up_to_multiple(rows * 4, 64ul) +
           nk::round_up_to_multiple(columns * 4, 64ul) + nk::round_up_to_multiple(rows * columns, 64ul);
}

/** @copydoc nk_warping_trace_serial_ */
inline ulong nk_warping_trace_metal_(device uchar const *steps, ulong columns, ulong row, ulong column,
                                     device uint *path_rows, device uint *path_columns) {
    ulong count = 0;
    for (ulong row_next = row + 1, column_next = column + 1; row_next && column_next;) {
        uchar const step = steps[(row_next - 1) * columns + column_next - 1];
        path_rows[count] = uint(row_next - 1), path_columns[count] = uint(column_next - 1), ++count;
        if (step != nk_alignments_left_metal_k) --row_next;
        if (step != nk_alignments_up_metal_k) --column_next;
        if (row_next == 1 && column_next == 1) {
            path_rows[count] = 0, path_columns[count] = 0, ++count;
            break;
        }
    }
    for (ulong front = 0, back = count; front + 1 < back; ++front, --back) {
        uint const front_row = path_rows[front], front_column = path_columns[front];
        path_rows[front] = path_rows[back - 1], path_columns[front] = path_columns[back - 1];
        path_rows[back - 1] = front_row, path_columns[back - 1] = front_column;
    }
    return count;
}

/** @copydoc nk_alignment_trace_serial_ */
inline ulong nk_alignment_trace_metal_(device uchar const *steps, ulong columns, ulong row, ulong column,
                                       device uint *path_rows, device uint *path_columns) {
    ulong count = 0;
    uchar state = nk_alignments_diagonal_metal_k;
    for (ulong row_next = row + 1, column_next = column + 1; row_next && column_next;) {
        uchar const step = steps[(row_next - 1) * columns + column_next - 1];
        if (state == nk_alignments_diagonal_metal_k) state = step & 3;
        if (state == nk_alignments_diagonal_metal_k) {
            path_rows[count] = uint(row_next - 1), path_columns[count] = uint(column_next - 1), ++count;
            --row_next, --column_next;
        }
        else if (state == nk_alignments_left_metal_k) {
            if (!(step & nk_alignments_left_extends_metal_k)) state = nk_alignments_diagonal_metal_k;
            --column_next;
        }
        else {
            if (!(step & nk_alignments_up_extends_metal_k)) state = nk_alignments_diagonal_metal_k;
            --row_next;
        }
    }
    for (ulong front = 0, back = count; front + 1 < back; ++front, --back) {
        uint const front_row = path_rows[front], front_column = path_columns[front];
        path_rows[front] = path_rows[back - 1], path_columns[front] = path_columns[back - 1];
        path_rows[back - 1] = front_row, path_columns[back - 1] = front_column;
    }
    return count;
}

/** Chooses a warping cell from its least neighbor as @c serial.h does, and records its step. */
inline float nk_warping_cell_metal_(float cost, float diagonal, float left, float up, device uchar &step) {
    float value;
    if (diagonal <= left && diagonal <= up) value = diagonal, step = nk_alignments_diagonal_metal_k;
    else if (left <= up) value = left, step = nk_alignments_left_metal_k;
    else value = up, step = nk_alignments_up_metal_k;
    return value + cost;
}

/** Chooses an affine alignment cell from its neighbors as @c serial.h does, recording its step. */
inline float nk_alignment_cell_metal_(float score, float gap_open, float gap_extend, float diagonal, float left,
                                      float up, float above_gap, thread float &left_gap, thread float &up_gap,
                                      device uchar &step) {
    float value;
    uchar choice = 0;
    float const left_open = left - gap_open, left_extend = left_gap - gap_extend;
    if (left_open >= left_extend) left_gap = left_open;
    else left_gap = left_extend, choice |= nk_alignments_left_extends_metal_k;
    float const up_open = up - gap_open, up_extend = above_gap - gap_extend;
    if (up_open >= up_extend) up_gap = up_open;
    else up_gap = up_extend, choice |= nk_alignments_up_extends_metal_k;
    float const matched = diagonal == -INFINITY ? -INFINITY : diagonal + score;
    if (matched >= left_gap && matched >= up_gap) value = matched, choice |= nk_alignments_diagonal_metal_k;
    else if (left_gap >= up_gap) value = left_gap, choice |= nk_alignments_left_metal_k;
    else value = up_gap, choice |= nk_alignments_up_metal_k;
    step = choice;
    return value;
}

/** One alignment or warping call of @c f32 cells on a simdgroup, each lane passing its @p lane ,
 *  over @c nk_alignments_scratch_bytes_metal_ bytes of @p scratch . The lanes sweep bands of 32
 *  rows in a wavefront one column apart, each cell choosing and rounding as @c serial.h does, in
 *  @c f32 , the widest type Apple GPUs have. Returns the bits of the @c f64 result on every lane,
 *  and lane 0 writes the path and its count. An invalid band, which the host cannot read to
 *  refuse, gives NaN. */
inline ulong nk_alignments_simdgroup_f32_metal_(device float const *matrix,
                                                constant nk_alignments_arguments_metal_t &arguments,
                                                device uint const *band_begins, device uint const *band_ends,
                                                device uint *path_rows, device uint *path_columns,
                                                device ulong *path_count, device uchar *scratch, uint lane) {
    uint const lanes = nk_alignments_lanes_metal_k;
    ulong const rows = arguments.rows, columns = arguments.columns, stride = arguments.stride / 4;
    bool const warping = arguments.warping != 0, banded = arguments.banded != 0;
    float largest = 0;
    uint refused = nk_alignments_nan_f32_metal_(arguments.gap_open) ||
                   nk_alignments_nan_f32_metal_(arguments.gap_extend);
    for (ulong cell = lane; cell < rows * columns; cell += lanes) {
        float const value = matrix[(cell / columns) * stride + cell % columns];
        if (nk_alignments_nan_f32_metal_(value)) refused = 1;
        else if (fabs(value) > largest && fabs(value) < INFINITY) largest = fabs(value);
    }
    if (banded)
        for (ulong row = lane; row < rows; row += lanes)
            if (band_begins[row] > band_ends[row] || band_ends[row] > columns) refused = 1;
    largest = simd_max(largest), refused = simd_max(refused);
    if (refused) {
        if (lane == 0) *path_count = 0;
        return nk_alignments_f64_bits_metal_(NAN);
    }
    if (!rows || !columns) {
        if (lane == 0) *path_count = 0;
        return nk_alignments_f64_bits_metal_(warping ? INFINITY : 0);
    }
    float const rebase = nk_alignments_rebase_metal_(largest);
    float const gap_open = arguments.gap_open * rebase, gap_extend = arguments.gap_extend * rebase;
    float const outside = warping ? INFINITY : -INFINITY, virtual_column = warping ? INFINITY : 0;
    ulong const carry_stride = nk::round_up_to_multiple((columns + 1) * 4, 64ul) / 4;
    device float *shared = (device float *)scratch;
    device float *carries = shared + 8 * lanes;
    device float *last_column = carries + 4 * carry_stride;
    device float *last_row = last_column + nk::round_up_to_multiple(rows * 4, 64ul) / 4;
    device uchar *steps = (device uchar *)(last_row + nk::round_up_to_multiple(columns * 4, 64ul) / 4);
    // The virtual row above the first: zeros for an alignment, the anchor alone for warping
    for (ulong index = lane; index <= columns; index += lanes)
        carries[index] = warping ? (index ? INFINITY : 0.0f) : 0.0f, carries[2 * carry_stride + index] = -INFINITY;
    nk_alignments_sync_metal_();
    for (ulong band = 0; band * lanes < rows; ++band) {
        ulong const row = band * lanes + lane, read = band & 1, write = read ^ 1;
        ulong const begin = row < rows && banded ? band_begins[row] : 0;
        ulong const end = row < rows ? (banded ? band_ends[row] : columns) : 0;
        float left = virtual_column, left_gap = -INFINITY, up_before = virtual_column;
        for (ulong sweep = 0; sweep != columns + lanes; ++sweep) {
            long const column = long(sweep) - long(lane) - 1;
            uint const parity = uint(sweep & 1);
            // Load neighbours of live columns alone, never an unwritten exchange or a dead carry
            float up = outside, above_gap = -INFINITY, diagonal = up_before;
            if (lane == 0 && column >= 0 && ulong(column) < columns) {
                ulong const index = ulong(column);
                up = carries[read * carry_stride + index + 1];
                above_gap = carries[(2 + read) * carry_stride + index + 1];
                diagonal = carries[read * carry_stride + index];
            }
            else if (lane != 0 && column >= -1 && column < long(columns)) {
                uint const slot = (parity ^ 1) * lanes + lane - 1;
                up = shared[slot], above_gap = shared[4 * lanes + slot];
            }
            float value = outside, up_gap = -INFINITY;
            bool const inside = row < rows && column >= 0 && ulong(column) < columns;
            ulong const cell = inside ? ulong(column) : 0;
            if (column == -1) value = virtual_column, left_gap = -INFINITY;
            else if (inside && cell >= begin && cell < end) {
                float const score = matrix[row * stride + cell] * rebase;
                device uchar &step = steps[row * columns + cell];
                value = warping ? nk_warping_cell_metal_(score, diagonal, left, up, step)
                                : nk_alignment_cell_metal_(score, gap_open, gap_extend, diagonal, left, up, above_gap,
                                                           left_gap, up_gap, step);
            }
            else if (inside) left_gap = -INFINITY;
            if (inside && cell + 1 == columns) last_column[row] = value;
            if (inside && row + 1 == rows) last_row[cell] = value;
            if (lane + 1 == lanes && column >= -1 && column < long(columns)) {
                carries[write * carry_stride + ulong(column + 1)] = value;
                carries[(2 + write) * carry_stride + ulong(column + 1)] = up_gap;
            }
            shared[parity * lanes + lane] = value, shared[4 * lanes + parity * lanes + lane] = up_gap;
            if (column >= -1) left = value;
            up_before = up;
            nk_alignments_sync_metal_();
        }
    }
    if (warping) {
        float const total = last_column[rows - 1];
        if (lane == 0)
            *path_count = total == INFINITY || nk_alignments_nan_f32_metal_(total)
                              ? 0
                              : nk_warping_trace_metal_(steps, columns, rows - 1, columns - 1, path_rows, path_columns);
        nk_alignments_sync_metal_();
        return nk_alignments_restore_f64_bits_metal_(total, rebase);
    }
    float best = 0;
    ulong best_row = rows, best_column = columns;
    for (ulong row = 0; row != rows; ++row)
        if (last_column[row] > best) best = last_column[row], best_row = row, best_column = columns - 1;
    for (ulong column = 0; column != columns; ++column)
        if (last_row[column] > best) best = last_row[column], best_row = rows - 1, best_column = column;
    if (lane == 0)
        *path_count = best_row == rows
                          ? 0
                          : nk_alignment_trace_metal_(steps, columns, best_row, best_column, path_rows, path_columns);
    nk_alignments_sync_metal_();
    return nk_alignments_restore_f64_bits_metal_(best, rebase);
}

kernel void nk_alignments_f32_metal_kernel_(
    device float const *matrix [[buffer(0)]], device uint const *band_begins [[buffer(1)]],
    device uint const *band_ends [[buffer(2)]], device uint *path_rows [[buffer(3)]],
    device uint *path_columns [[buffer(4)]], device ulong *path_count [[buffer(5)]], device ulong *result [[buffer(6)]],
    device uchar *scratch [[buffer(7)]], constant nk_alignments_arguments_metal_t &arguments [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const bits = nk_alignments_simdgroup_f32_metal_(matrix, arguments, band_begins, band_ends, path_rows,
                                                          path_columns, path_count, scratch, lane);
    if (lane == 0) *result = bits;
}

#pragma endregion Dynamic Programs

#pragma region Superposition

/** The launch record of a superposition, laid out as the launcher's record of the same name. */
struct nk_superposition_arguments_metal_t {
    ulong a_count, b_count, pairs;
};

/** The proper rigid fit taking the paired points of @p a_points onto @p b_points on a simdgroup,
 *  as @c nk_superposition_chains_serial_ fits it in @c f32 : rebased per chain by powers of two,
 *  each lane summing a stride of the pairs. Every lane gets the fit; NaN for a non-finite matched
 *  point or an index past its chain, which the host cannot read to refuse. */
inline void nk_superposition_simdgroup_f32_metal_(device float const *a_points, device float const *b_points,
                                                  device uint const *pairs_a, device uint const *pairs_b, ulong a_count,
                                                  ulong b_count, ulong pairs, uint lane, thread float *rotation,
                                                  thread float *translation, thread float &rmsd) {
    uint const lanes = nk_alignments_lanes_metal_k;
    float a_largest = 0, b_largest = 0;
    uint undefined = 0;
    for (ulong pair = lane; pair < pairs; pair += lanes) {
        if (pairs_a[pair] >= a_count || pairs_b[pair] >= b_count) {
            undefined = 1;
            continue;
        }
        for (uint axis = 0; axis != 3; ++axis) {
            float const a_value = a_points[pairs_a[pair] * 3 + axis], b_value = b_points[pairs_b[pair] * 3 + axis];
            if (!nk_alignments_finite_f32_metal_(a_value) || !nk_alignments_finite_f32_metal_(b_value)) undefined = 1;
            else a_largest = max(a_largest, fabs(a_value)), b_largest = max(b_largest, fabs(b_value));
        }
    }
    undefined = simd_max(undefined), a_largest = simd_max(a_largest), b_largest = simd_max(b_largest);
    for (uint cell = 0; cell != 9; ++cell) rotation[cell] = undefined ? NAN : (cell % 4 ? 0.0f : 1.0f);
    for (uint axis = 0; axis != 3; ++axis) translation[axis] = undefined ? NAN : 0.0f;
    rmsd = undefined ? NAN : 0.0f;
    if (undefined || !pairs) return;
    float const a_rebase = nk_alignments_rebase_metal_(a_largest), b_rebase = nk_alignments_rebase_metal_(b_largest);
    float const common_rebase = min(a_rebase, b_rebase);
    float sums[6] = {0, 0, 0, 0, 0, 0};
    for (ulong pair = lane; pair < pairs; pair += lanes)
        for (uint axis = 0; axis != 3; ++axis)
            sums[axis] += a_points[pairs_a[pair] * 3 + axis] * a_rebase,
                sums[3 + axis] += b_points[pairs_b[pair] * 3 + axis] * b_rebase;
    float a_centroid[3], b_centroid[3];
    for (uint axis = 0; axis != 3; ++axis)
        a_centroid[axis] = simd_sum(sums[axis]) / float(pairs),
        b_centroid[axis] = simd_sum(sums[3 + axis]) / float(pairs);
    if (pairs >= 3) {
        float products[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (ulong pair = lane; pair < pairs; pair += lanes) {
            float a_point[3], b_point[3];
            for (uint axis = 0; axis != 3; ++axis)
                a_point[axis] = a_points[pairs_a[pair] * 3 + axis] * a_rebase - a_centroid[axis],
                b_point[axis] = b_points[pairs_b[pair] * 3 + axis] * b_rebase - b_centroid[axis];
            for (uint cell = 0; cell != 9; ++cell) products[cell] += a_point[cell / 3] * b_point[cell % 3];
        }
        for (uint cell = 0; cell != 9; ++cell) products[cell] = simd_sum(products[cell]);
        float svd_left[9], svd_diagonal[9], svd_right[9];
        nk_svd3x3_f32_metal_(products, svd_left, svd_diagonal, svd_right);
        nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
        if (nk_det3x3_f32_metal_(rotation) < 0) {
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];
            nk_rotation_from_svd_f32_metal_(svd_left, svd_right, rotation);
        }
    }
    float const a_to_common = common_rebase / a_rebase, b_to_common = common_rebase / b_rebase;
    for (uint axis = 0; axis != 3; ++axis) {
        float const rotated = rotation[axis * 3] * a_centroid[0] + rotation[axis * 3 + 1] * a_centroid[1] +
                              rotation[axis * 3 + 2] * a_centroid[2];
        translation[axis] = (b_centroid[axis] * b_to_common - rotated * a_to_common) / common_rebase;
    }
    float squares = 0;
    for (ulong pair = lane; pair < pairs; pair += lanes) {
        float a_point[3], b_point[3];
        for (uint axis = 0; axis != 3; ++axis)
            a_point[axis] = (a_points[pairs_a[pair] * 3 + axis] * a_rebase - a_centroid[axis]) * a_to_common,
            b_point[axis] = (b_points[pairs_b[pair] * 3 + axis] * b_rebase - b_centroid[axis]) * b_to_common;
        for (uint axis = 0; axis != 3; ++axis) {
            float const delta = rotation[axis * 3] * a_point[0] + rotation[axis * 3 + 1] * a_point[1] +
                                rotation[axis * 3 + 2] * a_point[2] - b_point[axis];
            squares += delta * delta;
        }
    }
    rmsd = precise::sqrt(simd_sum(squares) / float(pairs)) / common_rebase;
}

kernel void nk_superposition_f32_metal_kernel_(
    device float const *a_points [[buffer(0)]], device float const *b_points [[buffer(1)]],
    device uint const *pairs_a [[buffer(2)]], device uint const *pairs_b [[buffer(3)]],
    device ulong *rotation_bits [[buffer(4)]], device ulong *translation_bits [[buffer(5)]],
    device ulong *rmsd_bits [[buffer(6)]], constant nk_superposition_arguments_metal_t &arguments [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]]) {
    float rotation[9], translation[3], rmsd;
    nk_superposition_simdgroup_f32_metal_(a_points, b_points, pairs_a, pairs_b, arguments.a_count, arguments.b_count,
                                          arguments.pairs, lane, rotation, translation, rmsd);
    if (lane != 0) return;
    for (uint cell = 0; cell != 9; ++cell) rotation_bits[cell] = nk_alignments_f64_bits_metal_(rotation[cell]);
    for (uint axis = 0; axis != 3; ++axis) translation_bits[axis] = nk_alignments_f64_bits_metal_(translation[axis]);
    *rmsd_bits = nk_alignments_f64_bits_metal_(rmsd);
}

#pragma endregion Superposition
