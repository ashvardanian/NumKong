/**
 *  @file include/numkong/spatials/rvv.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for RISC-V Vector, RVV.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_RVV_H
#define NUMKONG_SPATIALS_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/dots/serial.h" // `nk_cross_packed_buffer_header_t`
#include "numkong/dots/rvv.h"    // `nk_dot_scaled_f32_state_rvv_t`
#include "numkong/spatial/rvv.h" // `nk_angular_nvfp4_pair_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/** Angular distances of one f32 register group from dots and squared norms, as the serial ones. */
NUMKONG_INLINE vfloat32m1_t nk_angular_f32m1_from_dot_rvv_(vfloat32m1_t dots_f32m1, nk_f32_t query_norm_sq_f32,
                                                           vfloat32m1_t target_norms_sq_f32m1, size_t vector_length) {
    // The Newton steps turn the estimate of 0 for an infinite input into NaN
    vfloat32m1_t target_rsqrt_f32m1 = nk_rsqrt_f32m1_rvv_(target_norms_sq_f32m1, vector_length);
    vbool32_t infinite_b32 = __riscv_vmfeq_vf_f32m1_b32(target_norms_sq_f32m1, NUMKONG_F32_INF, vector_length);
    target_rsqrt_f32m1 = __riscv_vfmerge_vfm_f32m1(target_rsqrt_f32m1, 0.0f, infinite_b32, vector_length);
    vfloat32m1_t rsqrt_f32m1 = __riscv_vfmul_vf_f32m1(target_rsqrt_f32m1, nk_rsqrt_f32_rvv_(query_norm_sq_f32),
                                                      vector_length);
    vfloat32m1_t angular_f32m1 = __riscv_vfrsub_vf_f32m1(__riscv_vfmul_vv_f32m1(dots_f32m1, rsqrt_f32m1, vector_length),
                                                         1.0f, vector_length);
    vbool32_t target_zero_b32 = __riscv_vmfeq_vf_f32m1_b32(target_norms_sq_f32m1, 0.0f, vector_length);
    vbool32_t one_b32 = __riscv_vmor_mm_b32(target_zero_b32,
                                            __riscv_vmfeq_vf_f32m1_b32(dots_f32m1, 0.0f, vector_length), vector_length);
    if (query_norm_sq_f32 == 0.0f) one_b32 = __riscv_vmset_m_b32(vector_length);
    angular_f32m1 = __riscv_vfmerge_vfm_f32m1(angular_f32m1, 1.0f, one_b32, vector_length);
    if (query_norm_sq_f32 == 0.0f)
        angular_f32m1 = __riscv_vfmerge_vfm_f32m1(angular_f32m1, 0.0f, target_zero_b32, vector_length);
    angular_f32m1 = __riscv_vmerge_vvm_f32m1(
        angular_f32m1, dots_f32m1, __riscv_vmfne_vv_f32m1_b32(dots_f32m1, dots_f32m1, vector_length), vector_length);
    // `vfmax` would return the other operand for a NaN, so the clamp is a merge
    return __riscv_vfmerge_vfm_f32m1(angular_f32m1, 0.0f,
                                     __riscv_vmflt_vf_f32m1_b32(angular_f32m1, 0.0f, vector_length), vector_length);
}

/** Angular distances of one f64 register group from dots and squared norms, as the serial ones. */
NUMKONG_INLINE vfloat64m1_t nk_angular_f64m1_from_dot_rvv_(vfloat64m1_t dots_f64m1, nk_f64_t query_norm_sq_f64,
                                                           vfloat64m1_t target_norms_sq_f64m1, size_t vector_length) {
    vfloat64m1_t target_rsqrt_f64m1 = nk_rsqrt_f64m1_rvv_(target_norms_sq_f64m1, vector_length);
    vbool64_t infinite_b64 = __riscv_vmfeq_vf_f64m1_b64(target_norms_sq_f64m1, NUMKONG_F64_INF, vector_length);
    target_rsqrt_f64m1 = __riscv_vfmerge_vfm_f64m1(target_rsqrt_f64m1, 0.0, infinite_b64, vector_length);
    vfloat64m1_t rsqrt_f64m1 = __riscv_vfmul_vf_f64m1(target_rsqrt_f64m1, nk_rsqrt_f64_rvv_(query_norm_sq_f64),
                                                      vector_length);
    vfloat64m1_t angular_f64m1 = __riscv_vfrsub_vf_f64m1(__riscv_vfmul_vv_f64m1(dots_f64m1, rsqrt_f64m1, vector_length),
                                                         1.0, vector_length);
    vbool64_t target_zero_b64 = __riscv_vmfeq_vf_f64m1_b64(target_norms_sq_f64m1, 0.0, vector_length);
    vbool64_t one_b64 = __riscv_vmor_mm_b64(target_zero_b64, __riscv_vmfeq_vf_f64m1_b64(dots_f64m1, 0.0, vector_length),
                                            vector_length);
    if (query_norm_sq_f64 == 0.0) one_b64 = __riscv_vmset_m_b64(vector_length);
    angular_f64m1 = __riscv_vfmerge_vfm_f64m1(angular_f64m1, 1.0, one_b64, vector_length);
    if (query_norm_sq_f64 == 0.0)
        angular_f64m1 = __riscv_vfmerge_vfm_f64m1(angular_f64m1, 0.0, target_zero_b64, vector_length);
    angular_f64m1 = __riscv_vmerge_vvm_f64m1(
        angular_f64m1, dots_f64m1, __riscv_vmfne_vv_f64m1_b64(dots_f64m1, dots_f64m1, vector_length), vector_length);
    return __riscv_vfmerge_vfm_f64m1(angular_f64m1, 0.0, __riscv_vmflt_vf_f64m1_b64(angular_f64m1, 0.0, vector_length),
                                     vector_length);
}

/** Angular distances of one i32 dot register group with u32 norms. Widening @c vwmul keeps ab
 *  and d² exact, so @c vfncvt rounds the gap ab − d² once, and FMA keeps the rest in f32. */
NUMKONG_INLINE vfloat32m1_t nk_angular_i32m1_from_dot_rvv_(vint32m1_t dots_i32m1, nk_u32_t query_norm_sq,
                                                           vuint32m1_t target_norms_sq_u32m1, size_t vector_length) {
    // A zero norm gives 1, and two zero norms give 0
    vbool32_t const target_zero_b32 = __riscv_vmseq_vx_u32m1_b32(target_norms_sq_u32m1, 0, vector_length);
    if (query_norm_sq == 0)
        return __riscv_vfmerge_vfm_f32m1(__riscv_vfmv_v_f_f32m1(1.0f, vector_length), 0.0f, target_zero_b32,
                                         vector_length);
    vuint64m2_t const product_u64m2 = __riscv_vwmulu_vx_u64m2(target_norms_sq_u32m1, query_norm_sq, vector_length);
    // Cauchy–Schwarz keeps the gap non-negative
    vuint64m2_t const gap_u64m2 = __riscv_vsub_vv_u64m2(
        product_u64m2,
        __riscv_vreinterpret_v_i64m2_u64m2(__riscv_vwmul_vv_i64m2(dots_i32m1, dots_i32m1, vector_length)),
        vector_length);
    vfloat32m1_t const product_f32m1 = __riscv_vfncvt_f_xu_w_f32m1(product_u64m2, vector_length);
    vfloat32m1_t const dots_f32m1 = __riscv_vfcvt_f_x_v_f32m1(dots_i32m1, vector_length);
    vfloat32m1_t const norm_f32m1 = __riscv_vfsqrt_v_f32m1(product_f32m1, vector_length);
    // A positive dot takes (ab − d²) / (ab + d × s), any other 1 + |d| / s
    vbool32_t const nonpositive_b32 = __riscv_vmsle_vx_i32m1_b32(dots_i32m1, 0, vector_length);
    vfloat32m1_t const numerator_f32m1 = __riscv_vmerge_vvm_f32m1(__riscv_vfncvt_f_xu_w_f32m1(gap_u64m2, vector_length),
                                                                  __riscv_vfneg_v_f32m1(dots_f32m1, vector_length),
                                                                  nonpositive_b32, vector_length);
    vfloat32m1_t const denominator_f32m1 = __riscv_vmerge_vvm_f32m1(
        __riscv_vfmacc_vv_f32m1(product_f32m1, dots_f32m1, norm_f32m1, vector_length), norm_f32m1, nonpositive_b32,
        vector_length);
    vfloat32m1_t angular_f32m1 = __riscv_vfdiv_vv_f32m1(numerator_f32m1, denominator_f32m1, vector_length);
    angular_f32m1 = __riscv_vfadd_vf_f32m1_mu(nonpositive_b32, angular_f32m1, angular_f32m1, 1.0f, vector_length);
    return __riscv_vfmerge_vfm_f32m1(angular_f32m1, 1.0f, target_zero_b32, vector_length);
}

/** Angular distances of one u32 dot register group with u32 norms. Widening @c vwmulu keeps ab
 *  and d² exact, so @c vfncvt rounds the gap ab − d² once, and FMA keeps the rest in f32. */
NUMKONG_INLINE vfloat32m1_t nk_angular_u32m1_from_dot_rvv_(vuint32m1_t dots_u32m1, nk_u32_t query_norm_sq,
                                                           vuint32m1_t target_norms_sq_u32m1, size_t vector_length) {
    // A zero norm or a zero dot gives 1, and two zero norms give 0
    vbool32_t const target_zero_b32 = __riscv_vmseq_vx_u32m1_b32(target_norms_sq_u32m1, 0, vector_length);
    if (query_norm_sq == 0)
        return __riscv_vfmerge_vfm_f32m1(__riscv_vfmv_v_f_f32m1(1.0f, vector_length), 0.0f, target_zero_b32,
                                         vector_length);
    vuint64m2_t const product_u64m2 = __riscv_vwmulu_vx_u64m2(target_norms_sq_u32m1, query_norm_sq, vector_length);
    // Cauchy–Schwarz keeps the gap non-negative
    vuint64m2_t const gap_u64m2 = __riscv_vsub_vv_u64m2(
        product_u64m2, __riscv_vwmulu_vv_u64m2(dots_u32m1, dots_u32m1, vector_length), vector_length);
    vfloat32m1_t const product_f32m1 = __riscv_vfncvt_f_xu_w_f32m1(product_u64m2, vector_length);
    vfloat32m1_t const norm_f32m1 = __riscv_vfsqrt_v_f32m1(product_f32m1, vector_length);
    // (ab − d²) / (ab + d × s) keeps the small angles that 1 − d / s cancels
    vfloat32m1_t const angular_f32m1 = __riscv_vfdiv_vv_f32m1(
        __riscv_vfncvt_f_xu_w_f32m1(gap_u64m2, vector_length),
        __riscv_vfmacc_vv_f32m1(product_f32m1, __riscv_vfcvt_f_xu_v_f32m1(dots_u32m1, vector_length), norm_f32m1,
                                vector_length),
        vector_length);
    vbool32_t const one_b32 = __riscv_vmor_mm_b32(
        target_zero_b32, __riscv_vmseq_vx_u32m1_b32(dots_u32m1, 0, vector_length), vector_length);
    return __riscv_vfmerge_vfm_f32m1(angular_f32m1, 1.0f, one_b32, vector_length);
}

/** Euclidean distances of one i32 dot register group with u32 norms. Widening adds make the 34-bit
 *  q + t − 2d exact in 64 bits, and @c vfncvt rounds it once, in fewer ops than 16-bit halves. */
NUMKONG_INLINE vfloat32m1_t nk_euclidean_i32m1_from_dot_rvv_(vint32m1_t dots_i32m1, nk_u32_t query_norm_sq,
                                                             vuint32m1_t target_norms_sq_u32m1, size_t vector_length) {
    vint64m2_t const distance_sq_i64m2 = __riscv_vsub_vv_i64m2(
        __riscv_vreinterpret_v_u64m2_i64m2(
            __riscv_vwaddu_vx_u64m2(target_norms_sq_u32m1, query_norm_sq, vector_length)),
        __riscv_vwadd_vv_i64m2(dots_i32m1, dots_i32m1, vector_length), vector_length);
    return __riscv_vfsqrt_v_f32m1(__riscv_vfncvt_f_x_w_f32m1(distance_sq_i64m2, vector_length), vector_length);
}

/** Euclidean distances of one u32 dot register group with u32 norms. Widening adds make the 33-bit
 *  q + t − 2d exact in 64 bits, and @c vfncvt rounds it once, in fewer ops than 16-bit halves. */
NUMKONG_INLINE vfloat32m1_t nk_euclidean_u32m1_from_dot_rvv_(vuint32m1_t dots_u32m1, nk_u32_t query_norm_sq,
                                                             vuint32m1_t target_norms_sq_u32m1, size_t vector_length) {
    vuint64m2_t const distance_sq_u64m2 = __riscv_vsub_vv_u64m2(
        __riscv_vwaddu_vx_u64m2(target_norms_sq_u32m1, query_norm_sq, vector_length),
        __riscv_vwaddu_vv_u64m2(dots_u32m1, dots_u32m1, vector_length), vector_length);
    return __riscv_vfsqrt_v_f32m1(__riscv_vfncvt_f_xu_w_f32m1(distance_sq_u64m2, vector_length), vector_length);
}

#pragma region F32 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_f32_rvv_(nk_f32_t const *a, void const *b_packed, nk_f64_t *c,
                                                         nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f64_t const *target_norms = (nk_f64_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f32_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_f32_t const *a_row = a + row_index * a_stride_elements;
        nk_f64_t *result_row = c + row_index * c_stride_elements;
        nk_f64_t query_norm_sq_f64 = nk_dots_reduce_sumsq_f32_rvv_(a_row, depth, sizeof(nk_f32_t));
        nk_size_t count_columns = columns;
        nk_f64_t *result_ptr = result_row;
        nk_f64_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e64m1(count_columns);
            vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
            vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
            vfloat64m1_t angular_f64m1 = nk_angular_f64m1_from_dot_rvv_(dots_f64m1, query_norm_sq_f64,
                                                                        target_norms_sq_f64m1, vector_length);
            __riscv_vse64_v_f64m1(result_ptr, angular_f64m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_f32_rvv_(nk_f32_t const *a, void const *b_packed, nk_f64_t *c,
                                                           nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f64_t const *target_norms = (nk_f64_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f32_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_f32_t const *a_row = a + row_index * a_stride_elements;
        nk_f64_t *result_row = c + row_index * c_stride_elements;
        nk_f64_t query_norm_sq_f64 = nk_dots_reduce_sumsq_f32_rvv_(a_row, depth, sizeof(nk_f32_t));
        nk_size_t count_columns = columns;
        nk_f64_t *result_ptr = result_row;
        nk_f64_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e64m1(count_columns);
            vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
            vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
            vfloat64m1_t sum_sq_f64m1 = __riscv_vfadd_vf_f64m1(target_norms_sq_f64m1, query_norm_sq_f64, vector_length);
            vfloat64m1_t dist_sq_f64m1 = __riscv_vfsub_vv_f64m1(
                sum_sq_f64m1, __riscv_vfmul_vf_f64m1(dots_f64m1, 2.0, vector_length), vector_length);
            dist_sq_f64m1 = __riscv_vfmerge_vfm_f64m1(
                dist_sq_f64m1, 0.0, __riscv_vmflt_vf_f64m1_b64(dist_sq_f64m1, 0.0, vector_length), vector_length);
            __riscv_vse64_v_f64m1(result_ptr, __riscv_vfsqrt_v_f64m1(dist_sq_f64m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_f32_rvv_(nk_f32_t const *vectors, nk_size_t vector_count,
                                                            nk_size_t depth, nk_size_t stride_elements,
                                                            nk_f64_t *result, nk_size_t result_stride_elements,
                                                            nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f64_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_f32_rvv_(vectors + row_index * stride_elements, depth,
                                                              sizeof(nk_f32_t));
    }
    nk_f64_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_f32_rvv_(vectors + col * stride_elements, depth,
                                                                           sizeof(nk_f32_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f64_t *result_row = result + row_index * result_stride_elements;
            nk_f64_t query_norm_sq_f64 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f64_t *result_ptr = result_row + col_start;
            nk_f64_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e64m1(count_remaining);
                vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
                vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
                vfloat64m1_t angular_f64m1 = nk_angular_f64m1_from_dot_rvv_(dots_f64m1, query_norm_sq_f64,
                                                                            target_norms_sq_f64m1, vector_length);
                __riscv_vse64_v_f64m1(result_ptr, angular_f64m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_f32_rvv_(nk_f32_t const *vectors, nk_size_t vector_count,
                                                              nk_size_t depth, nk_size_t stride_elements,
                                                              nk_f64_t *result, nk_size_t result_stride_elements,
                                                              nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f64_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_f32_rvv_(vectors + row_index * stride_elements, depth,
                                                              sizeof(nk_f32_t));
    }
    nk_f64_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_f32_rvv_(vectors + col * stride_elements, depth,
                                                                           sizeof(nk_f32_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f64_t *result_row = result + row_index * result_stride_elements;
            nk_f64_t query_norm_sq_f64 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f64_t *result_ptr = result_row + col_start;
            nk_f64_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e64m1(count_remaining);
                vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
                vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
                vfloat64m1_t sum_sq_f64m1 = __riscv_vfadd_vf_f64m1(target_norms_sq_f64m1, query_norm_sq_f64,
                                                                   vector_length);
                vfloat64m1_t dist_sq_f64m1 = __riscv_vfsub_vv_f64m1(
                    sum_sq_f64m1, __riscv_vfmul_vf_f64m1(dots_f64m1, 2.0, vector_length), vector_length);
                dist_sq_f64m1 = __riscv_vfmerge_vfm_f64m1(
                    dist_sq_f64m1, 0.0, __riscv_vmflt_vf_f64m1_b64(dist_sq_f64m1, 0.0, vector_length), vector_length);
                __riscv_vse64_v_f64m1(result_ptr, __riscv_vfsqrt_v_f64m1(dist_sq_f64m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion F32 Floats

#pragma region F64 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_f64_rvv_(nk_f64_t const *a, void const *b_packed, nk_f64_t *c,
                                                         nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f64_t const *target_norms = (nk_f64_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f64_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_f64_t const *a_row = a + row_index * a_stride_elements;
        nk_f64_t *result_row = c + row_index * c_stride_elements;
        nk_f64_t query_norm_sq_f64 = nk_dots_reduce_sumsq_f64_rvv_(a_row, depth, sizeof(nk_f64_t));
        nk_size_t count_columns = columns;
        nk_f64_t *result_ptr = result_row;
        nk_f64_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e64m1(count_columns);
            vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
            vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
            vfloat64m1_t angular_f64m1 = nk_angular_f64m1_from_dot_rvv_(dots_f64m1, query_norm_sq_f64,
                                                                        target_norms_sq_f64m1, vector_length);
            __riscv_vse64_v_f64m1(result_ptr, angular_f64m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_f64_rvv_(nk_f64_t const *a, void const *b_packed, nk_f64_t *c,
                                                           nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f64_t const *target_norms = (nk_f64_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f64_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_f64_t const *a_row = a + row_index * a_stride_elements;
        nk_f64_t *result_row = c + row_index * c_stride_elements;
        nk_f64_t query_norm_sq_f64 = nk_dots_reduce_sumsq_f64_rvv_(a_row, depth, sizeof(nk_f64_t));
        nk_size_t count_columns = columns;
        nk_f64_t *result_ptr = result_row;
        nk_f64_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e64m1(count_columns);
            vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
            vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
            vfloat64m1_t sum_sq_f64m1 = __riscv_vfadd_vf_f64m1(target_norms_sq_f64m1, query_norm_sq_f64, vector_length);
            vfloat64m1_t dist_sq_f64m1 = __riscv_vfsub_vv_f64m1(
                sum_sq_f64m1, __riscv_vfmul_vf_f64m1(dots_f64m1, 2.0, vector_length), vector_length);
            dist_sq_f64m1 = __riscv_vfmerge_vfm_f64m1(
                dist_sq_f64m1, 0.0, __riscv_vmflt_vf_f64m1_b64(dist_sq_f64m1, 0.0, vector_length), vector_length);
            __riscv_vse64_v_f64m1(result_ptr, __riscv_vfsqrt_v_f64m1(dist_sq_f64m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_f64_rvv_(nk_f64_t const *vectors, nk_size_t vector_count,
                                                            nk_size_t depth, nk_size_t stride_elements,
                                                            nk_f64_t *result, nk_size_t result_stride_elements,
                                                            nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f64_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_f64_rvv_(vectors + row_index * stride_elements, depth,
                                                              sizeof(nk_f64_t));
    }
    nk_f64_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_f64_rvv_(vectors + col * stride_elements, depth,
                                                                           sizeof(nk_f64_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f64_t *result_row = result + row_index * result_stride_elements;
            nk_f64_t query_norm_sq_f64 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f64_t *result_ptr = result_row + col_start;
            nk_f64_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e64m1(count_remaining);
                vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
                vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
                vfloat64m1_t angular_f64m1 = nk_angular_f64m1_from_dot_rvv_(dots_f64m1, query_norm_sq_f64,
                                                                            target_norms_sq_f64m1, vector_length);
                __riscv_vse64_v_f64m1(result_ptr, angular_f64m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_f64_rvv_(nk_f64_t const *vectors, nk_size_t vector_count,
                                                              nk_size_t depth, nk_size_t stride_elements,
                                                              nk_f64_t *result, nk_size_t result_stride_elements,
                                                              nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f64_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_f64_rvv_(vectors + row_index * stride_elements, depth,
                                                              sizeof(nk_f64_t));
    }
    nk_f64_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_f64_rvv_(vectors + col * stride_elements, depth,
                                                                           sizeof(nk_f64_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f64_t *result_row = result + row_index * result_stride_elements;
            nk_f64_t query_norm_sq_f64 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f64_t *result_ptr = result_row + col_start;
            nk_f64_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e64m1(count_remaining);
                vfloat64m1_t dots_f64m1 = __riscv_vle64_v_f64m1(result_ptr, vector_length);
                vfloat64m1_t target_norms_sq_f64m1 = __riscv_vle64_v_f64m1(norms_ptr, vector_length);
                vfloat64m1_t sum_sq_f64m1 = __riscv_vfadd_vf_f64m1(target_norms_sq_f64m1, query_norm_sq_f64,
                                                                   vector_length);
                vfloat64m1_t dist_sq_f64m1 = __riscv_vfsub_vv_f64m1(
                    sum_sq_f64m1, __riscv_vfmul_vf_f64m1(dots_f64m1, 2.0, vector_length), vector_length);
                dist_sq_f64m1 = __riscv_vfmerge_vfm_f64m1(
                    dist_sq_f64m1, 0.0, __riscv_vmflt_vf_f64m1_b64(dist_sq_f64m1, 0.0, vector_length), vector_length);
                __riscv_vse64_v_f64m1(result_ptr, __riscv_vfsqrt_v_f64m1(dist_sq_f64m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion F64 Floats

#pragma region F16 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_f16_rvv_(nk_f16_t const *a, void const *b_packed, nk_f32_t *c,
                                                         nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                         nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f32_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_f16_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_f16_rvv_(a_row, depth, sizeof(nk_f16_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_f16_rvv_(nk_f16_t const *a, void const *b_packed, nk_f32_t *c,
                                                           nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                           nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f32_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_f16_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_f16_rvv_(a_row, depth, sizeof(nk_f16_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_f16_rvv_(nk_f16_t const *vectors, nk_size_t vector_count,
                                                            nk_size_t depth, nk_size_t stride_elements,
                                                            nk_f32_t *result, nk_size_t result_stride_elements,
                                                            nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_f16_rvv_(vectors + row_index * stride_elements, depth,
                                                              sizeof(nk_f16_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_f16_rvv_(vectors + col * stride_elements, depth,
                                                                           sizeof(nk_f16_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_f16_rvv_(nk_f16_t const *vectors, nk_size_t vector_count,
                                                              nk_size_t depth, nk_size_t stride_elements,
                                                              nk_f32_t *result, nk_size_t result_stride_elements,
                                                              nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_f16_rvv_(vectors + row_index * stride_elements, depth,
                                                              sizeof(nk_f16_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_f16_rvv_(vectors + col * stride_elements, depth,
                                                                           sizeof(nk_f16_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion F16 Floats

#pragma region BF16 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_bf16_rvv_(nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f32_t));
    int const columns_in_range = nk_cross_all_in_range_bf16_serial_(target_norms, columns, depth);
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_bf16_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_bf16_rvv_(a_row, depth, sizeof(nk_bf16_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
        int const row_in_range = columns_in_range &&
                                 nk_cross_norms_in_range_bf16_serial_(query_norm_sq_f32, query_norm_sq_f32, depth);
        for (nk_size_t column = 0; !row_in_range && column < columns; ++column)
            if (!nk_cross_norms_in_range_bf16_serial_(query_norm_sq_f32, target_norms[column], depth))
                result_row[column] = nk_angular_rescaled_bf16_serial_(
                    a_row, nk_cross_packed_column_bf16_rvv_(b_packed, column), depth);
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_bf16_rvv_(nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,
                                                            nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_f32_t));
    int const columns_in_range = nk_cross_all_in_range_bf16_serial_(target_norms, columns, depth);
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_bf16_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_bf16_rvv_(a_row, depth, sizeof(nk_bf16_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
        int const row_in_range = columns_in_range &&
                                 nk_cross_norms_in_range_bf16_serial_(query_norm_sq_f32, query_norm_sq_f32, depth);
        for (nk_size_t column = 0; !row_in_range && column < columns; ++column)
            if (!nk_cross_norms_in_range_bf16_serial_(query_norm_sq_f32, target_norms[column], depth))
                result_row[column] = nk_euclidean_rescaled_bf16_serial_(
                    a_row, nk_cross_packed_column_bf16_rvv_(b_packed, column), depth);
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_bf16_rvv_(nk_bf16_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_bf16_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_bf16_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_bf16_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_bf16_t));
        int const chunk_in_range = nk_cross_all_in_range_bf16_serial_(norms_cache, chunk_end - chunk_start, depth);
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
            if (!chunk_in_range || !nk_cross_norms_in_range_bf16_serial_(query_norm_sq_f32, query_norm_sq_f32, depth))
                nk_cross_rescan_symmetric_bf16_serial_(
                    nk_kernel_angular_k, vectors + row_index * stride_elements, query_norm_sq_f32,
                    vectors + col_start * stride_elements, stride_elements * sizeof(nk_bf16_t),
                    norms_cache + (col_start - chunk_start), chunk_end - col_start, depth, result_row + col_start);
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_bf16_rvv_(nk_bf16_t const *vectors, nk_size_t vector_count,
                                                               nk_size_t depth, nk_size_t stride_elements,
                                                               nk_f32_t *result, nk_size_t result_stride_elements,
                                                               nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_bf16_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_bf16_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_bf16_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_bf16_t));
        int const chunk_in_range = nk_cross_all_in_range_bf16_serial_(norms_cache, chunk_end - chunk_start, depth);
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
            if (!chunk_in_range || !nk_cross_norms_in_range_bf16_serial_(query_norm_sq_f32, query_norm_sq_f32, depth))
                nk_cross_rescan_symmetric_bf16_serial_(
                    nk_kernel_euclidean_k, vectors + row_index * stride_elements, query_norm_sq_f32,
                    vectors + col_start * stride_elements, stride_elements * sizeof(nk_bf16_t),
                    norms_cache + (col_start - chunk_start), chunk_end - col_start, depth, result_row + col_start);
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion BF16 Floats

#pragma region E2M3 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_e2m3_rvv_(nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_e2m3_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e2m3_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e2m3_rvv_(a_row, depth, sizeof(nk_e2m3_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e2m3_rvv_(nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c,
                                                            nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_e2m3_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e2m3_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e2m3_rvv_(a_row, depth, sizeof(nk_e2m3_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e2m3_rvv_(nk_e2m3_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e2m3_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e2m3_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m3_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e2m3_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e2m3_rvv_(nk_e2m3_t const *vectors, nk_size_t vector_count,
                                                               nk_size_t depth, nk_size_t stride_elements,
                                                               nk_f32_t *result, nk_size_t result_stride_elements,
                                                               nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e2m3_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e2m3_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m3_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e2m3_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion E2M3 Floats

#pragma region E2M1 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_e2m1_rvv_(nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_e2m1x2_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e2m1x2_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e2m1_rvv_(a_row, depth, sizeof(nk_e2m1x2_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e2m1_rvv_(nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c,
                                                            nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_e2m1x2_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e2m1x2_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e2m1_rvv_(a_row, depth, sizeof(nk_e2m1x2_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e2m1_rvv_(nk_e2m1x2_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e2m1_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e2m1x2_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m1_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e2m1x2_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e2m1_rvv_(nk_e2m1x2_t const *vectors, nk_size_t vector_count,
                                                               nk_size_t depth, nk_size_t stride_elements,
                                                               nk_f32_t *result, nk_size_t result_stride_elements,
                                                               nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e2m1_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e2m1x2_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m1_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e2m1x2_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion E2M1 Floats

#pragma region E3M2 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_e3m2_rvv_(nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_i16_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e3m2_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e3m2_rvv_(a_row, depth, sizeof(nk_e3m2_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e3m2_rvv_(nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c,
                                                            nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_i16_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e3m2_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e3m2_rvv_(a_row, depth, sizeof(nk_e3m2_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e3m2_rvv_(nk_e3m2_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e3m2_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e3m2_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e3m2_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e3m2_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e3m2_rvv_(nk_e3m2_t const *vectors, nk_size_t vector_count,
                                                               nk_size_t depth, nk_size_t stride_elements,
                                                               nk_f32_t *result, nk_size_t result_stride_elements,
                                                               nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e3m2_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e3m2_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e3m2_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e3m2_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion E3M2 Floats

#pragma region E4M3 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_e4m3_rvv_(nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_bf16_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e4m3_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e4m3_rvv_(a_row, depth, sizeof(nk_e4m3_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e4m3_rvv_(nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c,
                                                            nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_bf16_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e4m3_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e4m3_rvv_(a_row, depth, sizeof(nk_e4m3_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e4m3_rvv_(nk_e4m3_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e4m3_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e4m3_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e4m3_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e4m3_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e4m3_rvv_(nk_e4m3_t const *vectors, nk_size_t vector_count,
                                                               nk_size_t depth, nk_size_t stride_elements,
                                                               nk_f32_t *result, nk_size_t result_stride_elements,
                                                               nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e4m3_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e4m3_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e4m3_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e4m3_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion E4M3 Floats

#pragma region E5M2 Floats

NUMKONG_INLINE void nk_angulars_packed_finalize_e5m2_rvv_(nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_bf16_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e5m2_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e5m2_rvv_(a_row, depth, sizeof(nk_e5m2_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                        target_norms_sq_f32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e5m2_rvv_(nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c,
                                                            nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_f32_t const *target_norms = (nk_f32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_bf16_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_e5m2_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_f32_t query_norm_sq_f32 = nk_dots_reduce_sumsq_e5m2_rvv_(a_row, depth, sizeof(nk_e5m2_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_f32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
            vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
            vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32, vector_length);
            vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
            dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
            __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e5m2_rvv_(nk_e5m2_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e5m2_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e5m2_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e5m2_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e5m2_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_f32m1_from_dot_rvv_(dots_f32m1, query_norm_sq_f32,
                                                                            target_norms_sq_f32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e5m2_rvv_(nk_e5m2_t const *vectors, nk_size_t vector_count,
                                                               nk_size_t depth, nk_size_t stride_elements,
                                                               nk_f32_t *result, nk_size_t result_stride_elements,
                                                               nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_f32_t *result_row = result + row_index * result_stride_elements;
        result_row[row_index] = nk_dots_reduce_sumsq_e5m2_rvv_(vectors + row_index * stride_elements, depth,
                                                               sizeof(nk_e5m2_t));
    }
    nk_f32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e5m2_rvv_(vectors + col * stride_elements, depth,
                                                                            sizeof(nk_e5m2_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_f32_t query_norm_sq_f32 = result_row[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_f32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vfloat32m1_t dots_f32m1 = __riscv_vle32_v_f32m1(result_ptr, vector_length);
                vfloat32m1_t target_norms_sq_f32m1 = __riscv_vle32_v_f32m1(norms_ptr, vector_length);
                vfloat32m1_t sum_sq_f32m1 = __riscv_vfadd_vf_f32m1(target_norms_sq_f32m1, query_norm_sq_f32,
                                                                   vector_length);
                vfloat32m1_t dist_sq_f32m1 = __riscv_vfsub_vv_f32m1(
                    sum_sq_f32m1, __riscv_vfmul_vf_f32m1(dots_f32m1, 2.0f, vector_length), vector_length);
                dist_sq_f32m1 = __riscv_vfmerge_vfm_f32m1(
                    dist_sq_f32m1, 0.0f, __riscv_vmflt_vf_f32m1_b32(dist_sq_f32m1, 0.0f, vector_length), vector_length);
                __riscv_vse32_v_f32m1(result_ptr, __riscv_vfsqrt_v_f32m1(dist_sq_f32m1, vector_length), vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion E5M2 Floats

#pragma region I8 Integers

NUMKONG_INLINE void nk_angulars_packed_finalize_i8_rvv_(nk_i8_t const *a, void const *b_packed, nk_f32_t *c,
                                                        nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                        nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_u32_t const *target_norms = (nk_u32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_i8_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_i8_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_i8_rvv_(a_row, depth, sizeof(nk_i8_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_u32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vint32m1_t dots_i32m1 = __riscv_vle32_v_i32m1((nk_i32_t const *)result_ptr, vector_length);
            vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_i32m1_from_dot_rvv_(dots_i32m1, query_norm_sq,
                                                                        target_norms_sq_u32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_i8_rvv_(nk_i8_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_u32_t const *target_norms = (nk_u32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_i8_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_i8_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_i8_rvv_(a_row, depth, sizeof(nk_i8_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_u32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vint32m1_t dots_i32m1 = __riscv_vle32_v_i32m1((nk_i32_t const *)result_ptr, vector_length);
            vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
            vfloat32m1_t euclidean_f32m1 = nk_euclidean_i32m1_from_dot_rvv_(dots_i32m1, query_norm_sq,
                                                                            target_norms_sq_u32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, euclidean_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_i8_rvv_(nk_i8_t const *vectors, nk_size_t vector_count,
                                                           nk_size_t depth, nk_size_t stride_elements, nk_f32_t *result,
                                                           nk_size_t result_stride_elements, nk_size_t rows_begin,
                                                           nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_u32_t norm = nk_dots_reduce_sumsq_i8_rvv_(vectors + row_index * stride_elements, depth, sizeof(nk_i8_t));
        nk_u32_t *result_row_norms = (nk_u32_t *)(result + row_index * result_stride_elements);
        result_row_norms[row_index] = norm;
    }
    nk_u32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_i8_rvv_(vectors + col * stride_elements, depth,
                                                                          sizeof(nk_i8_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_u32_t const *result_row_norms = (nk_u32_t const *)result_row;
            nk_u32_t query_norm_sq = result_row_norms[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_u32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vint32m1_t dots_i32m1 = __riscv_vle32_v_i32m1((nk_i32_t const *)result_ptr, vector_length);
                vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_i32m1_from_dot_rvv_(dots_i32m1, query_norm_sq,
                                                                            target_norms_sq_u32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_i8_rvv_(nk_i8_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_u32_t norm = nk_dots_reduce_sumsq_i8_rvv_(vectors + row_index * stride_elements, depth, sizeof(nk_i8_t));
        nk_u32_t *result_row_norms = (nk_u32_t *)(result + row_index * result_stride_elements);
        result_row_norms[row_index] = norm;
    }
    nk_u32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_i8_rvv_(vectors + col * stride_elements, depth,
                                                                          sizeof(nk_i8_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_u32_t const *result_row_norms = (nk_u32_t const *)result_row;
            nk_u32_t query_norm_sq = result_row_norms[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_u32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vint32m1_t dots_i32m1 = __riscv_vle32_v_i32m1((nk_i32_t const *)result_ptr, vector_length);
                vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
                vfloat32m1_t euclidean_f32m1 = nk_euclidean_i32m1_from_dot_rvv_(dots_i32m1, query_norm_sq,
                                                                                target_norms_sq_u32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, euclidean_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion I8 Integers

#pragma region U8 Integers

NUMKONG_INLINE void nk_angulars_packed_finalize_u8_rvv_(nk_u8_t const *a, void const *b_packed, nk_f32_t *c,
                                                        nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                        nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_u32_t const *target_norms = (nk_u32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_u8_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_u8_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_u8_rvv_(a_row, depth, sizeof(nk_u8_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_u32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vuint32m1_t dots_u32m1 = __riscv_vle32_v_u32m1((nk_u32_t const *)result_ptr, vector_length);
            vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
            vfloat32m1_t angular_f32m1 = nk_angular_u32m1_from_dot_rvv_(dots_u32m1, query_norm_sq,
                                                                        target_norms_sq_u32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_u8_rvv_(nk_u8_t const *a, void const *b_packed, nk_f32_t *c,
                                                          nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                          nk_size_t a_stride_elements, nk_size_t c_stride_elements) {
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_u32_t const *target_norms = (nk_u32_t const *)((char const *)b_packed + sizeof(nk_cross_packed_buffer_header_t) +
                                                      header->column_count * header->depth_padded_values *
                                                          sizeof(nk_u8_t));
    for (nk_size_t row_index = 0; row_index < rows; row_index++) {
        nk_u8_t const *a_row = a + row_index * a_stride_elements;
        nk_f32_t *result_row = c + row_index * c_stride_elements;
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_u8_rvv_(a_row, depth, sizeof(nk_u8_t));
        nk_size_t count_columns = columns;
        nk_f32_t *result_ptr = result_row;
        nk_u32_t const *norms_ptr = target_norms;
        while (count_columns > 0) {
            size_t vector_length = __riscv_vsetvl_e32m1(count_columns);
            vuint32m1_t dots_u32m1 = __riscv_vle32_v_u32m1((nk_u32_t const *)result_ptr, vector_length);
            vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
            vfloat32m1_t euclidean_f32m1 = nk_euclidean_u32m1_from_dot_rvv_(dots_u32m1, query_norm_sq,
                                                                            target_norms_sq_u32m1, vector_length);
            __riscv_vse32_v_f32m1(result_ptr, euclidean_f32m1, vector_length);
            result_ptr += vector_length;
            norms_ptr += vector_length;
            count_columns -= vector_length;
        }
    }
}

NUMKONG_INLINE void nk_angulars_symmetric_finalize_u8_rvv_(nk_u8_t const *vectors, nk_size_t vector_count,
                                                           nk_size_t depth, nk_size_t stride_elements, nk_f32_t *result,
                                                           nk_size_t result_stride_elements, nk_size_t rows_begin,
                                                           nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_u32_t norm = nk_dots_reduce_sumsq_u8_rvv_(vectors + row_index * stride_elements, depth, sizeof(nk_u8_t));
        nk_u32_t *result_row_norms = (nk_u32_t *)(result + row_index * result_stride_elements);
        result_row_norms[row_index] = norm;
    }
    nk_u32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_u8_rvv_(vectors + col * stride_elements, depth,
                                                                          sizeof(nk_u8_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_u32_t const *result_row_norms = (nk_u32_t const *)result_row;
            nk_u32_t query_norm_sq = result_row_norms[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_u32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vuint32m1_t dots_u32m1 = __riscv_vle32_v_u32m1((nk_u32_t const *)result_ptr, vector_length);
                vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
                vfloat32m1_t angular_f32m1 = nk_angular_u32m1_from_dot_rvv_(dots_u32m1, query_norm_sq,
                                                                            target_norms_sq_u32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, angular_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_u8_rvv_(nk_u8_t const *vectors, nk_size_t vector_count,
                                                             nk_size_t depth, nk_size_t stride_elements,
                                                             nk_f32_t *result, nk_size_t result_stride_elements,
                                                             nk_size_t rows_begin, nk_size_t rows_end) {
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
        nk_u32_t norm = nk_dots_reduce_sumsq_u8_rvv_(vectors + row_index * stride_elements, depth, sizeof(nk_u8_t));
        nk_u32_t *result_row_norms = (nk_u32_t *)(result + row_index * result_stride_elements);
        result_row_norms[row_index] = norm;
    }
    nk_u32_t norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; ++col)
            norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_u8_rvv_(vectors + col * stride_elements, depth,
                                                                          sizeof(nk_u8_t));
        for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index) {
            nk_size_t col_start = row_index + 1 > chunk_start ? row_index + 1 : chunk_start;
            if (col_start >= chunk_end) continue;
            nk_f32_t *result_row = result + row_index * result_stride_elements;
            nk_u32_t const *result_row_norms = (nk_u32_t const *)result_row;
            nk_u32_t query_norm_sq = result_row_norms[row_index];
            nk_size_t count_remaining = chunk_end - col_start;
            nk_f32_t *result_ptr = result_row + col_start;
            nk_u32_t const *norms_ptr = norms_cache + (col_start - chunk_start);
            while (count_remaining > 0) {
                size_t vector_length = __riscv_vsetvl_e32m1(count_remaining);
                vuint32m1_t dots_u32m1 = __riscv_vle32_v_u32m1((nk_u32_t const *)result_ptr, vector_length);
                vuint32m1_t target_norms_sq_u32m1 = __riscv_vle32_v_u32m1(norms_ptr, vector_length);
                vfloat32m1_t euclidean_f32m1 = nk_euclidean_u32m1_from_dot_rvv_(dots_u32m1, query_norm_sq,
                                                                                target_norms_sq_u32m1, vector_length);
                __riscv_vse32_v_f32m1(result_ptr, euclidean_f32m1, vector_length);
                result_ptr += vector_length;
                norms_ptr += vector_length;
                count_remaining -= vector_length;
            }
        }
    }
    for (nk_size_t row_index = rows_begin; row_index < rows_end; ++row_index)
        result[row_index * result_stride_elements + row_index] = 0;
}

#pragma endregion U8 Integers

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_tile_(angulars, mxfp4, rvv, u16, nk_dot_scaled_e2m1x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e2m1x32_rvv_, nk_dot_scaled_e2m1x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_angular_f32x4_from_prepared_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp4_rvv_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp4, rvv, u16, nk_dot_scaled_e2m1x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e2m1x32_rvv_, nk_dot_scaled_e2m1x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_euclidean_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp4_rvv_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e2m3, rvv, i8, nk_dot_scaled_e2m3x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e2m3x32_rvv_, nk_dot_scaled_e2m3x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_angular_f32x4_from_prepared_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_rvv_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e2m3, rvv, i8, nk_dot_scaled_e2m3x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e2m3x32_rvv_, nk_dot_scaled_e2m3x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_euclidean_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_rvv_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e3m2, rvv, i16, nk_dot_scaled_e3m2x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e3m2x32_rvv_, nk_dot_scaled_e3m2x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_angular_f32x4_from_prepared_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_rvv_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e3m2, rvv, i16, nk_dot_scaled_e3m2x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e3m2x32_rvv_, nk_dot_scaled_e3m2x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_euclidean_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_rvv_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e4m3, rvv, bf16, nk_dot_scaled_e4m3x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e4m3x32_rvv_, nk_dot_scaled_e4m3x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_angular_f32x4_from_prepared_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_rvv_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e4m3, rvv, bf16, nk_dot_scaled_e4m3x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e4m3x32_rvv_, nk_dot_scaled_e4m3x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_euclidean_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_rvv_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e5m2, rvv, bf16, nk_dot_scaled_e5m2x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e5m2x32_rvv_, nk_dot_scaled_e5m2x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_angular_f32x4_from_prepared_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_rvv_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e5m2, rvv, bf16, nk_dot_scaled_e5m2x32_operand_rvv_t,
                                    nk_dot_scaled_f32_state_rvv_t, nk_dot_scaled_f32_init_rvv_,
                                    nk_load_scaled_e5m2x32_rvv_, nk_dot_scaled_e5m2x32_update_rvv_,
                                    nk_dot_scaled_f32_reduce_rvv_, nk_euclidean_f32x4_from_relative_rvv_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_rvv_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_RVV
#if NUMKONG_FAMILY_SPATIALS
#pragma region F32 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_f32_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_f32_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_f32_rvv(       //
    nk_f32_t const *a, void const *b_packed, nk_f64_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,   //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_f32_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f64_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f32_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_f32_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_f32_rvv(     //
    nk_f32_t const *a, void const *b_packed, nk_f64_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,   //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_f32_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f64_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f32_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_f32_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_f32_rvv( //
    nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f64_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_f32_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f64_t);
    nk_dots_symmetric_upper_f32_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    nk_angulars_symmetric_finalize_f32_rvv_(vectors, vector_count, depth, stride_elements, result,
                                            result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_f32_rvv( //
    nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f64_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_f32_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f64_t);
    nk_dots_symmetric_upper_f32_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    nk_euclideans_symmetric_finalize_f32_rvv_(vectors, vector_count, depth, stride_elements, result,
                                              result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion F32 Floats

#pragma region F64 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_f64_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_f64_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_f64_rvv(       //
    nk_f64_t const *a, void const *b_packed, nk_f64_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,   //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_f64_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f64_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f64_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_f64_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_f64_rvv(     //
    nk_f64_t const *a, void const *b_packed, nk_f64_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,   //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_f64_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f64_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f64_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_f64_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_f64_rvv( //
    nk_f64_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f64_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_f64_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f64_t);
    nk_dots_symmetric_upper_f64_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    nk_angulars_symmetric_finalize_f64_rvv_(vectors, vector_count, depth, stride_elements, result,
                                            result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_f64_rvv( //
    nk_f64_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f64_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_f64_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f64_t);
    nk_dots_symmetric_upper_f64_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    nk_euclideans_symmetric_finalize_f64_rvv_(vectors, vector_count, depth, stride_elements, result,
                                              result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion F64 Floats

#pragma region F16 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_f16_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_f16_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_f16_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_f16_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_f16_rvv(       //
    nk_f16_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,   //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_f16_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f16_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_f16_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_f16_rvv(     //
    nk_f16_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,   //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_f16_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_f16_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_f16_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_f16_rvv( //
    nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_f16_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_f16_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    nk_angulars_symmetric_finalize_f16_rvv_(vectors, vector_count, depth, stride_elements, result,
                                            result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_f16_rvv( //
    nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_f16_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_f16_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin, rows_end);
    nk_euclideans_symmetric_finalize_f16_rvv_(vectors, vector_count, depth, stride_elements, result,
                                              result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion F16 Floats

#pragma region BF16 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_bf16_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_bf16_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_bf16_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_bf16_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_bf16_rvv(       //
    nk_bf16_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_bf16_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_bf16_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_bf16_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_bf16_rvv(     //
    nk_bf16_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_bf16_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_bf16_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_bf16_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_bf16_rvv( //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_bf16_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_bf16_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_angulars_symmetric_finalize_bf16_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_bf16_rvv( //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_bf16_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_bf16_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_euclideans_symmetric_finalize_bf16_rvv_(vectors, vector_count, depth, stride_elements, result,
                                               result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion BF16 Floats

#pragma region E2M3 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e2m3_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e2m3_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e2m3_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e2m3_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e2m3_rvv(       //
    nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m3_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e2m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_e2m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e2m3_rvv(     //
    nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m3_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e2m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_e2m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e2m3_rvv( //
    nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m3_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e2m3_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_angulars_symmetric_finalize_e2m3_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e2m3_rvv( //
    nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m3_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e2m3_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_euclideans_symmetric_finalize_e2m3_rvv_(vectors, vector_count, depth, stride_elements, result,
                                               result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion E2M3 Floats

#pragma region E2M1 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e2m1_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e2m1_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e2m1_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e2m1_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e2m1_rvv(         //
    nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m1x2_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e2m1_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_e2m1_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e2m1_rvv(       //
    nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m1x2_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e2m1_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_e2m1_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e2m1_rvv( //
    nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth, 2) * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m1x2_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e2m1_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_angulars_symmetric_finalize_e2m1_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e2m1_rvv( //
    nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth, 2) * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m1x2_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e2m1_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_euclideans_symmetric_finalize_e2m1_rvv_(vectors, vector_count, depth, stride_elements, result,
                                               result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion E2M1 Floats

#pragma region Block Scaled Floats

#if NUMKONG_DTYPE_NVFP4

/** Row @p row of NVFP4 rows of codes @p stride bytes apart, with scale rows @p stride / 8 apart. */
NUMKONG_INLINE nk_nvfp4_cref_t nk_nvfp4_cref_at_rows_rvv_(nk_nvfp4_cref_t const *rows, nk_size_t row,
                                                          nk_size_t stride) {
    nk_nvfp4_cref_t result;
    result.elements = (nk_e2m1x2_t const *)((nk_u8_t const *)rows->elements + row * stride);
    result.scales = (nk_ue4m3_t const *)((nk_u8_t const *)rows->scales + row * (stride / 8));
    result.tensor_scale = rows->tensor_scale;
    return result;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_nvfp4_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_nvfp4_rvv(nk_nvfp4_cref_t const *a, void const *b_packed, nk_f32_t *result,
                                                     nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                     nk_size_t a_stride, nk_size_t r_stride, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_status_t const packed_status = nk_cross_packed_validate_(header, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_u8_t const *b_codes = (nk_u8_t const *)b_packed + sizeof(nk_cross_packed_buffer_header_t);
    nk_u8_t const *b_scales = b_codes + (nk_size_t)header->column_count * header->depth_padded_values;
    nk_size_t const a_scales_stride = a_stride / 8;
    for (nk_size_t row = 0; row < rows; ++row) {
        nk_nvfp4_cref_t const a_row = {(nk_e2m1x2_t const *)((nk_u8_t const *)a->elements + row * a_stride),
                                       (nk_ue4m3_t const *)((nk_u8_t const *)a->scales + row * a_scales_stride),
                                       a->tensor_scale};
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * r_stride);
        for (nk_size_t column = 0; column < columns; ++column) {
            nk_nvfp4_cref_t const b_row = {(nk_e2m1x2_t const *)(b_codes + column * header->depth_padded_values),
                                           (nk_ue4m3_t const *)(b_scales + column * header->scales_stride),
                                           &header->tensor_scale};
            result_row[column] = nk_angular_nvfp4_pair_rvv_(&a_row, &b_row, depth);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_nvfp4_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_nvfp4_rvv(nk_nvfp4_cref_t const *vectors, nk_size_t vector_count,
                                                        nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                        nk_size_t result_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, void *workspace, nk_size_t workspace_bytes,
                                                        nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row = rows_begin; row < rows_end; ++row) {
        nk_nvfp4_cref_t const row_vector = nk_nvfp4_cref_at_rows_rvv_(vectors, row, stride);
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
        for (nk_size_t column = row; column < vector_count; ++column) {
            nk_nvfp4_cref_t const column_vector = nk_nvfp4_cref_at_rows_rvv_(vectors, column, stride);
            result_row[column] = nk_angular_nvfp4_pair_rvv_(&row_vector, &column_vector, depth);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_nvfp4_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_nvfp4_rvv(nk_nvfp4_cref_t const *a, void const *b_packed, nk_f32_t *result,
                                                       nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                       nk_size_t a_stride, nk_size_t r_stride, void *workspace,
                                                       nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_cross_packed_buffer_header_t const *header = (nk_cross_packed_buffer_header_t const *)b_packed;
    nk_status_t const packed_status = nk_cross_packed_validate_(header, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_u8_t const *b_codes = (nk_u8_t const *)b_packed + sizeof(nk_cross_packed_buffer_header_t);
    nk_u8_t const *b_scales = b_codes + (nk_size_t)header->column_count * header->depth_padded_values;
    nk_size_t const a_scales_stride = a_stride / 8;
    for (nk_size_t row = 0; row < rows; ++row) {
        nk_nvfp4_cref_t const a_row = {(nk_e2m1x2_t const *)((nk_u8_t const *)a->elements + row * a_stride),
                                       (nk_ue4m3_t const *)((nk_u8_t const *)a->scales + row * a_scales_stride),
                                       a->tensor_scale};
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * r_stride);
        for (nk_size_t column = 0; column < columns; ++column) {
            nk_nvfp4_cref_t const b_row = {(nk_e2m1x2_t const *)(b_codes + column * header->depth_padded_values),
                                           (nk_ue4m3_t const *)(b_scales + column * header->scales_stride),
                                           &header->tensor_scale};
            result_row[column] = nk_euclidean_nvfp4_pair_rvv_(&a_row, &b_row, depth);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_nvfp4_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_workspace_t *workspace, nk_stream_t stream) {
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_nvfp4_rvv(nk_nvfp4_cref_t const *vectors, nk_size_t vector_count,
                                                          nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                          nk_size_t result_stride, nk_size_t rows_begin,
                                                          nk_size_t rows_end, void *workspace,
                                                          nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    rows_end = nk_min_of_two(rows_end, vector_count);
    for (nk_size_t row = rows_begin; row < rows_end; ++row) {
        nk_nvfp4_cref_t const row_vector = nk_nvfp4_cref_at_rows_rvv_(vectors, row, stride);
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
        for (nk_size_t column = row; column < vector_count; ++column) {
            nk_nvfp4_cref_t const column_vector = nk_nvfp4_cref_at_rows_rvv_(vectors, column, stride);
            result_row[column] = nk_euclidean_nvfp4_pair_rvv_(&row_vector, &column_vector, depth);
        }
    }
    return nk_success_k;
}
#endif

#pragma endregion Block Scaled Floats

#pragma region E3M2 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e3m2_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e3m2_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e3m2_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e3m2_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e3m2_rvv(       //
    nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e3m2_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e3m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_e3m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e3m2_rvv(     //
    nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e3m2_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e3m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_e3m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e3m2_rvv( //
    nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e3m2_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e3m2_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_angulars_symmetric_finalize_e3m2_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e3m2_rvv( //
    nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e3m2_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e3m2_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_euclideans_symmetric_finalize_e3m2_rvv_(vectors, vector_count, depth, stride_elements, result,
                                               result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion E3M2 Floats

#pragma region E4M3 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e4m3_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e4m3_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e4m3_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e4m3_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e4m3_rvv(       //
    nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e4m3_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e4m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_e4m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e4m3_rvv(     //
    nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e4m3_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e4m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_e4m3_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e4m3_rvv( //
    nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e4m3_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e4m3_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_angulars_symmetric_finalize_e4m3_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e4m3_rvv( //
    nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e4m3_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e4m3_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_euclideans_symmetric_finalize_e4m3_rvv_(vectors, vector_count, depth, stride_elements, result,
                                               result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion E4M3 Floats

#pragma region E5M2 Floats

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e5m2_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e5m2_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e5m2_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e5m2_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e5m2_rvv(       //
    nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e5m2_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e5m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_e5m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e5m2_rvv(     //
    nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e5m2_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_e5m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_e5m2_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e5m2_rvv( //
    nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e5m2_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e5m2_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_angulars_symmetric_finalize_e5m2_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e5m2_rvv( //
    nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e5m2_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_e5m2_rvv_(vectors, vector_count, depth, stride, result, result_stride, rows_begin,
                                      rows_end);
    nk_euclideans_symmetric_finalize_e5m2_rvv_(vectors, vector_count, depth, stride_elements, result,
                                               result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion E5M2 Floats

#pragma region I8 Integers

NUMKONG_API nk_status_t nk_angulars_packed_workspace_i8_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_i8_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_i8_rvv(nk_size_t vector_count, nk_size_t depth,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_i8_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_i8_rvv(       //
    nk_i8_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,  //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_i8_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_i8_rvv_(a, b_packed, (nk_i32_t *)c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_i8_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_i8_rvv(     //
    nk_i8_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,  //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_i8_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_i8_rvv_(a, b_packed, (nk_i32_t *)c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_i8_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_i8_rvv( //
    nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_i8_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_i8_rvv_(vectors, vector_count, depth, stride, (nk_i32_t *)result, result_stride, rows_begin,
                                    rows_end);
    nk_angulars_symmetric_finalize_i8_rvv_(vectors, vector_count, depth, stride_elements, result,
                                           result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_i8_rvv( //
    nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_i8_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_i8_rvv_(vectors, vector_count, depth, stride, (nk_i32_t *)result, result_stride, rows_begin,
                                    rows_end);
    nk_euclideans_symmetric_finalize_i8_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion I8 Integers

#pragma region U8 Integers

NUMKONG_API nk_status_t nk_angulars_packed_workspace_u8_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                            nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_u8_rvv(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_u8_rvv(nk_size_t vector_count, nk_size_t depth,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_u8_rvv(nk_size_t vector_count, nk_size_t depth,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_u8_rvv(       //
    nk_u8_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,  //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_u8_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_u8_rvv_(a, b_packed, (nk_u32_t *)c, rows, columns, depth, a_stride, c_stride);
    nk_angulars_packed_finalize_u8_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_u8_rvv(     //
    nk_u8_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,  //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_u8_t);
    nk_size_t const c_stride_elements = c_stride / sizeof(nk_f32_t);
    nk_status_t const packed_status = nk_cross_packed_validate_(b_packed, columns, depth, nk_cap_rvv_k);
    if (packed_status != nk_success_k) return packed_status;
    nk_dots_packed_aligned_u8_rvv_(a, b_packed, (nk_u32_t *)c, rows, columns, depth, a_stride, c_stride);
    nk_euclideans_packed_finalize_u8_rvv_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride_elements);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_u8_rvv( //
    nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_u8_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_u8_rvv_(vectors, vector_count, depth, stride, (nk_u32_t *)result, result_stride, rows_begin,
                                    rows_end);
    nk_angulars_symmetric_finalize_u8_rvv_(vectors, vector_count, depth, stride_elements, result,
                                           result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_u8_rvv( //
    nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_u8_t);
    nk_size_t const result_stride_elements = result_stride / sizeof(nk_f32_t);
    nk_dots_symmetric_upper_u8_rvv_(vectors, vector_count, depth, stride, (nk_u32_t *)result, result_stride, rows_begin,
                                    rows_end);
    nk_euclideans_symmetric_finalize_u8_rvv_(vectors, vector_count, depth, stride_elements, result,
                                             result_stride_elements, rows_begin, rows_end);
    return nk_success_k;
}

#pragma endregion U8 Integers

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_(angulars, mxfp4, rvv, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp4, rvv, u16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp4, rvv, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp4, rvv, u16, nk_euclidean_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_(angulars, mxfp6e2m3, rvv, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e2m3, rvv, i8, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e2m3, rvv, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e2m3, rvv, i8, nk_euclidean_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_(angulars, mxfp6e3m2, rvv, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e3m2, rvv, i16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e3m2, rvv, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e3m2, rvv, i16, nk_euclidean_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_(angulars, mxfp8e4m3, rvv, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e4m3, rvv, bf16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e4m3, rvv, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e4m3, rvv, bf16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_(angulars, mxfp8e5m2, rvv, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e5m2, rvv, bf16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/1, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e5m2, rvv, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e5m2, rvv, bf16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_RVV

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_RISCV64_RVV_
#endif // NUMKONG_ARCH_RISCV64_
#endif // NUMKONG_SPATIALS_RVV_H
