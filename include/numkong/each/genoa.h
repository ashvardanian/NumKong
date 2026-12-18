/**
 *  @file include/numkong/each/genoa.h
 *  @author Ash Vardanian
 *  @date September 30, 2026
 *  @brief AVX-512 BF16 implementations of the row-wise RMSNorm for Genoa.
 *
 *  @sa c/numkong/each.h
 *
 *  The mean square of every group comes from the VDPBF16PS moments in @c reduce/genoa.h, which
 *  fold 32 BF16 values into 16 F32 accumulators per instruction. E4M3 inputs widen to BF16 first.
 */
#ifndef NUMKONG_EACH_GENOA_H
#define NUMKONG_EACH_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/types.h"          // `nk_f32_t`
#include "numkong/each/skylake.h"   // `nk_each_rmsnorm_output_bf16_skylake_`
#include "numkong/reduce/genoa.h"   // `nk_reduce_moments_contiguous_bf16_genoa_`
#include "numkong/scalar/haswell.h" // `nk_rsqrt_f32_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_GENOA // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif

/** Sums the squares of @p columns BF16 values through VDPBF16PS and their products with γ ⊙ dy
 *  through F32 FMAs, over chunks of 64 columns like the forward's sum of squares, and finds the
 *  finite largest |dy|, the largest |γ × dy|, and the smallest |γ × dy| where dy is nonzero. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_moments_bf16_genoa_(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                                  nk_f32_t const *y_gradient, nk_size_t columns,
                                                                  nk_f32_t *sum_squares, nk_f32_t *sum_products,
                                                                  nk_f32_t *largest_gradient, nk_f32_t *largest_gained,
                                                                  nk_f32_t *smallest_gained) {
    __m512 squares_f32x16 = _mm512_setzero_ps(), products_f32x16 = _mm512_setzero_ps();
    __m512 largest_gradient_f32x16 = _mm512_setzero_ps(), largest_gained_f32x16 = _mm512_setzero_ps();
    __m512 smallest_gained_f32x16 = _mm512_set1_ps(NUMKONG_F32_INF);
    nk_size_t column = 0;
    for (; column + 64 <= columns; column += 64) {
        __m512 chunk_squares_f32x16 = _mm512_setzero_ps();
        __m512 chunk_products_f32x16[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
        for (nk_size_t offset = column; offset != column + 64; offset += 32) {
            __m512i const x_bf16x32 = _mm512_loadu_si512((void const *)(x + offset));
            __m512 const y_gradient_low_f32x16 = _mm512_loadu_ps(y_gradient + offset);
            __m512 const y_gradient_high_f32x16 = _mm512_loadu_ps(y_gradient + offset + 16);
            __m512 gained_low_f32x16 = y_gradient_low_f32x16, gained_high_f32x16 = y_gradient_high_f32x16;
            if (gamma)
                gained_low_f32x16 = _mm512_mul_ps(gained_low_f32x16, _mm512_loadu_ps(gamma + offset)),
                gained_high_f32x16 = _mm512_mul_ps(gained_high_f32x16, _mm512_loadu_ps(gamma + offset + 16));
            chunk_squares_f32x16 = _mm512_dpbf16_ps(chunk_squares_f32x16, nk_m512bh_from_m512i_(x_bf16x32),
                                                    nk_m512bh_from_m512i_(x_bf16x32));
            chunk_products_f32x16[0] = _mm512_fmadd_ps(gained_low_f32x16,
                                                       nk_bf16x16_to_f32x16_skylake_(_mm512_castsi512_si256(x_bf16x32)),
                                                       chunk_products_f32x16[0]);
            chunk_products_f32x16[1] = _mm512_fmadd_ps(
                gained_high_f32x16, nk_bf16x16_to_f32x16_skylake_(_mm512_extracti64x4_epi64(x_bf16x32, 1)),
                chunk_products_f32x16[1]);
            largest_gradient_f32x16 = _mm512_max_ps(
                largest_gradient_f32x16,
                _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_low_f32x16),
                                                       _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                                    _mm512_abs_ps(y_gradient_low_f32x16)));
            largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_low_f32x16));
            smallest_gained_f32x16 = _mm512_min_ps(
                smallest_gained_f32x16,
                _mm512_mask_mov_ps(_mm512_abs_ps(gained_low_f32x16),
                                   _mm512_cmp_ps_mask(y_gradient_low_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                                   _mm512_set1_ps(NUMKONG_F32_INF)));
            largest_gradient_f32x16 = _mm512_max_ps(
                largest_gradient_f32x16,
                _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_high_f32x16),
                                                       _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                                    _mm512_abs_ps(y_gradient_high_f32x16)));
            largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_high_f32x16));
            smallest_gained_f32x16 = _mm512_min_ps(
                smallest_gained_f32x16,
                _mm512_mask_mov_ps(_mm512_abs_ps(gained_high_f32x16),
                                   _mm512_cmp_ps_mask(y_gradient_high_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                                   _mm512_set1_ps(NUMKONG_F32_INF)));
        }
        squares_f32x16 = _mm512_add_ps(squares_f32x16, chunk_squares_f32x16);
        products_f32x16 = _mm512_add_ps(products_f32x16,
                                        _mm512_add_ps(chunk_products_f32x16[0], chunk_products_f32x16[1]));
    }
    __m512 tail_squares_f32x16 = _mm512_setzero_ps(), tail_products_f32x16 = _mm512_setzero_ps();
    for (; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const x_f32x16 = nk_each_load_bf16x16_to_f32x16_skylake_(x + column, tail);
        __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient + column, tail);
        __m512 const gained_f32x16 = gamma ? _mm512_mul_ps(y_gradient_f32x16,
                                                           nk_each_load_f32x16_skylake_(gamma + column, tail))
                                           : y_gradient_f32x16;
        tail_squares_f32x16 = _mm512_fmadd_ps(x_f32x16, x_f32x16, tail_squares_f32x16);
        tail_products_f32x16 = _mm512_fmadd_ps(gained_f32x16, x_f32x16, tail_products_f32x16);
        largest_gradient_f32x16 = _mm512_max_ps(
            largest_gradient_f32x16,
            _mm512_maskz_mov_ps(
                _mm512_cmp_ps_mask(_mm512_abs_ps(y_gradient_f32x16), _mm512_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ),
                _mm512_abs_ps(y_gradient_f32x16)));
        largest_gained_f32x16 = _mm512_max_ps(largest_gained_f32x16, _mm512_abs_ps(gained_f32x16));
        smallest_gained_f32x16 = _mm512_min_ps(
            smallest_gained_f32x16,
            _mm512_mask_mov_ps(_mm512_abs_ps(gained_f32x16),
                               _mm512_cmp_ps_mask(y_gradient_f32x16, _mm512_setzero_ps(), _CMP_EQ_OQ),
                               _mm512_set1_ps(NUMKONG_F32_INF)));
    }
    *sum_squares = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(squares_f32x16, tail_squares_f32x16));
    *sum_products = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(products_f32x16, tail_products_f32x16));
    *largest_gradient = nk_reduce_max_f32x16_skylake_(largest_gradient_f32x16);
    *largest_gained = nk_reduce_max_f32x16_skylake_(largest_gained_f32x16);
    *smallest_gained = nk_reduce_min_f32x16_skylake_(smallest_gained_f32x16);
}

/** RMSNorm gradients of up to 4 BF16 vectors sharing one pass over @p gamma_gradient: the sums
 *  of each vector, then every input gradient, with s × Σ(g × x) / columns as its correction.
 *  Vectors out of F32's range, or past a raise of @p gamma_base, the power of two dividing the
 *  gain's gradient, take the F64 path instead, one at a time and in order. */
NUMKONG_INLINE void nk_each_rmsnorm_gradients_block_bf16_genoa_(nk_bf16_t const *const *x_vectors,
                                                                nk_f32_t const *const *y_gradient_vectors,
                                                                nk_f32_t *const *x_gradient_vectors, nk_size_t count,
                                                                nk_f32_t const *gamma, nk_f32_t *gamma_gradient,
                                                                nk_size_t columns, nk_f32_t epsilon,
                                                                nk_i32_t *gamma_base) {
    nk_f32_t inverse_rms[4], correction[4], largest_gradient[4];
    int flagged[4], narrow = *gamma_base == 0;
    for (nk_size_t vector = 0; vector != count; ++vector) {
        nk_f32_t sum_squares, sum_products, largest_gained, smallest_gained;
        nk_each_rmsnorm_gradients_moments_bf16_genoa_(x_vectors[vector], gamma, y_gradient_vectors[vector], columns,
                                                      &sum_squares, &sum_products, &largest_gradient[vector],
                                                      &largest_gained, &smallest_gained);
        inverse_rms[vector] = nk_rsqrt_f32_haswell_(sum_squares / (nk_f32_t)columns + epsilon);
        correction[vector] = inverse_rms[vector] * sum_products / (nk_f32_t)columns;
        // A sum of squares this small has dropped the squares that rounded away below F32's range
        flagged[vector] = !nk_each_rmsnorm_gradients_narrow_serial_(inverse_rms[vector], correction[vector],
                                                                    largest_gained, smallest_gained, columns) ||
                          sum_squares < 0x1p-100f;
        narrow &= !flagged[vector] && !(gamma_gradient && nk_each_rmsnorm_gradients_rebase_serial_(
                                                              largest_gradient[vector], columns, *gamma_base));
    }
    for (nk_size_t vector = 0; !narrow && vector != count; ++vector) {
        nk_i32_t const raise = gamma_gradient ? nk_each_rmsnorm_gradients_rebase_serial_(largest_gradient[vector],
                                                                                         columns, *gamma_base)
                                              : 0;
        if (raise) nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(-raise));
        *gamma_base += raise;
        if (!flagged[vector] && *gamma_base == 0)
            nk_each_rmsnorm_gradients_block_bf16_genoa_(x_vectors + vector, y_gradient_vectors + vector,
                                                        x_gradient_vectors + vector, 1, gamma, gamma_gradient, columns,
                                                        epsilon, gamma_base);
        else
            nk_each_rmsnorm_gradients_wide_bf16_skylake_(x_vectors[vector], gamma, y_gradient_vectors[vector],
                                                         x_gradient_vectors[vector], gamma_gradient, columns, epsilon,
                                                         nk_each_power_f32_serial_(-*gamma_base));
    }
    if (!narrow) return;
    for (nk_size_t column = 0; column < columns; column += 16) {
        nk_size_t const tail = columns - column;
        __m512 const gain_f32x16 = gamma ? nk_each_load_f32x16_skylake_(gamma + column, tail) : _mm512_set1_ps(1.0f);
        __m512 gamma_gradient_f32x16 = gamma_gradient ? nk_each_load_f32x16_skylake_(gamma_gradient + column, tail)
                                                      : _mm512_setzero_ps();
        for (nk_size_t vector = 0; vector != count; ++vector) {
            __m512 const y_gradient_f32x16 = nk_each_load_f32x16_skylake_(y_gradient_vectors[vector] + column, tail);
            __m512 const inverse_rms_f32x16 = _mm512_set1_ps(inverse_rms[vector]);
            __m512 const normalized_f32x16 = _mm512_mul_ps(
                nk_each_load_bf16x16_to_f32x16_skylake_(x_vectors[vector] + column, tail), inverse_rms_f32x16);
            __m512 const x_gradient_f32x16 = _mm512_mul_ps(
                _mm512_fnmadd_ps(normalized_f32x16, _mm512_set1_ps(correction[vector]),
                                 _mm512_mul_ps(y_gradient_f32x16, gain_f32x16)),
                inverse_rms_f32x16);
            nk_each_store_f32x16_skylake_(x_gradient_vectors[vector] + column, x_gradient_f32x16, tail);
            gamma_gradient_f32x16 = _mm512_fmadd_ps(y_gradient_f32x16, normalized_f32x16, gamma_gradient_f32x16);
        }
        if (gamma_gradient) nk_each_store_f32x16_skylake_(gamma_gradient + column, gamma_gradient_f32x16, tail);
    }
}

#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_rmsnorm_gradients_bf16_genoa(nk_bf16_t const *x, nk_f32_t const *gamma,
                                                             nk_f32_t const *y_gradient, nk_f32_t *x_gradient,
                                                             nk_f32_t *gamma_gradient, nk_size_t rows, nk_size_t groups,
                                                             nk_size_t columns, nk_size_t x_stride,
                                                             nk_size_t y_gradient_stride, nk_size_t x_gradient_stride,
                                                             nk_f32_t epsilon, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t column = 0; gamma_gradient && column < columns; column += 16)
        nk_each_store_f32x16_skylake_(gamma_gradient + column, _mm512_setzero_ps(), columns - column);
    nk_size_t const vectors = rows * groups;
    nk_i32_t gamma_base = 0;
    for (nk_size_t first = 0; first < vectors; first += 4) {
        nk_size_t const count = vectors - first < 4 ? vectors - first : 4;
        nk_bf16_t const *x_vectors[4];
        nk_f32_t const *y_gradient_vectors[4];
        nk_f32_t *x_gradient_vectors[4];
        for (nk_size_t vector = 0; vector != count; ++vector) {
            nk_size_t const row = (first + vector) / groups, offset = (first + vector) % groups * columns;
            x_vectors[vector] = (nk_bf16_t const *)((nk_byte_t const *)x + row * x_stride) + offset;
            y_gradient_vectors[vector] = (nk_f32_t const *)((nk_byte_t const *)y_gradient + row * y_gradient_stride) +
                                         offset;
            x_gradient_vectors[vector] = (nk_f32_t *)((nk_byte_t *)x_gradient + row * x_gradient_stride) + offset;
        }
        nk_each_rmsnorm_gradients_block_bf16_genoa_(x_vectors, y_gradient_vectors, x_gradient_vectors, count, gamma,
                                                    gamma_gradient, columns, epsilon, &gamma_base);
    }
    if (gamma_gradient && gamma_base)
        nk_each_rmsnorm_gradients_scale_skylake_(gamma_gradient, columns, nk_each_power_f32_serial_(gamma_base));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_bf16_genoa(nk_bf16_t const *x, nk_f32_t const *gamma, nk_bf16_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_bf16_t const *x_row = (nk_bf16_t const *)((unsigned char const *)x + r * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_bf16_t const *group_input = x_row + group * columns;
            nk_bf16_t *group_output = y_row + group * columns;
            nk_f32_t sumsq = 0;
            // Short F32 reductions bound error independently of row width
            for (nk_size_t start = 0; start < columns; start += 64) {
                nk_size_t const count = columns - start < 64 ? columns - start : 64;
                nk_f32_t partial_sum, partial_sumsq;
                nk_reduce_moments_contiguous_bf16_genoa_(group_input + start, count, &partial_sum, &partial_sumsq);
                sumsq += partial_sumsq;
            }
            nk_f32_t const scale = nk_each_rms_scale_f32_serial_(sumsq, epsilon);
            if (scale != 1) sumsq = nk_each_sumsq_bf16_skylake_(group_input, columns, scale);
            nk_f32_t const gain = nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon * scale * scale);
            nk_each_rmsnorm_output_bf16_skylake_(group_input, group_output, columns, scale, _mm512_set1_ps(gain),
                                                 gamma);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_rmsnorm_e4m3_genoa(nk_e4m3_t const *x, nk_f32_t const *gamma, nk_e4m3_t *y,
                                                   nk_size_t rows, nk_size_t groups, nk_size_t columns,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_f32_t epsilon,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_e4m3_t const *x_row = (nk_e4m3_t const *)((unsigned char const *)x + r * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t group = 0; group != groups; ++group) {
            nk_e4m3_t const *group_input = x_row + group * columns;
            nk_e4m3_t *group_output = y_row + group * columns;
            nk_f32_t sum, sumsq;
            nk_reduce_moments_chunked_e4m3_genoa_(group_input, columns, sizeof(nk_e4m3_t), &sum, &sumsq);
            nk_f32_t const gain = nk_rsqrt_f32_haswell_(sumsq / (nk_f32_t)columns + epsilon);
            nk_each_rmsnorm_output_e4m3_skylake_(group_input, group_output, columns, _mm512_set1_ps(gain), gamma);
        }
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_GENOA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_GENOA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_EACH_GENOA_H
