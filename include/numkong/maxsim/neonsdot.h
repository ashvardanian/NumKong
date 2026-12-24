/**
 *  @file include/numkong/maxsim/neonsdot.h
 *  @author Ash Vardanian
 *  @date February 28, 2026
 *  @brief SIMD-accelerated MaxSim, angular distance late-interaction, for ARM NEONSDOT.
 *
 *  @sa c/numkong/maxsim.h
 *
 *  Uses ARM SDOT, vdotq_s32, for coarse i8 screening — signed × signed natively, no bias
 *  correction. 4x4 register tiling: 4 queries × 4 documents = 16 int32x4_t accumulators per depth
 *  loop. Depth steps at 16 bytes, the 128-bit NEON width of 16 i8 lanes.
 */
#ifndef NUMKONG_MAXSIM_NEONSDOT_H
#define NUMKONG_MAXSIM_NEONSDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONSDOT_

#include "numkong/types.h"         // `nk_i8_t`
#include "numkong/maxsim/serial.h" // `nk_maxsim_packed_header_t`
#include "numkong/cast/neon.h"     // `nk_load_b128_neon_`
#include "numkong/dot/neon.h"      // `nk_dot_bf16_through_f32_neon_`, `nk_dot_f32_through_f64_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONSDOT // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+dotprod")
#endif

#if NUMKONG_FAMILY_MAXSIM
NUMKONG_API nk_status_t nk_maxsim_pack_size_bf16_neonsdot(nk_size_t vector_count, nk_size_t depth,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_bf16_t), 16);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_bf16_neonsdot(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_size_f32_neonsdot(nk_size_t vector_count, nk_size_t depth,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F32) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_f32_t), 16);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_f32_neonsdot(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_size_f16_neonsdot(nk_size_t vector_count, nk_size_t depth,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_f16_t), 16);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_f16_neonsdot(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

/*  The packs below quantize each vector in two passes. The first reads the source once, stores it
 *  into the originals row, and folds in the abs-max and the sum of squares, F32 for bf16 and f16
 *  and F64 for f32; the second reads that row back to quantize. Each row ends at most a chunk
 *  short of the 64-byte multiple it is padded to, so whole-chunk stores and reads stay inside. */

/** Divides @p values_f32x4 by @p scale_f32x4, biases by ±0.5 along the sign, truncates and clamps
 *  to ±127, as @c nk_maxsim_quantize_f32_serial_ does lane by lane. */
NUMKONG_INLINE int32x4_t nk_maxsim_quantize_f32x4_neonsdot_(float32x4_t values_f32x4, float32x4_t scale_f32x4) {
    float32x4_t const scaled_f32x4 = vdivq_f32(values_f32x4, scale_f32x4);
    float32x4_t const bias_f32x4 = vbslq_f32(vcgezq_f32(scaled_f32x4), vdupq_n_f32(0.5f), vdupq_n_f32(-0.5f));
    int32x4_t const codes_i32x4 = vcvtq_s32_f32(vaddq_f32(scaled_f32x4, bias_f32x4));

    return vmaxq_s32(vminq_s32(codes_i32x4, vdupq_n_s32(127)), vdupq_n_s32(-127));
}

/** Narrows four vectors of codes within ±127 into one, in order. */
NUMKONG_INLINE int8x16_t nk_maxsim_narrow_i32x4x4_neonsdot_(int32x4_t first_i32x4, int32x4_t second_i32x4,
                                                            int32x4_t third_i32x4, int32x4_t fourth_i32x4) {
    int16x8_t const low_i16x8 = vcombine_s16(vmovn_s32(first_i32x4), vmovn_s32(second_i32x4));
    int16x8_t const high_i16x8 = vcombine_s16(vmovn_s32(third_i32x4), vmovn_s32(fourth_i32x4));

    return vcombine_s8(vmovn_s16(low_i16x8), vmovn_s16(high_i16x8));
}

/** Scales BF16 values by 2⁹⁶, recovering subnormal mantissas even under flush-to-zero. */
NUMKONG_INLINE float32x4_t nk_maxsim_scale_up_bf16x4_neonsdot_(uint16x4_t raw_u16x4, float32x4_t values_f32x4) {
    uint32x4_t const magnitude_u32x4 = vmovl_u16(vand_u16(raw_u16x4, vdup_n_u16(0x7FFF)));
    float32x4_t const subnormal_f32x4 = vmulq_n_f32(vcvtq_f32_u32(magnitude_u32x4), 0x1p-37f);
    return vbslq_f32(vcltq_u32(magnitude_u32x4, vdupq_n_u32(128)),
                     vbslq_f32(vdupq_n_u32(0x80000000u), values_f32x4, subnormal_f32x4),
                     vmulq_n_f32(values_f32x4, 0x1p96f));
}

NUMKONG_API nk_status_t nk_maxsim_pack_bf16_neonsdot( //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t const depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 16,
                                                                            sizeof(nk_bf16_t), nk_cap_neonsdot_k);
    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized = (nk_i8_t *)((char *)packed + header->offset_i8_data);
    nk_maxsim_vector_metadata_f32_t *metadata = (nk_maxsim_vector_metadata_f32_t *)((char *)packed +
                                                                                    header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    int8x16_t const ones_i8x16 = vdupq_n_s8(1);

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++) {
        nk_bf16_t const *source = (nk_bf16_t const *)((char const *)vectors + vector_index * stride);
        nk_u16_t *original = (nk_u16_t *)(originals + vector_index * header->original_stride);
        float32x4_t absmax_f32x4 = vdupq_n_f32(0);
        float32x4_t sumsq_f32x4 = vdupq_n_f32(0);
        for (nk_size_t index = 0; index < depth; index += 8) {
            nk_b128_vec_t raw_vec;
            if (index + 8 <= depth) nk_load_b128_neon_(source + index, &raw_vec);
            else nk_partial_load_b16x8_neon_(source + index, &raw_vec, depth - index);
            vst1q_u16(original + index, raw_vec.u16x8);
            float32x4_t const low_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw_vec.u16x8), 16));
            float32x4_t const high_f32x4 = vreinterpretq_f32_u32(vshll_high_n_u16(raw_vec.u16x8, 16));
            absmax_f32x4 = vmaxnmq_f32(absmax_f32x4, vmaxnmq_f32(vabsq_f32(low_f32x4), vabsq_f32(high_f32x4)));
            sumsq_f32x4 = vfmaq_f32(sumsq_f32x4, low_f32x4, low_f32x4);
            sumsq_f32x4 = vfmaq_f32(sumsq_f32x4, high_f32x4, high_f32x4);
        }
        nk_f32_t norm_squared = vaddvq_f32(sumsq_f32x4), absmax = vmaxnmvq_f32(absmax_f32x4);
        if (!nk_reduce_moments_in_range_bf16_serial_(norm_squared, depth)) {
            int const tiny = norm_squared < 0x1p-100f;
            absmax_f32x4 = sumsq_f32x4 = vdupq_n_f32(0);
            for (nk_size_t index = 0; index < depth; index += 4) {
                uint16x4_t const raw_u16x4 = vld1_u16(original + index);
                float32x4_t const values_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(raw_u16x4, 16));
                float32x4_t const scaled_f32x4 = tiny ? nk_maxsim_scale_up_bf16x4_neonsdot_(raw_u16x4, values_f32x4)
                                                      : vmulq_n_f32(values_f32x4, 0x1p-96f);
                vst1_u16(original + index, vshrn_n_u32(vreinterpretq_u32_f32(scaled_f32x4), 16));
                absmax_f32x4 = vmaxnmq_f32(absmax_f32x4, vabsq_f32(scaled_f32x4));
                sumsq_f32x4 = vfmaq_f32(sumsq_f32x4, scaled_f32x4, scaled_f32x4);
            }
            absmax = vmaxnmvq_f32(absmax_f32x4);
            norm_squared = vaddvq_f32(sumsq_f32x4);
        }
        nk_f32_t const scale = nk_maxsim_scale_f32_serial_(absmax, 127.0f);

        float32x4_t const scale_f32x4 = vdupq_n_f32(scale);
        int32x4_t codes_sum_i32x4 = vdupq_n_s32(0);
        nk_i8_t *codes = quantized + vector_index * depth_i8_padded;
        for (nk_size_t index = 0; index < depth; index += 16) {
            uint16x8_t const first_u16x8 = vld1q_u16(original + index), second_u16x8 = vld1q_u16(original + index + 8);
            int8x16_t const codes_i8x16 = nk_maxsim_narrow_i32x4x4_neonsdot_(
                nk_maxsim_quantize_f32x4_neonsdot_(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(first_u16x8), 16)),
                                                   scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vreinterpretq_f32_u32(vshll_high_n_u16(first_u16x8, 16)),
                                                   scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(second_u16x8), 16)),
                                                   scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vreinterpretq_f32_u32(vshll_high_n_u16(second_u16x8, 16)),
                                                   scale_f32x4));
            vst1q_s8(codes + index, codes_i8x16);
            codes_sum_i32x4 = vdotq_s32(codes_sum_i32x4, codes_i8x16, ones_i8x16);
        }
        nk_maxsim_vector_metadata_f32_serial_(scale, norm_squared, vaddvq_s32(codes_sum_i32x4),
                                              &metadata[vector_index]);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_maxsim_pack_f32_neonsdot( //
    nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 16,
                                                                            sizeof(nk_f32_t), nk_cap_neonsdot_k);
    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized = (nk_i8_t *)((char *)packed + header->offset_i8_data);
    nk_maxsim_vector_metadata_f64_t *metadata = (nk_maxsim_vector_metadata_f64_t *)((char *)packed +
                                                                                    header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    int8x16_t const ones_i8x16 = vdupq_n_s8(1);

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++) {
        nk_f32_t const *source = (nk_f32_t const *)((char const *)vectors + vector_index * stride);
        nk_f32_t *original = (nk_f32_t *)(originals + vector_index * header->original_stride);
        float32x4_t absmax_f32x4 = vdupq_n_f32(0);
        float64x2_t sumsq_f64x2 = vdupq_n_f64(0);
        for (nk_size_t index = 0; index < depth; index += 4) {
            nk_b128_vec_t raw_vec;
            if (index + 4 <= depth) nk_load_b128_neon_(source + index, &raw_vec);
            else nk_partial_load_b32x4_neon_(source + index, &raw_vec, depth - index);
            vst1q_f32(original + index, raw_vec.f32x4);
            absmax_f32x4 = vmaxnmq_f32(absmax_f32x4, vabsq_f32(raw_vec.f32x4));
            float64x2_t const low_f64x2 = vcvt_f64_f32(vget_low_f32(raw_vec.f32x4));
            float64x2_t const high_f64x2 = vcvt_high_f64_f32(raw_vec.f32x4);
            sumsq_f64x2 = vfmaq_f64(sumsq_f64x2, low_f64x2, low_f64x2);
            sumsq_f64x2 = vfmaq_f64(sumsq_f64x2, high_f64x2, high_f64x2);
        }
        nk_f32_t scale = vmaxnmvq_f32(absmax_f32x4) / 127.0f;
        if (scale == 0.0f) scale = 1.0f;

        float32x4_t const scale_f32x4 = vdupq_n_f32(scale);
        int32x4_t codes_sum_i32x4 = vdupq_n_s32(0);
        nk_i8_t *codes = quantized + vector_index * depth_i8_padded;
        for (nk_size_t index = 0; index < depth; index += 16) {
            int8x16_t const codes_i8x16 = nk_maxsim_narrow_i32x4x4_neonsdot_(
                nk_maxsim_quantize_f32x4_neonsdot_(vld1q_f32(original + index), scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vld1q_f32(original + index + 4), scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vld1q_f32(original + index + 8), scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vld1q_f32(original + index + 12), scale_f32x4));
            vst1q_s8(codes + index, codes_i8x16);
            codes_sum_i32x4 = vdotq_s32(codes_sum_i32x4, codes_i8x16, ones_i8x16);
        }
        nk_maxsim_vector_metadata_f64_serial_(scale, vaddvq_f64(sumsq_f64x2), vaddvq_s32(codes_sum_i32x4),
                                              &metadata[vector_index]);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_maxsim_pack_f16_neonsdot( //
    nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 16,
                                                                            sizeof(nk_f16_t), nk_cap_neonsdot_k);
    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized = (nk_i8_t *)((char *)packed + header->offset_i8_data);
    nk_maxsim_vector_metadata_f32_t *metadata = (nk_maxsim_vector_metadata_f32_t *)((char *)packed +
                                                                                    header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    int8x16_t const ones_i8x16 = vdupq_n_s8(1);

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++) {
        nk_f16_t const *source = (nk_f16_t const *)((char const *)vectors + vector_index * stride);
        nk_u16_t *original = (nk_u16_t *)(originals + vector_index * header->original_stride);
        float32x4_t absmax_f32x4 = vdupq_n_f32(0);
        float32x4_t sumsq_f32x4 = vdupq_n_f32(0);
        for (nk_size_t index = 0; index < depth; index += 8) {
            nk_b128_vec_t raw_vec;
            if (index + 8 <= depth) nk_load_b128_neon_(source + index, &raw_vec);
            else nk_partial_load_b16x8_neon_(source + index, &raw_vec, depth - index);
            vst1q_u16(original + index, raw_vec.u16x8);
            float32x4_t const low_f32x4 = vcvt_f32_f16(vget_low_f16(raw_vec.f16x8));
            float32x4_t const high_f32x4 = vcvt_high_f32_f16(raw_vec.f16x8);
            absmax_f32x4 = vmaxnmq_f32(absmax_f32x4, vmaxnmq_f32(vabsq_f32(low_f32x4), vabsq_f32(high_f32x4)));
            sumsq_f32x4 = vfmaq_f32(sumsq_f32x4, low_f32x4, low_f32x4);
            sumsq_f32x4 = vfmaq_f32(sumsq_f32x4, high_f32x4, high_f32x4);
        }
        nk_f32_t scale = vmaxnmvq_f32(absmax_f32x4) / 127.0f;
        if (scale == 0.0f) scale = 1.0f;

        float32x4_t const scale_f32x4 = vdupq_n_f32(scale);
        int32x4_t codes_sum_i32x4 = vdupq_n_s32(0);
        nk_i8_t *codes = quantized + vector_index * depth_i8_padded;
        for (nk_size_t index = 0; index < depth; index += 16) {
            float16x8_t const first_f16x8 = vreinterpretq_f16_u16(vld1q_u16(original + index));
            float16x8_t const second_f16x8 = vreinterpretq_f16_u16(vld1q_u16(original + index + 8));
            int8x16_t const codes_i8x16 = nk_maxsim_narrow_i32x4x4_neonsdot_(
                nk_maxsim_quantize_f32x4_neonsdot_(vcvt_f32_f16(vget_low_f16(first_f16x8)), scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vcvt_high_f32_f16(first_f16x8), scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vcvt_f32_f16(vget_low_f16(second_f16x8)), scale_f32x4),
                nk_maxsim_quantize_f32x4_neonsdot_(vcvt_high_f32_f16(second_f16x8), scale_f32x4));
            vst1q_s8(codes + index, codes_i8x16);
            codes_sum_i32x4 = vdotq_s32(codes_sum_i32x4, codes_i8x16, ones_i8x16);
        }
        nk_maxsim_vector_metadata_f32_serial_(scale, vaddvq_f32(sumsq_f32x4), vaddvq_s32(codes_sum_i32x4),
                                              &metadata[vector_index]);
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_MAXSIM

/** Coarse i8 kernel for NEONSDOT. Uses vdotq_s32 (signed × signed), so no XOR bias. 4Q × 4D
 *  register tiling with 16 int32x4_t accumulators. */
NUMKONG_INLINE void nk_maxsim_coarse_dots_neonsdot_(     //
    nk_i8_t const *query_i8, nk_i8_t const *document_i8, //
    nk_size_t query_count, nk_size_t document_count,     //
    nk_size_t depth_i8_padded, nk_i32_t *dots) {
    // Primary path: 4-query grouping
    nk_size_t query_block_start_index = 0;
    for (; query_block_start_index + 4 <= query_count; query_block_start_index += 4) {
        // 4Q × 4D document blocking
        nk_size_t document_block_start_index = 0;
        for (; document_block_start_index + 4 <= document_count; document_block_start_index += 4) {
            // 16 accumulators: [query_idx][doc_idx]
            int32x4_t accumulator_tiles_i32x4[4][4];
            for (nk_size_t query_tile_index = 0; query_tile_index < 4; query_tile_index++)
                for (nk_size_t document_tile_index = 0; document_tile_index < 4; document_tile_index++)
                    accumulator_tiles_i32x4[query_tile_index][document_tile_index] = vdupq_n_s32(0);

            // Depth loop: 16 bytes per step
            for (nk_size_t depth_index = 0; depth_index < depth_i8_padded; depth_index += 16) {
                int8x16_t query_0_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(query_i8 + (query_block_start_index + 0) * depth_i8_padded + depth_index));
                int8x16_t query_1_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(query_i8 + (query_block_start_index + 1) * depth_i8_padded + depth_index));
                int8x16_t query_2_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(query_i8 + (query_block_start_index + 2) * depth_i8_padded + depth_index));
                int8x16_t query_3_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(query_i8 + (query_block_start_index + 3) * depth_i8_padded + depth_index));

                int8x16_t document_i8x16;

                document_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(document_i8 + (document_block_start_index + 0) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x4[0][0] = vdotq_s32(accumulator_tiles_i32x4[0][0], query_0_i8x16, document_i8x16);
                accumulator_tiles_i32x4[1][0] = vdotq_s32(accumulator_tiles_i32x4[1][0], query_1_i8x16, document_i8x16);
                accumulator_tiles_i32x4[2][0] = vdotq_s32(accumulator_tiles_i32x4[2][0], query_2_i8x16, document_i8x16);
                accumulator_tiles_i32x4[3][0] = vdotq_s32(accumulator_tiles_i32x4[3][0], query_3_i8x16, document_i8x16);

                document_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(document_i8 + (document_block_start_index + 1) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x4[0][1] = vdotq_s32(accumulator_tiles_i32x4[0][1], query_0_i8x16, document_i8x16);
                accumulator_tiles_i32x4[1][1] = vdotq_s32(accumulator_tiles_i32x4[1][1], query_1_i8x16, document_i8x16);
                accumulator_tiles_i32x4[2][1] = vdotq_s32(accumulator_tiles_i32x4[2][1], query_2_i8x16, document_i8x16);
                accumulator_tiles_i32x4[3][1] = vdotq_s32(accumulator_tiles_i32x4[3][1], query_3_i8x16, document_i8x16);

                document_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(document_i8 + (document_block_start_index + 2) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x4[0][2] = vdotq_s32(accumulator_tiles_i32x4[0][2], query_0_i8x16, document_i8x16);
                accumulator_tiles_i32x4[1][2] = vdotq_s32(accumulator_tiles_i32x4[1][2], query_1_i8x16, document_i8x16);
                accumulator_tiles_i32x4[2][2] = vdotq_s32(accumulator_tiles_i32x4[2][2], query_2_i8x16, document_i8x16);
                accumulator_tiles_i32x4[3][2] = vdotq_s32(accumulator_tiles_i32x4[3][2], query_3_i8x16, document_i8x16);

                document_i8x16 = vld1q_s8(
                    (nk_i8_t const *)(document_i8 + (document_block_start_index + 3) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x4[0][3] = vdotq_s32(accumulator_tiles_i32x4[0][3], query_0_i8x16, document_i8x16);
                accumulator_tiles_i32x4[1][3] = vdotq_s32(accumulator_tiles_i32x4[1][3], query_1_i8x16, document_i8x16);
                accumulator_tiles_i32x4[2][3] = vdotq_s32(accumulator_tiles_i32x4[2][3], query_2_i8x16, document_i8x16);
                accumulator_tiles_i32x4[3][3] = vdotq_s32(accumulator_tiles_i32x4[3][3], query_3_i8x16, document_i8x16);
            }

            for (nk_size_t query_tile_index = 0; query_tile_index < 4; query_tile_index++)
                for (nk_size_t document_tile_index = 0; document_tile_index < 4; document_tile_index++)
                    dots[(query_block_start_index + query_tile_index) * document_count + document_block_start_index +
                         document_tile_index] =
                        vaddvq_s32(accumulator_tiles_i32x4[query_tile_index][document_tile_index]);
        }

        // Document tail: 4Q × 1D
        for (nk_size_t document_index = document_block_start_index; document_index < document_count; document_index++) {
            nk_i8_t const *document_i8_row = document_i8 + document_index * depth_i8_padded;

            int32x4_t accumulator_0_i32x4 = vdupq_n_s32(0);
            int32x4_t accumulator_1_i32x4 = vdupq_n_s32(0);
            int32x4_t accumulator_2_i32x4 = vdupq_n_s32(0);
            int32x4_t accumulator_3_i32x4 = vdupq_n_s32(0);

            for (nk_size_t depth_index = 0; depth_index < depth_i8_padded; depth_index += 16) {
                int8x16_t document_i8x16 = vld1q_s8((nk_i8_t const *)(document_i8_row + depth_index));

                accumulator_0_i32x4 = vdotq_s32(
                    accumulator_0_i32x4,
                    vld1q_s8(
                        (nk_i8_t const *)(query_i8 + (query_block_start_index + 0) * depth_i8_padded + depth_index)),
                    document_i8x16);
                accumulator_1_i32x4 = vdotq_s32(
                    accumulator_1_i32x4,
                    vld1q_s8(
                        (nk_i8_t const *)(query_i8 + (query_block_start_index + 1) * depth_i8_padded + depth_index)),
                    document_i8x16);
                accumulator_2_i32x4 = vdotq_s32(
                    accumulator_2_i32x4,
                    vld1q_s8(
                        (nk_i8_t const *)(query_i8 + (query_block_start_index + 2) * depth_i8_padded + depth_index)),
                    document_i8x16);
                accumulator_3_i32x4 = vdotq_s32(
                    accumulator_3_i32x4,
                    vld1q_s8(
                        (nk_i8_t const *)(query_i8 + (query_block_start_index + 3) * depth_i8_padded + depth_index)),
                    document_i8x16);
            }

            dots[(query_block_start_index + 0) * document_count + document_index] = vaddvq_s32(accumulator_0_i32x4);
            dots[(query_block_start_index + 1) * document_count + document_index] = vaddvq_s32(accumulator_1_i32x4);
            dots[(query_block_start_index + 2) * document_count + document_index] = vaddvq_s32(accumulator_2_i32x4);
            dots[(query_block_start_index + 3) * document_count + document_index] = vaddvq_s32(accumulator_3_i32x4);
        }
    }

    // Query tail: 1Q × 1D
    for (nk_size_t query_index = query_block_start_index; query_index < query_count; query_index++) {
        nk_i8_t const *query_i8_row = query_i8 + query_index * depth_i8_padded;

        for (nk_size_t document_index = 0; document_index < document_count; document_index++) {
            nk_i8_t const *document_i8_row = document_i8 + document_index * depth_i8_padded;
            int32x4_t accumulator_i32x4 = vdupq_n_s32(0);

            for (nk_size_t depth_index = 0; depth_index < depth_i8_padded; depth_index += 16) {
                int8x16_t query_i8x16 = vld1q_s8((nk_i8_t const *)(query_i8_row + depth_index));
                int8x16_t document_i8x16 = vld1q_s8((nk_i8_t const *)(document_i8_row + depth_index));
                accumulator_i32x4 = vdotq_s32(accumulator_i32x4, query_i8x16, document_i8x16);
            }

            dots[query_index * document_count + document_index] = vaddvq_s32(accumulator_i32x4);
        }
    }
}

NUMKONG_INLINE nk_f32_t nk_maxsim_refine_bf16_neonsdot_(void const *query, void const *document, nk_size_t depth) {
    nk_f32_t dot;
    nk_dot_bf16_through_f32_neon_((nk_bf16_t const *)query, (nk_bf16_t const *)document, depth, &dot);
    return dot;
}

NUMKONG_INLINE nk_f64_t nk_maxsim_refine_f32_neonsdot_(void const *query, void const *document, nk_size_t depth) {
    nk_f64_t dot;
    nk_dot_f32_through_f64_neon_((nk_f32_t const *)query, (nk_f32_t const *)document, depth, &dot);
    return dot;
}

NUMKONG_INLINE nk_f32_t nk_maxsim_refine_f16_neonsdot_(void const *query, void const *document, nk_size_t depth) {
    nk_f32_t dot;
    nk_dot_f16_through_f32_neon_((nk_f16_t const *)query, (nk_f16_t const *)document, depth, &dot);
    return dot;
}

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their BF16 originals and raises @p best_cosine to the best of them. */
NUMKONG_INLINE void nk_maxsim_refine_candidates_bf16_neonsdot_(nk_maxsim_packed_regions_f32_t const *regions,
                                                               nk_size_t query_index, nk_size_t document_start,
                                                               nk_u32_t const *candidates, nk_size_t candidate_count,
                                                               nk_size_t depth, nk_f32_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f32_t const dot = nk_maxsim_refine_bf16_neonsdot_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f32_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

#if NUMKONG_FAMILY_MAXSIM
NUMKONG_API nk_status_t nk_maxsim_packed_bf16_neonsdot( //
    void const *query_packed, void const *document_packed, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_neonsdot_k,
                                                                 &query_count, &document_count, &depth);
    if (packed_status != nk_success_k) return packed_status;

    nk_maxsim_packed_regions_f32_t regions = nk_maxsim_extract_packed_regions_f32_serial_(query_packed,
                                                                                          document_packed);
    nk_f32_t const poison = nk_maxsim_packed_poison_f32_serial_(&regions, query_count, document_count);
    if (poison != 0) {
        *result = poison;
        return nk_success_k;
    }
    nk_size_t const metadata_stride = sizeof(nk_maxsim_vector_metadata_f32_t) / sizeof(nk_f32_t);
    nk_f32_t const residue = 0.5f * nk_sqrt_f32_serial_((nk_f32_t)depth);
    nk_i32_t dots[32 * 128];
    nk_u32_t candidates[128];
    nk_f32_t total_angular_distance = 0.0f;

    for (nk_size_t query_start = 0; query_start < query_count; query_start += 32) {
        nk_size_t const query_tile = query_count - query_start < 32 ? query_count - query_start : 32;
        nk_maxsim_screen_error_t errors[32];
        nk_f32_t lower_bounds[32];
        nk_f32_t best_cosines[32];
        nk_maxsim_query_tile_begin_f32_serial_(&regions, query_start, query_tile, residue, depth, errors, lower_bounds,
                                               best_cosines);

        for (nk_size_t document_start = 0; document_start < document_count; document_start += 128) {
            nk_size_t const document_tile = document_count - document_start < 128 ? document_count - document_start
                                                                                  : 128;
            nk_maxsim_coarse_dots_neonsdot_(regions.query_quantized + query_start * regions.depth_i8_padded,
                                            regions.document_quantized + document_start * regions.depth_i8_padded,
                                            query_tile, document_tile, regions.depth_i8_padded, dots);
            nk_f32_t const *weights = &regions.document_metadata[document_start].screen_weight_f32;

            for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
                nk_size_t const query_global_index = query_start + query_index;
                nk_maxsim_screen_floor_f32_serial_(best_cosines[query_index],
                                                   regions.query_metadata[query_global_index].screen_weight_f32, depth,
                                                   &lower_bounds[query_index]);
                nk_size_t const candidate_count = nk_maxsim_screen_query_serial_(
                    dots + query_index * document_tile, weights, metadata_stride, document_tile, errors[query_index],
                    &lower_bounds[query_index], candidates);
                nk_maxsim_refine_candidates_bf16_neonsdot_(&regions, query_global_index, document_start, candidates,
                                                           candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f32_serial_(best_cosines, query_tile, &total_angular_distance);
    }
    *result = total_angular_distance;

    return nk_success_k;
}

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their F32 originals and raises @p best_cosine to the best of them. */
NUMKONG_INLINE void nk_maxsim_refine_candidates_f32_neonsdot_(nk_maxsim_packed_regions_f64_t const *regions,
                                                              nk_size_t query_index, nk_size_t document_start,
                                                              nk_u32_t const *candidates, nk_size_t candidate_count,
                                                              nk_size_t depth, nk_f64_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f64_t const dot = nk_maxsim_refine_f32_neonsdot_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f64_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

NUMKONG_API nk_status_t nk_maxsim_packed_f32_neonsdot( //
    void const *query_packed, void const *document_packed, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_neonsdot_k,
                                                                 &query_count, &document_count, &depth);
    if (packed_status != nk_success_k) return packed_status;

    nk_maxsim_packed_regions_f64_t regions = nk_maxsim_extract_packed_regions_f64_serial_(query_packed,
                                                                                          document_packed);
    nk_f64_t const poison = nk_maxsim_packed_poison_f64_serial_(&regions, query_count, document_count);
    if (poison != 0) {
        *result = poison;
        return nk_success_k;
    }
    nk_size_t const metadata_stride = sizeof(nk_maxsim_vector_metadata_f64_t) / sizeof(nk_f32_t);
    nk_f32_t const residue = 0.5f * nk_sqrt_f32_serial_((nk_f32_t)depth);
    nk_i32_t dots[32 * 128];
    nk_u32_t candidates[128];
    nk_f64_t total_angular_distance = 0.0, total_compensation = 0.0;

    for (nk_size_t query_start = 0; query_start < query_count; query_start += 32) {
        nk_size_t const query_tile = query_count - query_start < 32 ? query_count - query_start : 32;
        nk_maxsim_screen_error_t errors[32];
        nk_f32_t lower_bounds[32];
        nk_f64_t best_cosines[32];
        nk_maxsim_query_tile_begin_f64_serial_(&regions, query_start, query_tile, residue, depth, errors, lower_bounds,
                                               best_cosines);

        for (nk_size_t document_start = 0; document_start < document_count; document_start += 128) {
            nk_size_t const document_tile = document_count - document_start < 128 ? document_count - document_start
                                                                                  : 128;
            nk_maxsim_coarse_dots_neonsdot_(regions.query_quantized + query_start * regions.depth_i8_padded,
                                            regions.document_quantized + document_start * regions.depth_i8_padded,
                                            query_tile, document_tile, regions.depth_i8_padded, dots);
            nk_f32_t const *weights = &regions.document_metadata[document_start].screen_weight_f32;

            for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
                nk_size_t const query_global_index = query_start + query_index;
                nk_maxsim_screen_floor_f64_serial_(best_cosines[query_index],
                                                   regions.query_metadata[query_global_index].screen_weight_f32, depth,
                                                   &lower_bounds[query_index]);
                nk_size_t const candidate_count = nk_maxsim_screen_query_serial_(
                    dots + query_index * document_tile, weights, metadata_stride, document_tile, errors[query_index],
                    &lower_bounds[query_index], candidates);
                nk_maxsim_refine_candidates_f32_neonsdot_(&regions, query_global_index, document_start, candidates,
                                                          candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f64_serial_(best_cosines, query_tile, &total_angular_distance,
                                                 &total_compensation);
    }
    *result = (total_angular_distance + total_compensation);

    return nk_success_k;
}

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their F16 originals and raises @p best_cosine to the best of them. */
NUMKONG_INLINE void nk_maxsim_refine_candidates_f16_neonsdot_(nk_maxsim_packed_regions_f32_t const *regions,
                                                              nk_size_t query_index, nk_size_t document_start,
                                                              nk_u32_t const *candidates, nk_size_t candidate_count,
                                                              nk_size_t depth, nk_f32_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f32_t const dot = nk_maxsim_refine_f16_neonsdot_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f32_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

NUMKONG_API nk_status_t nk_maxsim_packed_f16_neonsdot( //
    void const *query_packed, void const *document_packed, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_neonsdot_k,
                                                                 &query_count, &document_count, &depth);
    if (packed_status != nk_success_k) return packed_status;

    nk_maxsim_packed_regions_f32_t regions = nk_maxsim_extract_packed_regions_f32_serial_(query_packed,
                                                                                          document_packed);
    nk_f32_t const poison = nk_maxsim_packed_poison_f32_serial_(&regions, query_count, document_count);
    if (poison != 0) {
        *result = poison;
        return nk_success_k;
    }
    nk_size_t const metadata_stride = sizeof(nk_maxsim_vector_metadata_f32_t) / sizeof(nk_f32_t);
    nk_f32_t const residue = 0.5f * nk_sqrt_f32_serial_((nk_f32_t)depth);
    nk_i32_t dots[32 * 128];
    nk_u32_t candidates[128];
    nk_f32_t total_angular_distance = 0.0f;

    for (nk_size_t query_start = 0; query_start < query_count; query_start += 32) {
        nk_size_t const query_tile = query_count - query_start < 32 ? query_count - query_start : 32;
        nk_maxsim_screen_error_t errors[32];
        nk_f32_t lower_bounds[32];
        nk_f32_t best_cosines[32];
        nk_maxsim_query_tile_begin_f32_serial_(&regions, query_start, query_tile, residue, depth, errors, lower_bounds,
                                               best_cosines);

        for (nk_size_t document_start = 0; document_start < document_count; document_start += 128) {
            nk_size_t const document_tile = document_count - document_start < 128 ? document_count - document_start
                                                                                  : 128;
            nk_maxsim_coarse_dots_neonsdot_(regions.query_quantized + query_start * regions.depth_i8_padded,
                                            regions.document_quantized + document_start * regions.depth_i8_padded,
                                            query_tile, document_tile, regions.depth_i8_padded, dots);
            nk_f32_t const *weights = &regions.document_metadata[document_start].screen_weight_f32;

            for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
                nk_size_t const query_global_index = query_start + query_index;
                nk_maxsim_screen_floor_f32_serial_(best_cosines[query_index],
                                                   regions.query_metadata[query_global_index].screen_weight_f32, depth,
                                                   &lower_bounds[query_index]);
                nk_size_t const candidate_count = nk_maxsim_screen_query_serial_(
                    dots + query_index * document_tile, weights, metadata_stride, document_tile, errors[query_index],
                    &lower_bounds[query_index], candidates);
                nk_maxsim_refine_candidates_f16_neonsdot_(&regions, query_global_index, document_start, candidates,
                                                          candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f32_serial_(best_cosines, query_tile, &total_angular_distance);
    }
    *result = total_angular_distance;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_MAXSIM

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_TARGET_NEONSDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONSDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_MAXSIM_NEONSDOT_H
