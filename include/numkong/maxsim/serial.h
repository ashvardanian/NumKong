/**
 *  @file include/numkong/maxsim/serial.h
 *  @author Ash Vardanian
 *  @date February 17, 2026
 *  @brief SWAR-accelerated MaxSim, ColBERT late-interaction, for SIMD-free CPUs.
 *
 *  @sa c/numkong/maxsim.h
 *
 *  Defines the packed buffer header and per-vector metadata structures used by all MaxSim ISA
 *  backends, plus scalar reference implementations for correctness validation.
 *
 *  MaxSim computes: result = Σᵢ minⱼ angular(qᵢ, dⱼ) — angular distance late-interaction scoring.
 *
 *  Strategy: coarse i8-quantized screening of i8 dots, each weighted by its document's scale / ‖d‖
 *  to rank by cosine, then full-precision refinement via existing nk_dot_* primitives of every
 *  document the screen cannot rule out, finalized with angular distance:
 *  1 - dot / sqrt(||q||² × ||d||²).
 *
 *  @section packed_layout Packed Buffer Layout
 *
 *  [Header 64B] [i8 vectors 64B-aligned] [metadata 64B-aligned] [originals row-major, 64B-aligned]
 *
 *  - i8 region: row-major with padded depth for SIMD alignment
 *  - Metadata region: vector_count x 16 bytes (screening weight + sum + inverse norm per vector)
 *  - Originals region: row-major bf16 or f32, stride padded to 64B for nk_dot_* calls
 */
#ifndef NUMKONG_MAXSIM_SERIAL_H
#define NUMKONG_MAXSIM_SERIAL_H

#include "numkong/types.h"          // `nk_i8_t`
#include "numkong/capabilities.h"   // `nk_capability_t`
#include "numkong/cast/serial.h"    // `nk_bf16_to_f32_serial_`
#include "numkong/dot/serial.h"     // `nk_dot_bf16_serial_`, `nk_dot_f32_serial_`, `nk_dot_f16_serial_`
#include "numkong/spatial/serial.h" // `nk_rsqrt_f32_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Packed buffer header, 64 bytes and cache-line aligned, opening every MaxSim packed buffer. */
typedef struct {

    /** Number of vectors packed. */
    nk_u32_t vectors;

    /** Logical depth (number of elements per vector). */
    nk_u32_t depth;

    /** Padded i8 depth in bytes (SIMD-aligned). */
    nk_u32_t depth_i8_padded;

    /** Size of each original element in bytes: 2 for bf16, 4 for f32. */
    nk_u32_t original_element_bytes;

    /** Byte offset from buffer start to i8 region. */
    nk_u32_t offset_i8_data;

    /** Byte offset from buffer start to metadata region. */
    nk_u32_t offset_metadata;

    /** Byte offset from buffer start to originals region. */
    nk_u32_t offset_original_data;

    /** Row stride in bytes for originals region. */
    nk_u32_t original_stride;

    /** Padding to 64 bytes. */
    nk_u32_t reserved[6];

    /** The capability that packed the buffer, which every consumer checks. */
    nk_capability_t capability;
} nk_maxsim_packed_header_t;

nk_static_assert_(sizeof(nk_maxsim_packed_header_t) == 64, nk_maxsim_packed_header_must_be_64_bytes);

/** Per-vector quantization metadata of f32 packs, 16 bytes, stored once per vector in the packed
 *  buffer's metadata region. */
typedef struct {

    /** Screening weight scale / ‖v‖ for scale absmax / range_limit, so an i8 dot times it ranks
     *  by cosine; 0 for a zero vector. */
    nk_f32_t screen_weight_f32;

    /** Sum of all i8 quantized elements (for VPDPBUSD/VPMADDUBSW bias correction). */
    nk_i32_t sum_i8_i32;

    /** Inverse norm 1 / ‖v‖ for angular scores, from an f64 sum of squares; 0 for a zero vector. */
    nk_f64_t inverse_norm;
} nk_maxsim_vector_metadata_f64_t;

nk_static_assert_(sizeof(nk_maxsim_vector_metadata_f64_t) == 16, nk_maxsim_vector_metadata_f64_must_be_16_bytes);

/** Per-vector quantization metadata of bf16 and f16 packs, 16 bytes, stored once per vector in the
 *  packed buffer's metadata region. */
typedef struct {

    /** Screening weight scale / ‖v‖ for scale absmax / range_limit, so an i8 dot times it ranks
     *  by cosine; 0 for a zero vector. */
    nk_f32_t screen_weight_f32;

    /** Sum of all i8 quantized elements (for VPDPBUSD/VPMADDUBSW bias correction). */
    nk_i32_t sum_i8_i32;

    /** Inverse norm 1 / ‖v‖ for angular scores, from an f32 sum of squares; 0 for a zero vector. */
    nk_f32_t inverse_norm;

    /** Padding to 16 bytes. */
    nk_u32_t reserved;
} nk_maxsim_vector_metadata_f32_t;

nk_static_assert_(sizeof(nk_maxsim_vector_metadata_f32_t) == 16, nk_maxsim_vector_metadata_f32_must_be_16_bytes);

/** Fills the packed buffer header, recording the packing @p capability, and returns the padded
 *  i8 depth. Consolidates header/offset computation duplicated in every pack function. */
NUMKONG_INLINE nk_size_t nk_maxsim_packed_header_setup_serial_( //
    void *packed, nk_size_t vector_count, nk_size_t depth,      //
    nk_size_t depth_simd_dimensions, nk_size_t original_element_bytes, nk_capability_t capability) {

    nk_size_t depth_i8_padded = nk_size_round_up_to_multiple_(depth, depth_simd_dimensions);
    if ((depth_i8_padded & (depth_i8_padded - 1)) == 0 && depth_i8_padded > 0) depth_i8_padded += depth_simd_dimensions;

    nk_size_t const header_size = sizeof(nk_maxsim_packed_header_t);
    nk_size_t const i8_region_size = nk_size_round_up_to_multiple_(vector_count * depth_i8_padded, 64);
    // Both metadata layouts span 16 bytes
    nk_size_t const metadata_region_size = nk_size_round_up_to_multiple_(
        vector_count * sizeof(nk_maxsim_vector_metadata_f32_t), 64);
    nk_size_t const original_stride = nk_size_round_up_to_multiple_(depth * original_element_bytes, 64);

    // Zero the whole buffer up front so the alignment slack between the i8 / metadata / originals
    // regions and each region's round-up tail stay deterministic — the pack writes only the data,
    // leaving these bytes zero, which makes the packed blob a pure function of its inputs.

    nk_size_t const total_bytes = header_size + i8_region_size + metadata_region_size + vector_count * original_stride;
    char *packed_bytes = (char *)packed;
    for (nk_size_t byte_index = 0; byte_index < total_bytes; byte_index++) packed_bytes[byte_index] = 0;

    nk_maxsim_packed_header_t *header = (nk_maxsim_packed_header_t *)packed;
    header->vectors = (nk_u32_t)vector_count;
    header->depth = (nk_u32_t)depth;
    header->depth_i8_padded = (nk_u32_t)depth_i8_padded;
    header->original_element_bytes = (nk_u32_t)original_element_bytes;
    header->offset_i8_data = (nk_u32_t)header_size;
    header->offset_metadata = (nk_u32_t)(header_size + i8_region_size);
    header->offset_original_data = (nk_u32_t)(header_size + i8_region_size + metadata_region_size);
    header->original_stride = (nk_u32_t)original_stride;
    header->capability = capability;
    for (nk_size_t reserved_index = 0; reserved_index < 6; reserved_index++) header->reserved[reserved_index] = 0;

    return depth_i8_padded;
}

/** Rounds @p value over @p scale to the nearest integer, ties away from zero, and clamps its
 *  magnitude to @p limit. */
NUMKONG_INLINE nk_i32_t nk_maxsim_quantize_f32_serial_(nk_f32_t value, nk_f32_t scale, nk_f32_t limit) {
    nk_f32_t scaled = value / scale;
    // A NaN fails both bounds and takes the lower one, as the SIMD conversions do
    scaled = scaled > limit ? limit : scaled >= -limit ? scaled : -limit;
    return (nk_i32_t)(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
}

/** The scale that maps @p absmax onto @p limit, or one for an all-zero vector. */
NUMKONG_INLINE nk_f32_t nk_maxsim_scale_f32_serial_(nk_f32_t absmax, nk_f32_t limit) {
    nk_f32_t const scale = absmax / limit;
    return scale == 0.0f ? 1.0f : scale;
}

/** Fills @p metadata from a vector's @p scale, F32 sum of squares and sum of I8 codes; a nonfinite
 *  sum marks the vector with a NaN inverse norm for @c nk_maxsim_nan_poison_f32_serial_ . */
NUMKONG_INLINE void nk_maxsim_vector_metadata_f32_serial_(nk_f32_t scale, nk_f32_t norm_squared, nk_i32_t sum,
                                                          nk_maxsim_vector_metadata_f32_t *metadata) {
    metadata->inverse_norm = norm_squared == 0                ? 0
                             : norm_squared < NUMKONG_F32_INF ? nk_rsqrt_f32_serial_(norm_squared)
                                                              : nk_f32_nan_();
    metadata->screen_weight_f32 = scale * metadata->inverse_norm;
    metadata->sum_i8_i32 = sum;
    metadata->reserved = 0;
}

/** Fills @p metadata from a vector's @p scale, F64 sum of squares and sum of I8 codes; a nonfinite
 *  sum marks the vector with a NaN inverse norm for @c nk_maxsim_nan_poison_f64_serial_ . */
NUMKONG_INLINE void nk_maxsim_vector_metadata_f64_serial_(nk_f32_t scale, nk_f64_t norm_squared, nk_i32_t sum,
                                                          nk_maxsim_vector_metadata_f64_t *metadata) {
    metadata->inverse_norm = norm_squared == 0                ? 0
                             : norm_squared < NUMKONG_F64_INF ? nk_rsqrt_f64_serial_(norm_squared)
                                                              : nk_f64_nan_();
    metadata->screen_weight_f32 = scale * (nk_f32_t)metadata->inverse_norm;
    metadata->sum_i8_i32 = sum;
}

/** Packs one contiguous BF16 vector of @p depth values: copies it into
 *  @p original while measuring it, then quantizes the copy into @p quantized. */
NUMKONG_INLINE void nk_maxsim_pack_vector_bf16_serial_(nk_bf16_t const *source, nk_size_t depth, nk_bf16_t *original,
                                                       nk_i8_t *quantized, nk_maxsim_vector_metadata_f32_t *metadata) {
    nk_f32_t absmax = 0, value, norm_squared = 0;
    for (nk_size_t index = 0; index != depth; ++index) {
        original[index] = source[index];
        nk_bf16_to_f32_serial_(original + index, &value);
        if (nk_f32_abs_(value) > absmax) absmax = nk_f32_abs_(value);
        norm_squared += value * value;
    }
    if (!nk_reduce_moments_in_range_bf16_serial_(norm_squared, depth)) {
        // 2⁹⁶ brings even 2⁻¹³³ into range for squaring, and 2⁻⁹⁶ leaves room to sum 2³² squares.
        nk_f32_t const factor = norm_squared < 0x1p-100f ? 0x1p96f : 0x1p-96f;
        absmax = norm_squared = 0;
        for (nk_size_t index = 0; index < depth; ++index) {
            nk_fui16_t bits;
            bits.bf = original[index];
            nk_i32_t const magnitude = bits.u & 0x7FFF;
            nk_bf16_to_f32_serial_(original + index, &value);
            value = factor > 1 && magnitude < 128 ? (bits.u & 0x8000 ? -magnitude : magnitude) * 0x1p-37f
                                                  : value * factor;
            nk_f32_to_bf16_serial_(&value, original + index);
            absmax = nk_max_of_two(absmax, nk_f32_abs_(value));
            norm_squared += value * value;
        }
    }
    nk_f32_t const scale = nk_maxsim_scale_f32_serial_(absmax, 127.0f);
    nk_i32_t sum = 0;
    for (nk_size_t index = 0; index != depth; ++index) {
        nk_bf16_to_f32_serial_(original + index, &value);
        nk_i32_t const code = nk_maxsim_quantize_f32_serial_(value, scale, 127.0f);
        quantized[index] = (nk_i8_t)code;
        sum += code;
    }
    nk_maxsim_vector_metadata_f32_serial_(scale, norm_squared, sum, metadata);
}

/** Packs one contiguous F16 vector of @p depth values: copies it into
 *  @p original while measuring it, then quantizes the copy into @p quantized. */
NUMKONG_INLINE void nk_maxsim_pack_vector_f16_serial_(nk_f16_t const *source, nk_size_t depth, nk_f16_t *original,
                                                      nk_i8_t *quantized, nk_maxsim_vector_metadata_f32_t *metadata) {
    nk_f32_t absmax = 0, value, norm_squared = 0;
    for (nk_size_t index = 0; index != depth; ++index) {
        original[index] = source[index];
        nk_f16_to_f32_serial_(original + index, &value);
        if (nk_f32_abs_(value) > absmax) absmax = nk_f32_abs_(value);
        norm_squared += value * value;
    }
    nk_f32_t const scale = nk_maxsim_scale_f32_serial_(absmax, 127.0f);
    nk_i32_t sum = 0;
    for (nk_size_t index = 0; index != depth; ++index) {
        nk_f16_to_f32_serial_(original + index, &value);
        nk_i32_t const code = nk_maxsim_quantize_f32_serial_(value, scale, 127.0f);
        quantized[index] = (nk_i8_t)code;
        sum += code;
    }
    nk_maxsim_vector_metadata_f32_serial_(scale, norm_squared, sum, metadata);
}

/** Packs one contiguous F32 vector of @p depth values: copies it into
 *  @p original while measuring it, then quantizes the copy into @p quantized. */
NUMKONG_INLINE void nk_maxsim_pack_vector_f32_serial_(nk_f32_t const *source, nk_size_t depth, nk_f32_t *original,
                                                      nk_i8_t *quantized, nk_maxsim_vector_metadata_f64_t *metadata) {
    nk_f32_t absmax = 0;
    nk_f64_t norm_squared = 0;
    for (nk_size_t index = 0; index != depth; ++index) {
        nk_f32_t const value = original[index] = source[index];
        if (nk_f32_abs_(value) > absmax) absmax = nk_f32_abs_(value);
        norm_squared += (nk_f64_t)value * value;
    }
    nk_f32_t const scale = nk_maxsim_scale_f32_serial_(absmax, 127.0f);
    nk_i32_t sum = 0;
    for (nk_size_t index = 0; index != depth; ++index) {
        nk_i32_t const code = nk_maxsim_quantize_f32_serial_(original[index], scale, 127.0f);
        quantized[index] = (nk_i8_t)code;
        sum += code;
    }
    nk_maxsim_vector_metadata_f64_serial_(scale, norm_squared, sum, metadata);
}

/** Region pointers of two f32 packs. */
typedef struct {
    nk_size_t depth_i8_padded;
    nk_i8_t const *query_quantized;
    nk_i8_t const *document_quantized;
    nk_maxsim_vector_metadata_f64_t const *query_metadata;
    nk_maxsim_vector_metadata_f64_t const *document_metadata;
    char const *query_originals;
    char const *document_originals;
    nk_size_t query_original_stride;
    nk_size_t document_original_stride;
} nk_maxsim_packed_regions_f64_t;

NUMKONG_INLINE nk_maxsim_packed_regions_f64_t nk_maxsim_extract_packed_regions_f64_serial_( //
    void const *query_packed, void const *document_packed) {

    nk_maxsim_packed_header_t const *query_header = (nk_maxsim_packed_header_t const *)query_packed;
    nk_maxsim_packed_header_t const *document_header = (nk_maxsim_packed_header_t const *)document_packed;

    nk_maxsim_packed_regions_f64_t regions;
    regions.depth_i8_padded = query_header->depth_i8_padded;
    regions.query_quantized = (nk_i8_t const *)((char const *)query_packed + query_header->offset_i8_data);
    regions.document_quantized = (nk_i8_t const *)((char const *)document_packed + document_header->offset_i8_data);
    regions.query_metadata = (nk_maxsim_vector_metadata_f64_t const *)((char const *)query_packed +
                                                                       query_header->offset_metadata);
    regions.document_metadata = (nk_maxsim_vector_metadata_f64_t const *)((char const *)document_packed +
                                                                          document_header->offset_metadata);
    regions.query_originals = (char const *)query_packed + query_header->offset_original_data;
    regions.document_originals = (char const *)document_packed + document_header->offset_original_data;
    regions.query_original_stride = query_header->original_stride;
    regions.document_original_stride = document_header->original_stride;
    return regions;
}

/** Region pointers of two bf16 or f16 packs. */
typedef struct {
    nk_size_t depth_i8_padded;
    nk_i8_t const *query_quantized;
    nk_i8_t const *document_quantized;
    nk_maxsim_vector_metadata_f32_t const *query_metadata;
    nk_maxsim_vector_metadata_f32_t const *document_metadata;
    char const *query_originals;
    char const *document_originals;
    nk_size_t query_original_stride;
    nk_size_t document_original_stride;
} nk_maxsim_packed_regions_f32_t;

NUMKONG_INLINE nk_maxsim_packed_regions_f32_t nk_maxsim_extract_packed_regions_f32_serial_( //
    void const *query_packed, void const *document_packed) {

    nk_maxsim_packed_header_t const *query_header = (nk_maxsim_packed_header_t const *)query_packed;
    nk_maxsim_packed_header_t const *document_header = (nk_maxsim_packed_header_t const *)document_packed;

    nk_maxsim_packed_regions_f32_t regions;
    regions.depth_i8_padded = query_header->depth_i8_padded;
    regions.query_quantized = (nk_i8_t const *)((char const *)query_packed + query_header->offset_i8_data);
    regions.document_quantized = (nk_i8_t const *)((char const *)document_packed + document_header->offset_i8_data);
    regions.query_metadata = (nk_maxsim_vector_metadata_f32_t const *)((char const *)query_packed +
                                                                       query_header->offset_metadata);
    regions.document_metadata = (nk_maxsim_vector_metadata_f32_t const *)((char const *)document_packed +
                                                                          document_header->offset_metadata);
    regions.query_originals = (char const *)query_packed + query_header->offset_original_data;
    regions.document_originals = (char const *)document_packed + document_header->offset_original_data;
    regions.query_original_stride = query_header->original_stride;
    regions.document_original_stride = document_header->original_stride;
    return regions;
}

/**
 *  @brief Computes padded i8 depth and total packed buffer size for maxsim.
 *
 *  The layout is the header, then the i8 data, the metadata and the originals, each 64B-aligned.
 *
 *  @param[in] vector_count Number of vectors to pack.
 *  @param[in] depth Number of elements per vector.
 *  @param[in] original_element_bytes Size of each original element (2 for bf16, 4 for f32).
 *  @param[in] depth_simd_dimensions SIMD width for i8 depth padding (1 for serial).
 */
NUMKONG_INLINE nk_size_t nk_maxsim_pack_size_serial_( //
    nk_size_t vector_count, nk_size_t depth,          //
    nk_size_t original_element_bytes, nk_size_t depth_simd_dimensions) {

    // Pad i8 depth to SIMD width
    nk_size_t depth_i8_padded = nk_size_round_up_to_multiple_(depth, depth_simd_dimensions);

    // Break power-of-2 strides for cache associativity
    if ((depth_i8_padded & (depth_i8_padded - 1)) == 0 && depth_i8_padded > 0) depth_i8_padded += depth_simd_dimensions;

    // Calculate region sizes
    nk_size_t const header_size = sizeof(nk_maxsim_packed_header_t);
    nk_size_t const i8_region_size = nk_size_round_up_to_multiple_(vector_count * depth_i8_padded, 64);
    // Both metadata layouts span 16 bytes
    nk_size_t const metadata_region_size = nk_size_round_up_to_multiple_(
        vector_count * sizeof(nk_maxsim_vector_metadata_f32_t), 64);
    nk_size_t const original_stride = nk_size_round_up_to_multiple_(depth * original_element_bytes, 64);
    nk_size_t const originals_region_size = vector_count * original_stride;

    return header_size + i8_region_size + metadata_region_size + originals_region_size;
}

/** Every CPU MaxSim pack opens with its vector count and depth, whichever capability packed it. */
NUMKONG_INLINE nk_status_t nk_maxsim_packed_shape_(void const *packed, nk_size_t *vectors, nk_size_t *depth) {
    nk_maxsim_packed_header_t header;
    nk_copy_bytes_(&header, packed, sizeof(header));
    nk_capability_t const producer = header.capability;
    if (!(producer & nk_cap_cpus_k) || (producer & (producer - 1))) return nk_pack_mismatch_k;
    *vectors = header.vectors;
    *depth = header.depth;
    return nk_success_k;
}

/** How far one query's screened score s = dot_i8 · w_d may stray from dot(q, d) / (scale_q · ‖d‖),
 *  as @c base + w_d · @c per_weight. */
typedef struct {
    nk_f32_t base;
    nk_f32_t per_weight;
} nk_maxsim_screen_error_t;

/** Rounding residues e_q, e_d of norm ≤ r = ½√depth give |error| ≤ r + w_d · (r / w_q + r²).
 *  It holds as ‖q / scale_q‖ = 1 / w_q and ‖d / scale_d‖ · w_d = 1.
 *  The extra depth · 2⁻²¹ / w_q term absorbs the f32 norm rounding. */
NUMKONG_INLINE nk_maxsim_screen_error_t nk_maxsim_screen_error_serial_( //
    nk_f32_t query_screen_weight, nk_f32_t residue, nk_size_t depth) NUMKONG_STREAMABLE_ {
    nk_f32_t const query_scaled_norm = query_screen_weight > 0.0f ? 1.0f / query_screen_weight : 0.0f;
    nk_maxsim_screen_error_t error;
    error.base = residue + (nk_f32_t)depth / 2097152.0f * query_scaled_norm;
    error.per_weight = residue * (query_scaled_norm + residue);
    return error;
}

/** Raises @p lower_bound to the best screened score, less its error, among @p document_count dots
 *  spaced @p dots_stride apart, weighted by screening weights spaced @p weights_stride apart. */
NUMKONG_INLINE void nk_maxsim_screen_lower_bound_serial_(                                           //
    nk_i32_t const *dots, nk_size_t dots_stride, nk_f32_t const *weights, nk_size_t weights_stride, //
    nk_size_t document_count, nk_maxsim_screen_error_t error, nk_f32_t *lower_bound) NUMKONG_STREAMABLE_ {
    nk_f32_t bound = *lower_bound;
    for (nk_size_t document_index = 0; document_index < document_count; document_index++) {
        nk_f32_t const weight = weights[document_index * weights_stride];
        nk_f32_t const low = (nk_f32_t)dots[document_index * dots_stride] * weight - error.base -
                             weight * error.per_weight;
        if (low > bound) bound = low;
    }
    *lower_bound = bound;
}

/** Lists into @p candidates the documents whose screened score plus error reaches @p lower_bound,
 *  the only ones that can hold the exact maximum, and returns their count. */
NUMKONG_INLINE nk_size_t nk_maxsim_screen_candidates_serial_(                                       //
    nk_i32_t const *dots, nk_size_t dots_stride, nk_f32_t const *weights, nk_size_t weights_stride, //
    nk_size_t document_count, nk_maxsim_screen_error_t error, nk_f32_t lower_bound,                 //
    nk_u32_t *candidates) NUMKONG_STREAMABLE_ {
    nk_size_t candidate_count = 0;
    for (nk_size_t document_index = 0; document_index < document_count; document_index++) {
        nk_f32_t const weight = weights[document_index * weights_stride];
        nk_f32_t const high = (nk_f32_t)dots[document_index * dots_stride] * weight + error.base +
                              weight * error.per_weight;
        if (high >= lower_bound) candidates[candidate_count++] = (nk_u32_t)document_index;
    }
    return candidate_count;
}

/** Zero, or NaN when one of @p count vectors' @p metadata holds a NaN inverse norm: a NaN element
 *  makes every angle of its vector NaN, and so every minimum it enters. */
NUMKONG_INLINE nk_f32_t nk_maxsim_nan_poison_f32_serial_(nk_maxsim_vector_metadata_f32_t const *metadata,
                                                         nk_size_t count) {
    nk_f32_t poison = 0;
    for (nk_size_t index = 0; index < count; index++) poison += metadata[index].inverse_norm * 0;
    return poison;
}

/** Zero, or NaN when one of @p count vectors' @p metadata holds a NaN inverse norm, as
 *  @c nk_maxsim_nan_poison_f32_serial_ does. */
NUMKONG_INLINE nk_f64_t nk_maxsim_nan_poison_f64_serial_(nk_maxsim_vector_metadata_f64_t const *metadata,
                                                         nk_size_t count) {
    nk_f64_t poison = 0;
    for (nk_size_t index = 0; index < count; index++) poison += metadata[index].inverse_norm * 0;
    return poison;
}

/** Zero, or NaN when a NaN vector is present: the screen cannot rank those, so
 *  they answer first. */
NUMKONG_INLINE nk_f32_t nk_maxsim_packed_poison_f32_serial_(nk_maxsim_packed_regions_f32_t const *regions,
                                                            nk_size_t query_count, nk_size_t document_count) {
    return nk_maxsim_nan_poison_f32_serial_(regions->query_metadata, query_count) +
           nk_maxsim_nan_poison_f32_serial_(regions->document_metadata, document_count);
}

/** Zero, or NaN when a NaN vector is present, as @c nk_maxsim_packed_poison_f32_serial_ does. */
NUMKONG_INLINE nk_f64_t nk_maxsim_packed_poison_f64_serial_(nk_maxsim_packed_regions_f64_t const *regions,
                                                            nk_size_t query_count, nk_size_t document_count) {
    return nk_maxsim_nan_poison_f64_serial_(regions->query_metadata, query_count) +
           nk_maxsim_nan_poison_f64_serial_(regions->document_metadata, document_count);
}

/** Resets the screening errors, lower bounds and best cosines of @p query_tile queries
 *  from @p query_start. */
NUMKONG_INLINE void nk_maxsim_query_tile_begin_f32_serial_(                                      //
    nk_maxsim_packed_regions_f32_t const *regions, nk_size_t query_start, nk_size_t query_tile,  //
    nk_f32_t residue, nk_size_t depth, nk_maxsim_screen_error_t *errors, nk_f32_t *lower_bounds, //
    nk_f32_t *best_cosines) {
    for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
        errors[query_index] = nk_maxsim_screen_error_serial_(
            regions->query_metadata[query_start + query_index].screen_weight_f32, residue, depth);
        lower_bounds[query_index] = NUMKONG_F32_MIN;
        best_cosines[query_index] = NUMKONG_F32_MIN;
    }
}

/** Resets the screening errors, lower bounds and best cosines of @p query_tile queries
 *  from @p query_start, as @c nk_maxsim_query_tile_begin_f32_serial_ does. */
NUMKONG_INLINE void nk_maxsim_query_tile_begin_f64_serial_(                                      //
    nk_maxsim_packed_regions_f64_t const *regions, nk_size_t query_start, nk_size_t query_tile,  //
    nk_f32_t residue, nk_size_t depth, nk_maxsim_screen_error_t *errors, nk_f32_t *lower_bounds, //
    nk_f64_t *best_cosines) {
    for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
        errors[query_index] = nk_maxsim_screen_error_serial_(
            regions->query_metadata[query_start + query_index].screen_weight_f32, residue, depth);
        lower_bounds[query_index] = NUMKONG_F32_MIN;
        best_cosines[query_index] = NUMKONG_F32_MIN;
    }
}

/** Screens one query's contiguous @p dots against a document tile: raises @p lower_bound, lists
 *  into @p candidates the documents the screen cannot rule out, and returns their count. */
NUMKONG_INLINE nk_size_t nk_maxsim_screen_query_serial_(                                              //
    nk_i32_t const *dots, nk_f32_t const *weights, nk_size_t weights_stride, nk_size_t document_tile, //
    nk_maxsim_screen_error_t error, nk_f32_t *lower_bound, nk_u32_t *candidates) {
    nk_maxsim_screen_lower_bound_serial_(dots, 1, weights, weights_stride, document_tile, error, lower_bound);
    return nk_maxsim_screen_candidates_serial_(dots, 1, weights, weights_stride, document_tile, error, *lower_bound,
                                               candidates);
}

/** Raises @p lower_bound to the screened score a document needs to beat @p best_cosine, its
 *  query's best cosine refined in F32. The screen bounds the cosine over the query's screening
 *  weight from above, so a document screened below (best − (depth + 8) · unit roundoff) /
 *  weight, widened by the weight's rounding, refines to less than the best. Zero queries and
 *  unrefined starts keep their bound. */
NUMKONG_INLINE void nk_maxsim_screen_floor_f32_serial_(nk_f32_t best_cosine, nk_f32_t query_screen_weight,
                                                       nk_size_t depth, nk_f32_t *lower_bound) {
    if (!(query_screen_weight > 0) || best_cosine < -1) return;
    nk_f32_t const unit = (nk_f32_t)nk_accumulation_error_bound(nk_f32_k);
    nk_f32_t const floor = (best_cosine - (nk_f32_t)(depth + 8) * unit) / query_screen_weight;
    nk_f32_t const widened = floor - (floor < 0 ? -floor : floor) * 0x1p-20f;
    if (widened > *lower_bound) *lower_bound = widened;
}

/** Raises @p lower_bound as @c nk_maxsim_screen_floor_f32_serial_ does, for a best cosine refined
 *  in F64. */
NUMKONG_INLINE void nk_maxsim_screen_floor_f64_serial_(nk_f64_t best_cosine, nk_f32_t query_screen_weight,
                                                       nk_size_t depth, nk_f32_t *lower_bound) {
    if (!(query_screen_weight > 0) || best_cosine < -1) return;
    nk_f64_t const unit = nk_accumulation_error_bound(nk_f64_k);
    nk_f64_t const floor = (best_cosine - (nk_f64_t)(depth + 8) * unit) / query_screen_weight;
    nk_f64_t const widened = floor - (floor < 0 ? -floor : floor) * 0x1p-20;
    if (widened > *lower_bound) *lower_bound = (nk_f32_t)widened;
}

/** Raises @p best_cosine to the cosine of a refined @p dot, given the vectors' inverse norms. */
NUMKONG_INLINE void nk_maxsim_best_cosine_update_f32_serial_(nk_f32_t dot, nk_f32_t query_inverse_norm,
                                                             nk_f32_t document_inverse_norm, nk_f32_t *best_cosine) {
    nk_f32_t cosine = dot * query_inverse_norm * document_inverse_norm;
    // Two zero vectors are 0 apart, as in `spatials.h`
    if (query_inverse_norm == 0 && document_inverse_norm == 0) cosine = 1;
    if (cosine > *best_cosine) *best_cosine = cosine;
}

/** Raises @p best_cosine to the cosine of a refined @p dot, given the vectors' inverse norms. */
NUMKONG_INLINE void nk_maxsim_best_cosine_update_f64_serial_(nk_f64_t dot, nk_f64_t query_inverse_norm,
                                                             nk_f64_t document_inverse_norm, nk_f64_t *best_cosine) {
    nk_f64_t cosine = dot * query_inverse_norm * document_inverse_norm;
    // Two zero vectors are 0 apart, as in `spatials.h`
    if (query_inverse_norm == 0 && document_inverse_norm == 0) cosine = 1;
    if (cosine > *best_cosine) *best_cosine = cosine;
}

/** Adds angular distances 1 - cosine of @p query_count best cosines to the total. */
NUMKONG_INLINE void nk_maxsim_angular_accumulate_f32_serial_(nk_f32_t const *best_cosines, nk_size_t query_count,
                                                             nk_f32_t *total_angular_distance) {
    for (nk_size_t query_index = 0; query_index < query_count; query_index++) {
        nk_f32_t angular = 1.0f - best_cosines[query_index];
        if (angular < 0.0f) angular = 0.0f;
        *total_angular_distance += angular;
    }
}

/** Adds angular distances 1 - cosine of @p query_count best cosines to the compensated total. */
NUMKONG_INLINE void nk_maxsim_angular_accumulate_f64_serial_(nk_f64_t const *best_cosines, nk_size_t query_count,
                                                             nk_f64_t *total_angular_distance,
                                                             nk_f64_t *total_compensation) {
    for (nk_size_t query_index = 0; query_index < query_count; query_index++) {
        nk_f64_t angular = 1.0 - best_cosines[query_index];
        if (angular < 0.0) angular = 0.0;
        nk_dot2_f64_serial_(total_angular_distance, total_compensation, angular, 1.0);
    }
}

/** Checks both packs against @p capability and reads their vector counts and shared depth. */
NUMKONG_INLINE nk_status_t nk_maxsim_packed_validate_(void const *query_packed, void const *document_packed,
                                                      nk_capability_t capability, nk_size_t *query_count,
                                                      nk_size_t *document_count, nk_size_t *depth) {
    nk_maxsim_packed_header_t const *query_header = (nk_maxsim_packed_header_t const *)query_packed;
    nk_maxsim_packed_header_t const *document_header = (nk_maxsim_packed_header_t const *)document_packed;
    if (query_header->capability != capability || document_header->capability != capability) return nk_pack_mismatch_k;
    if (query_header->depth != document_header->depth) return nk_unexpected_dimensions_k;
    *query_count = query_header->vectors, *document_count = document_header->vectors, *depth = query_header->depth;
    return nk_success_k;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_MAXSIM

/*  Keep the serial instantiations below actually scalar, regardless of build type.
 *  See dots/serial.h for rationale. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_status_t nk_maxsim_pack_size_bf16_serial(nk_size_t vector_count, nk_size_t depth,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_bf16_t), 1);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_bf16_serial(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_size_f32_serial(nk_size_t vector_count, nk_size_t depth,
                                                       nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F32) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_f32_t), 1);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_f32_serial(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_bf16_serial( //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const element_bytes = sizeof(nk_bf16_t);
    nk_size_t depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 1, element_bytes,
                                                                      nk_cap_serial_k);

    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized_i8 = (nk_i8_t *)((char *)packed + header->offset_i8_data);
    nk_maxsim_vector_metadata_f32_t *metadata = (nk_maxsim_vector_metadata_f32_t *)((char *)packed +
                                                                                    header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    nk_size_t const original_stride = header->original_stride;

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++)
        nk_maxsim_pack_vector_bf16_serial_((nk_bf16_t const *)((char const *)vectors + vector_index * stride), depth,
                                           (nk_bf16_t *)(originals + vector_index * original_stride),
                                           quantized_i8 + vector_index * depth_i8_padded, metadata + vector_index);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_maxsim_pack_f32_serial( //
    nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const element_bytes = sizeof(nk_f32_t);
    nk_size_t depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 1, element_bytes,
                                                                      nk_cap_serial_k);

    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized_i8 = (nk_i8_t *)((char *)packed + header->offset_i8_data);
    nk_maxsim_vector_metadata_f64_t *metadata = (nk_maxsim_vector_metadata_f64_t *)((char *)packed +
                                                                                    header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    nk_size_t const original_stride = header->original_stride;

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++)
        nk_maxsim_pack_vector_f32_serial_((nk_f32_t const *)((char const *)vectors + vector_index * stride), depth,
                                          (nk_f32_t *)(originals + vector_index * original_stride),
                                          quantized_i8 + vector_index * depth_i8_padded, metadata + vector_index);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_maxsim_pack_size_f16_serial(nk_size_t vector_count, nk_size_t depth,
                                                       nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_f16_t), 1);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_f16_serial(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_f16_serial( //
    nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const element_bytes = sizeof(nk_f16_t);
    nk_size_t depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 1, element_bytes,
                                                                      nk_cap_serial_k);

    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized_i8 = (nk_i8_t *)((char *)packed + header->offset_i8_data);
    nk_maxsim_vector_metadata_f32_t *metadata = (nk_maxsim_vector_metadata_f32_t *)((char *)packed +
                                                                                    header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    nk_size_t const original_stride = header->original_stride;

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++)
        nk_maxsim_pack_vector_f16_serial_((nk_f16_t const *)((char const *)vectors + vector_index * stride), depth,
                                          (nk_f16_t *)(originals + vector_index * original_stride),
                                          quantized_i8 + vector_index * depth_i8_padded, metadata + vector_index);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_MAXSIM

#endif // NUMKONG_TARGET_SERIAL

/** DType-agnostic coarse i8 kernel for the serial backend, writing the signed i8 × i8 dot products,
 *  which need no bias correction here. */
NUMKONG_INLINE void nk_maxsim_coarse_dots_serial_(       //
    nk_i8_t const *query_i8, nk_i8_t const *document_i8, //
    nk_size_t query_count, nk_size_t document_count,     //
    nk_size_t depth_i8_padded, nk_i32_t *dots) {
    // Primary path: 4-query grouping
    nk_size_t query_block_start_index = 0;
    for (; query_block_start_index + 4 <= query_count; query_block_start_index += 4) {
        for (nk_size_t document_index = 0; document_index < document_count; document_index++) {
            nk_i8_t const *document_i8_row = document_i8 + document_index * depth_i8_padded;
            nk_i32_t accumulator_i32[4] = {0, 0, 0, 0};

            for (nk_size_t dim_index = 0; dim_index < depth_i8_padded; dim_index++) {
                nk_i32_t document_value = (nk_i32_t)document_i8_row[dim_index];
                accumulator_i32[0] += (nk_i32_t)query_i8[(query_block_start_index + 0) * depth_i8_padded + dim_index] *
                                      document_value;
                accumulator_i32[1] += (nk_i32_t)query_i8[(query_block_start_index + 1) * depth_i8_padded + dim_index] *
                                      document_value;
                accumulator_i32[2] += (nk_i32_t)query_i8[(query_block_start_index + 2) * depth_i8_padded + dim_index] *
                                      document_value;
                accumulator_i32[3] += (nk_i32_t)query_i8[(query_block_start_index + 3) * depth_i8_padded + dim_index] *
                                      document_value;
            }

            for (nk_size_t query_tile_index = 0; query_tile_index < 4; query_tile_index++)
                dots[(query_block_start_index + query_tile_index) * document_count + document_index] =
                    accumulator_i32[query_tile_index];
        }
    }

    // Edge path: remaining 1-3 queries
    for (nk_size_t query_index = query_block_start_index; query_index < query_count; query_index++) {
        nk_i8_t const *query_i8_row = query_i8 + query_index * depth_i8_padded;

        for (nk_size_t document_index = 0; document_index < document_count; document_index++) {
            nk_i8_t const *document_i8_row = document_i8 + document_index * depth_i8_padded;
            nk_i32_t accumulator_i32 = 0;

            for (nk_size_t dim_index = 0; dim_index < depth_i8_padded; dim_index++)
                accumulator_i32 += (nk_i32_t)query_i8_row[dim_index] * (nk_i32_t)document_i8_row[dim_index];

            dots[query_index * document_count + document_index] = accumulator_i32;
        }
    }
}

NUMKONG_INLINE nk_f32_t nk_maxsim_refine_bf16_serial_(void const *query, void const *document, nk_size_t depth) {
    nk_f32_t dot;
    nk_dot_bf16_serial_((nk_bf16_t const *)query, (nk_bf16_t const *)document, depth, &dot);
    return dot;
}

NUMKONG_INLINE nk_f64_t nk_maxsim_refine_f32_serial_(void const *query, void const *document, nk_size_t depth) {
    nk_f64_t dot;
    nk_dot_f32_serial_((nk_f32_t const *)query, (nk_f32_t const *)document, depth, &dot);
    return dot;
}

NUMKONG_INLINE nk_f32_t nk_maxsim_refine_f16_serial_(void const *query, void const *document, nk_size_t depth) {
    nk_f32_t dot;
    nk_dot_f16_serial_((nk_f16_t const *)query, (nk_f16_t const *)document, depth, &dot);
    return dot;
}

#if NUMKONG_TARGET_SERIAL

#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their BF16 originals and raises @p best_cosine to the best of them. */
NUMKONG_OUTLINED void nk_maxsim_refine_candidates_bf16_serial_(nk_maxsim_packed_regions_f32_t const *regions,
                                                               nk_size_t query_index, nk_size_t document_start,
                                                               nk_u32_t const *candidates, nk_size_t candidate_count,
                                                               nk_size_t depth, nk_f32_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f32_t const dot = nk_maxsim_refine_bf16_serial_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f32_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

#if NUMKONG_FAMILY_MAXSIM
NUMKONG_API nk_status_t nk_maxsim_packed_bf16_serial( //
    void const *query_packed, void const *document_packed, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_serial_k,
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
            nk_maxsim_coarse_dots_serial_(regions.query_quantized + query_start * regions.depth_i8_padded,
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
                nk_maxsim_refine_candidates_bf16_serial_(&regions, query_global_index, document_start, candidates,
                                                         candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f32_serial_(best_cosines, query_tile, &total_angular_distance);
    }
    *result = total_angular_distance;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_MAXSIM

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their F32 originals and raises @p best_cosine to the best of them. */
NUMKONG_OUTLINED void nk_maxsim_refine_candidates_f32_serial_(nk_maxsim_packed_regions_f64_t const *regions,
                                                              nk_size_t query_index, nk_size_t document_start,
                                                              nk_u32_t const *candidates, nk_size_t candidate_count,
                                                              nk_size_t depth, nk_f64_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f64_t const dot = nk_maxsim_refine_f32_serial_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f64_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

#if NUMKONG_FAMILY_MAXSIM
NUMKONG_API nk_status_t nk_maxsim_packed_f32_serial( //
    void const *query_packed, void const *document_packed, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_serial_k,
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
            nk_maxsim_coarse_dots_serial_(regions.query_quantized + query_start * regions.depth_i8_padded,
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
                nk_maxsim_refine_candidates_f32_serial_(&regions, query_global_index, document_start, candidates,
                                                        candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f64_serial_(best_cosines, query_tile, &total_angular_distance,
                                                 &total_compensation);
    }
    *result = (total_angular_distance + total_compensation);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_MAXSIM

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their F16 originals and raises @p best_cosine to the best of them. */
NUMKONG_OUTLINED void nk_maxsim_refine_candidates_f16_serial_(nk_maxsim_packed_regions_f32_t const *regions,
                                                              nk_size_t query_index, nk_size_t document_start,
                                                              nk_u32_t const *candidates, nk_size_t candidate_count,
                                                              nk_size_t depth, nk_f32_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f32_t const dot = nk_maxsim_refine_f16_serial_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f32_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

#if NUMKONG_FAMILY_MAXSIM
NUMKONG_API nk_status_t nk_maxsim_packed_f16_serial( //
    void const *query_packed, void const *document_packed, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_serial_k,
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
            nk_maxsim_coarse_dots_serial_(regions.query_quantized + query_start * regions.depth_i8_padded,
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
                nk_maxsim_refine_candidates_f16_serial_(&regions, query_global_index, document_start, candidates,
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

#endif // NUMKONG_TARGET_SERIAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_MAXSIM_SERIAL_H
