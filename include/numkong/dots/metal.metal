/**
 *  @file include/numkong/dots/metal.metal
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batched Dot Products on the SIMT cores of every Apple GPU, from Metal family 7 on.
 *
 *  @sa include/numkong/dots/metal.h, which embeds and launches this source
 *  @sa include/numkong/dots/simt.cuh, the CUDA and ROCm sibling
 *
 *  The baseline every Apple capability stands on, under Metal 4.0 but with no @c matmul2d and no
 *  @c simdgroup_matrix. Each of 256 threads owns a 4 × 4 grid of one 64 × 64 output tile, over
 *  16-deep slabs of A and B widened into threadgroup memory. Sums accumulate in @c float or, for
 *  integer codes, in @c uint modulo 2³². Apple GPUs lack F64 arithmetic units. A tile below the
 *  diagonal of a Gram matrix exits before any load, and a distance tile sums its rows' squares out
 *  of the slabs it staged, as @c nk_dots_tile_f16_cuda_ does. The pack, the launch records and the
 *  stamp of every tile's entries live here too, for the other sources to build on, while the dtype
 *  classes and block-scale helpers they read live in <tt>types.metal</tt>.
 *
 *  Block-scaled tiles fold each block scale into the values they stage, MX ones relative to the
 *  largest scale of their row or column, so one tile sums the whole depth; MX cells whose scales
 *  spread past that window add each block's sum times its two scales into a compensated @c float
 *  pair carrying its own exponent, which rounds once. Integer distances form ab − d² and a + b − 2d
 *  in 64-bit integers before a @c float tail, as the CPU finalizers do.
 *
 *  Every kernel binds only its launch record, at buffer slot 0, and reads its operands through the
 *  GPU addresses that open it, so a caller holding its own heaps may fill the record directly.
 */

/** The bytes at @p row up to @p bytes, at most a chunk of them, read one at a time so no load
 *  passes the row's end, and zero after. */
inline uint4 nk_tail_load_metal_(device uchar const *row, uint bytes) {
    uint4 words = uint4(0);
    for (uint byte = 0; byte != bytes; ++byte) words[byte / 4] |= uint(row[byte]) << (byte % 4 * 8);
    return words;
}

/** The UE4M3 scales of the two 16-value blocks from @p first_dimension of a line's @p scales, the
 *  first in the low byte, and 0 for blocks past the depth or a null line, so they stage zeros. */
inline uint nk_dots_scale_pair_ue4m3_metal_(device uchar const *scales, uint first_dimension, uint depth) {
    if (!scales || first_dimension >= depth) return 0;
    uint const block = first_dimension / 16;
    return first_dimension + 16 < depth ? uint(scales[block]) | (uint(scales[block + 1]) << 8) : uint(scales[block]);
}

/*  Four codes widened to @c half by shifting their magnitude bits under the half exponent: each
 *  half is the value times a power of two, exponent-0 codes landing exactly on half subnormals.
 *  The M5's @c matmul2d and half multiplies keep those; other tiers widen them to @c float first,
 *  as @c nk_ue4m3_to_f32_metal_ widens its subnormal halves. Codes come low byte first. */

/** Four E4M3 codes as their values times 2⁻⁸, the NaN code 0x7F marked all-ones first. */
inline half4 nk_e4m3x4_to_f16x4_shifted_metal_(uint codes) {
    uint const low = (codes & 0xFFu) | ((codes & 0xFF00u) << 8);
    uint const high = ((codes >> 16) & 0xFFu) | ((codes >> 8) & 0xFF0000u);
    uint const low_magnitudes = low & 0x007F007Fu, high_magnitudes = high & 0x007F007Fu;
    // Adding one carries into bit 7 of a lane only from the NaN magnitude 0x7F
    uint const low_nans = (low_magnitudes + 0x00010001u) & 0x00800080u;
    uint const high_nans = (high_magnitudes + 0x00010001u) & 0x00800080u;
    return as_type<half4>(uint2(((low & 0x00800080u) << 8) | (low_magnitudes << 7) | (low_nans * 0xFCu),
                                ((high & 0x00800080u) << 8) | (high_magnitudes << 7) | (high_nans * 0xFCu)));
}

/** Four E3M2 codes, their low six bits, as their values times 2⁻¹². */
inline half4 nk_e3m2x4_to_f16x4_shifted_metal_(uint codes) {
    uint const low = (codes & 0xFFu) | ((codes & 0xFF00u) << 8);
    uint const high = ((codes >> 16) & 0xFFu) | ((codes >> 8) & 0xFF0000u);
    return as_type<half4>(uint2(((low & 0x00200020u) << 10) | ((low & 0x001F001Fu) << 8),
                                ((high & 0x00200020u) << 10) | ((high & 0x001F001Fu) << 8)));
}

/** Four E2M3 codes, their low six bits, as their values times 2⁻¹⁴. */
inline half4 nk_e2m3x4_to_f16x4_shifted_metal_(uint codes) {
    uint const low = (codes & 0xFFu) | ((codes & 0xFF00u) << 8);
    uint const high = ((codes >> 16) & 0xFFu) | ((codes >> 8) & 0xFF0000u);
    return as_type<half4>(uint2(((low & 0x00200020u) << 10) | ((low & 0x001F001Fu) << 7),
                                ((high & 0x00200020u) << 10) | ((high & 0x001F001Fu) << 7)));
}

/** Four E2M1 codes, the nibbles of the low 16 bits of @p codes, the low nibble first, as their
 *  values times 2⁻¹⁴. */
inline half4 nk_e2m1x4_to_f16x4_shifted_metal_(uint codes) {
    uint const low = (codes & 0xFu) | ((codes << 12) & 0xF0000u);
    uint const high = ((codes >> 8) & 0xFu) | ((codes << 4) & 0xF0000u);
    return as_type<half4>(uint2(((low & 0x00070007u) << 9) | ((low & 0x00080008u) << 12),
                                ((high & 0x00070007u) << 9) | ((high & 0x00080008u) << 12)));
}

/** Chunk @p chunk_index of the row at GPU address @p row_address, @p dimensions of its
 *  @p chunk_values inside the depth: whole from a 16-byte aligned row and bytewise otherwise, since
 *  a pack's source stride need not be value-aligned, and zero past the depth. */
inline uint4 nk_lane_chunk_metal_(ulong row_address, uint chunk_index, uint dimensions, uint chunk_values) {
    device uchar const *row = (device uchar const *)row_address;
    device uint4 const *chunks = (device uint4 const *)row_address;
    return (row_address & 15) == 0 && dimensions == chunk_values
               ? chunks[chunk_index]
               : nk_tail_load_metal_(row + chunk_index * 16, dimensions * 16 / chunk_values);
}

/** @p sum plus the squares of @p values, in lane order. */
inline float nk_dots_sumsq_f32x4_metal_(float sum, float4 values) {
    sum += values.x * values.x;
    sum += values.y * values.y;
    sum += values.z * values.z;
    sum += values.w * values.w;
    return sum;
}

inline uint nk_dots_sumsq_u32x4_metal_(uint sum, uint4 values) {
    sum += values.x * values.x;
    sum += values.y * values.y;
    sum += values.z * values.z;
    sum += values.w * values.w;
    return sum;
}

/**
 *  @brief Stamps a lane's share of a row's squares, @c nk_dots_sumsq_lane_<input_type_name>_metal_,
 *      as @c nk_define_dots_sumsq_lane_simt_ stamps the share of CUDA's packs.
 *  @param[in] value_type The dtype class of <tt>types.metal</tt> whose @c quad widens a chunk.
 *  @param[in] norm_suffix @c f32 or @c u32, matching @c squared_norm_t.
 *
 *  A lane's share of the squares of the row at GPU address @p row_address, over its 16-byte chunks
 *  lane, lane + 32 and on, which the caller's @c simd_sum completes. Packs and the @c apple10 row
 *  norms both run it. The block scales and tensor scale every pack norm takes go unused.
 */
#define nk_define_dots_sumsq_lane_metal_(input_type_name, value_type, norm_suffix)                                 \
    nk::value_type::squared_norm_t nk_dots_sumsq_lane_##input_type_name##_metal_(                                  \
        ulong row_address, uint depth, uint lane, device uchar const *, float) {                                   \
        constexpr uint chunk_values = nk::value_type::chunk_values;                                                \
        nk::value_type::squared_norm_t sum = 0;                                                                    \
        for (uint chunk_index = lane; chunk_index < nk::divide_round_up(depth, chunk_values); chunk_index += 32) { \
            uint const dimensions = min(depth - chunk_index * chunk_values, chunk_values);                         \
            uint4 const chunk = nk_lane_chunk_metal_(row_address, chunk_index, dimensions, chunk_values);          \
            for (uint quad = 0; quad != chunk_values / 4; ++quad)                                                  \
                sum = nk_dots_sumsq_##norm_suffix##x4_metal_(                                                      \
                    sum, vec<nk::value_type::squared_norm_t, 4>(nk::value_type::quad(chunk, quad)));               \
        }                                                                                                          \
        return sum;                                                                                                \
    }

nk_define_dots_sumsq_lane_metal_(i8, i8_t, u32)
nk_define_dots_sumsq_lane_metal_(u8, u8_t, u32)
nk_define_dots_sumsq_lane_metal_(i4, i4x2_t, u32)
nk_define_dots_sumsq_lane_metal_(u4, u4x2_t, u32)
nk_define_dots_sumsq_lane_metal_(f16, f16_t, f32)
nk_define_dots_sumsq_lane_metal_(bf16, bf16_t, f32)
nk_define_dots_sumsq_lane_metal_(e4m3, e4m3_t, f32)
nk_define_dots_sumsq_lane_metal_(e5m2, e5m2_t, f32)
nk_define_dots_sumsq_lane_metal_(e3m2, e3m2_t, f32)
nk_define_dots_sumsq_lane_metal_(e2m3, e2m3_t, f32)
nk_define_dots_sumsq_lane_metal_(e2m1, e2m1x2_t, f32)

#undef nk_define_dots_sumsq_lane_metal_

/** Whether a BF16 row's F32 sum of squares @p sumsq over @p depth values keeps clear of both ends
 *  of F32's range, from 2^-100 up, as @c nk_reduce_moments_in_range_bf16_serial_ decides, a NaN one
 *  included. Bit tests stand in for the comparisons fast math drops. */
inline bool nk_dots_sumsq_in_range_bf16_metal_(float sumsq, uint depth) {
    uint const bits = as_type<uint>(sumsq) & 0x7FFFFFFFu;
    float const padding = 1 + (4.0f * float(depth) + 256) * as_type<float>(0x33800000u);
    return (bits >= 0x0D800000u && as_type<uint>(sumsq * padding) < 0x7E800000u) || bits > 0x7F800000u;
}

/** Whether a cross distance of @p depth BF16 values can stand on its F32 squared norms @p a_sumsq
 *  and @p b_sumsq, as @c nk_dots_norms_in_range_bf16_serial_ decides: each zero, NaN, or in the
 *  window of @c nk_dots_sumsq_in_range_bf16_metal_. */
inline bool nk_dots_norms_in_range_bf16_metal_(float a_sumsq, float b_sumsq, uint depth) {
    return ((as_type<uint>(a_sumsq) & 0x7FFFFFFFu) == 0 || nk_dots_sumsq_in_range_bf16_metal_(a_sumsq, depth)) &&
           ((as_type<uint>(b_sumsq) & 0x7FFFFFFFu) == 0 || nk_dots_sumsq_in_range_bf16_metal_(b_sumsq, depth));
}

/** The squares of the @p depth BF16 values at GPU address @p row_address in 32-bit digits of
 *  2^-266, each exact, rounded once to F32 on one thread. Outlined, so packs whose norms stay clear
 *  of F32's range never carry its digits. */
__attribute__((noinline)) float nk_dots_sumsq_fixed_bf16_metal_(ulong row_address, uint depth) {
    device uchar const *row = (device uchar const *)row_address;
    ulong digits[19] = {0};
    bool saw_nan = false, saw_infinity = false;
    for (uint index = 0; index < depth; ++index) {
        ulong const offset = 2ul * index;
        uint const bits = uint(row[offset]) | uint(row[offset + 1]) << 8;
        uint const exponent = (bits >> 7) & 0xFFu, mantissa = bits & 0x7Fu;
        if (exponent == 0xFFu) {
            saw_nan = saw_nan || mantissa != 0, saw_infinity = saw_infinity || mantissa == 0;
            continue;
        }
        uint const significand = exponent ? 0x80u | mantissa : mantissa, shift = exponent ? 2 * (exponent - 1) : 0;
        ulong const square = ulong(significand * significand) << (shift % 32);
        digits[shift / 32] += square & 0xFFFFFFFFul, digits[shift / 32 + 1] += square >> 32;
        if ((index & 0x3FFFFFFFu) == 0x3FFFFFFFu)
            for (uint digit = 0; digit + 1 < 19; ++digit)
                digits[digit + 1] += digits[digit] >> 32, digits[digit] &= 0xFFFFFFFFul;
    }
    for (uint digit = 0; digit + 1 < 19; ++digit)
        digits[digit + 1] += digits[digit] >> 32, digits[digit] &= 0xFFFFFFFFul;
    if (saw_nan) return as_type<float>(0x7FC00000u);
    if (saw_infinity) return as_type<float>(0x7F800000u);
    int top = 19;
    while (top && !digits[top - 1]) --top;
    if (!top) return 0;
    int top_bit = 32 * (top - 1);
    for (ulong rest = digits[top - 1] >> 1; rest; rest >>= 1) ++top_bit;
    if (top_bit - 266 >= 128) return as_type<float>(0x7F800000u);
    // The last kept bit sits 23 below the leading one, or at F32's subnormal step 2^-149.
    int const last_exponent = max(top_bit - 266 - 23, -149), last_bit = last_exponent + 266;
    uint rounded = 0;
    for (int bit = top_bit; bit >= last_bit; --bit) rounded = rounded << 1 | uint(digits[bit / 32] >> (bit % 32) & 1);
    int const guard_bit = last_bit - 1;
    ulong const guard = digits[guard_bit / 32] >> (guard_bit % 32) & 1;
    ulong sticky = digits[guard_bit / 32] & ((1ul << (guard_bit % 32)) - 1);
    for (int digit = 0; digit < guard_bit / 32; ++digit) sticky |= digits[digit];
    rounded += uint(guard & ulong(sticky != 0 || (rounded & 1)));
    uint const result = (uint(last_exponent + 149) << 23) + rounded;
    return as_type<float>(min(result, 0x7F800000u));
}

/** A BF16 row's F32 squared norm in lane zero: the @c simd_sum of the lanes' shares, as
 *  @c nk_dots_sumsq_lane_bf16_metal_ gives them, or the row's fixed-point sum when that sum nears
 *  either end of F32's range; other lanes get the @c simd_sum. Callers publish lane zero's as is,
 *  as another float sum may flush a subnormal. */
float nk_dots_sumsq_recomputed_bf16_metal_(ulong row_address, uint depth, uint lane, device uchar const *scales,
                                           float tensor_scale) {
    float const norm = simd_sum(nk_dots_sumsq_lane_bf16_metal_(row_address, depth, lane, scales, tensor_scale));
    // Only lane zero's norm is stored, so the others skip the thread-private digit scan
    return lane != 0 || nk_dots_sumsq_in_range_bf16_metal_(norm, depth)
               ? norm
               : nk_dots_sumsq_fixed_bf16_metal_(row_address, depth);
}

/** The launch record of a pack, laid out as the C launcher's record of the same name. It opens
 *  with the GPU addresses of B, the packed buffer, B's block scales and its tensor scale, the last
 *  two 0 when absent, as for every format without them. */
struct nk_dots_pack_arguments_metal_t {
    ulong b, b_packed, scales, tensor_scale;
    ulong b_stride, depth_bytes, row_bytes;
    uint column_count, depth, depth_padded_values, columns_begin, columns_end;
    ulong scales_stride;
    uint tensor_present;
};

/** The 64-byte header every packed buffer opens with, laid out as the C header of the same name. */
struct nk_dots_packed_buffer_header_t {
    uint column_count, depth_dimensions, depth_padded_values, scales_stride;
    float tensor_scale;
    uint norms_offset, reserved[10];
};

static_assert(sizeof(nk_dots_pack_arguments_metal_t) == 96, "mirrors the C record in dots/metal.h");
static_assert(sizeof(nk_dots_packed_buffer_header_t) == 64, "mirrors the C header in dots/serial.h");

/** The tensor scale at GPU address @p address, or 1 when absent. */
inline float nk_dots_tensor_scale_metal_(uint present, ulong address) {
    return present ? *(device float const *)address : 1;
}

/** Writes the header of a packed buffer whose columns carry @p stride bytes of scales each. */
inline void nk_dots_pack_header_metal_(constant nk_dots_pack_arguments_metal_t &arguments, uint stride,
                                       float tensor_scale) {
    device nk_dots_packed_buffer_header_t *header = (device nk_dots_packed_buffer_header_t *)arguments.b_packed;
    header->column_count = arguments.column_count;
    header->depth_dimensions = arguments.depth;
    header->depth_padded_values = arguments.depth_padded_values;
    header->scales_stride = stride;
    header->tensor_scale = tensor_scale;
    header->norms_offset = (uint)(sizeof(nk_dots_packed_buffer_header_t) +
                                  arguments.column_count * (arguments.row_bytes + stride));
    for (uint reserved = 0; reserved != 10; ++reserved) header->reserved[reserved] = 0;
}

/** Packs column @p column of B: the row zero-padded to its padded depth, its block scales of
 *  @p block_dimensions values each padded to the stride, none for the unscaled formats that pass
 *  0, and its 32-bit squared @p norm among the norms after every row, column 0 also writing the
 *  header. B's stride need not be value-aligned, so values move as bytes. */
void nk_dots_pack_column_metal_(constant nk_dots_pack_arguments_metal_t &arguments, uint column, uint lane,
                                uint block_dimensions, float tensor_scale, uint norm) {
    uint const blocks = block_dimensions ? arguments.depth / block_dimensions : 0;
    uint const stride = nk::round_up_to_multiple(blocks, 16u);
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *scales = (device uchar const *)arguments.scales;
    device uchar *b_packed = (device uchar *)arguments.b_packed;
    if (column == 0 && lane == 0) nk_dots_pack_header_metal_(arguments, stride, tensor_scale);
    if (column >= arguments.columns_end) return;
    device uchar *rows = b_packed + sizeof(nk_dots_packed_buffer_header_t);
    device uchar const *source = b + column * arguments.b_stride;
    device uchar *destination = rows + column * arguments.row_bytes;
    for (ulong byte = lane; byte < arguments.row_bytes; byte += 32)
        destination[byte] = byte < arguments.depth_bytes ? source[byte] : 0;
    device uchar *packed_scales = rows + arguments.column_count * arguments.row_bytes;
    for (uint byte = lane; byte < stride; byte += 32)
        packed_scales[column * stride + byte] = byte < blocks ? scales[column * arguments.scales_stride + byte] : 0;
    device uint *norms = (device uint *)(packed_scales + arguments.column_count * stride);
    if (lane == 0) norms[column] = norm;
}

/*  A column's packed norm from each lane's share, as @c nk_dots_pack_merge_f32_cuda_ merges CUDA's:
 *  F32 and U32 shares sum across the simdgroup, and block-scaled and BF16 norms come whole. */

inline uint nk_dots_pack_merge_f32_metal_(float share) { return as_type<uint>(simd_sum(share)); }
inline uint nk_dots_pack_merge_u32_metal_(uint share) { return simd_sum(share); }
inline uint nk_dots_pack_merge_whole_metal_(float norm) { return as_type<uint>(norm); }

/**
 *  @brief Stamps the pack kernel of @p input_type_name on the Metal capability @p isa_suffix, as
 *      @c nk_define_dots_pack_entries_cuda_ stamps CUDA's.
 *  @param[in] merge_fn The column's norm from its lanes' shares.
 *  @param[in] compute_norm_fn A lane's share of a column's squared norm, from the row's GPU
 *      address, its depth, the lane, its block scales and the tensor scale.
 *  @param[in] block_dimensions Values per block scale, or 0 for the unscaled formats.
 *
 *  Each simdgroup packs one column.
 */
#define nk_define_dots_pack_rows_metal_(input_type_name, isa_suffix, merge_fn, compute_norm_fn, block_dimensions)      \
    kernel void nk_dots_pack_##input_type_name##_##isa_suffix##_kernel_(                                               \
        constant nk_dots_pack_arguments_metal_t &arguments [[buffer(0)]], uint group [[threadgroup_position_in_grid]], \
        uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],             \
        uint lane [[thread_index_in_simdgroup]]) {                                                                     \
        uint const column = arguments.columns_begin + group * simdgroups + simdgroup;                                  \
        float const tensor_scale = nk_dots_tensor_scale_metal_(arguments.tensor_present, arguments.tensor_scale);      \
        device uchar const *scales = (device uchar const *)arguments.scales + column * arguments.scales_stride;        \
        uint const norm = column < arguments.columns_end                                                               \
                              ? merge_fn(compute_norm_fn(arguments.b + column * arguments.b_stride, arguments.depth,   \
                                                         lane, scales, tensor_scale))                                  \
                              : 0;                                                                                     \
        nk_dots_pack_column_metal_(arguments, column, lane, block_dimensions, tensor_scale, norm);                     \
    }

/** Moves column @p column of a B stored as depth rows of 16-bit columns into its zero-padded packed
 *  row, whose GPU address it returns, or 0 past the window, column 0 also writing the header.
 *  Neither B nor its stride need be value-aligned, so values move as bytes, and the barrier
 *  publishes the row to the whole simdgroup. */
inline ulong nk_dots_pack_transposed_b16_metal_(constant nk_dots_pack_arguments_metal_t &arguments, uint column,
                                                uint lane) {
    if (column == 0 && lane == 0) nk_dots_pack_header_metal_(arguments, 0, 1);
    if (column >= arguments.columns_end) return 0;
    device uchar const *b = (device uchar const *)arguments.b;
    ulong const row_address = arguments.b_packed + sizeof(nk_dots_packed_buffer_header_t) +
                              column * arguments.row_bytes;
    device uchar *destination = (device uchar *)row_address;
    for (ulong byte = lane; byte < arguments.row_bytes; byte += 32)
        destination[byte] = byte < arguments.depth_bytes
                                ? b[byte / 2 * arguments.b_stride + 2 * ulong(column) + byte % 2]
                                : 0;
    simdgroup_barrier(mem_flags::mem_device);
    return row_address;
}

/** Stores the @p norm of column @p column after the packed rows of an unscaled 16-bit pack. */
inline void nk_dots_pack_transposed_norm_metal_(constant nk_dots_pack_arguments_metal_t &arguments, uint column,
                                                uint norm) {
    device uint *norms = (device uint *)(arguments.b_packed + sizeof(nk_dots_packed_buffer_header_t) +
                                         arguments.column_count * arguments.row_bytes);
    norms[column] = norm;
}

/** Side of the output tile a threadgroup owns, depth of one staged slab, and threads per group. */
constant uint nk_dots_tile_metal_k = 64, nk_dots_slab_metal_k = 16, nk_dots_threads_metal_k = 256;

/** The launch record of every capability's tile, A and B strides in bytes and C's in results. It
 *  opens with the GPU addresses of A, B, C, both sides' block scales and both tensor scales, the
 *  scales 0 when absent, as for every format without them, and a tensor scale 0 when absent, as
 *  its presence flag then says. */
struct nk_dots_tile_arguments_metal_t {
    ulong a, b, c, a_scales, b_scales, a_tensor_scale, b_tensor_scale;
    ulong a_stride, b_stride, c_stride;
    uint rows_begin, rows_end, column_count, depth;

    /** Nonzero keeps only cells on and above the diagonal, the symmetric kernels' output. */
    uint upper_triangle;
    ulong a_scales_stride, b_scales_stride;
    uint a_tensor_present, b_tensor_present;

    /** The caller's workspace of two slots per spreading block, or 0 when every tile runs whole. */
    ulong slots;
    uint column_tiles;

    /** Rows and columns of an output tile, and the row tiles of a group, which the threadgroups
     *  walk down before moving right, as on CUDA: 1 for row-major order. */
    uint tile_rows, tile_columns, group_rows;
    uint tiles, whole_tiles, spread_blocks, depth_slabs;

    /** How a metric's join reads the norms its slots hold, as @c nk_dots_norm_t says. */
    uint norm;
};

static_assert(sizeof(nk_dots_tile_arguments_metal_t) == 176, "mirrors the C record in dots/metal.h");

/** The squared norms a metric's slots hold: F32 sums, BF16's F32 sums rescanned near F32's range,
 *  or wrapping sums of signed or unsigned codes. */
enum nk_dots_norm_t { nk_dots_norm_f32_k, nk_dots_norm_bf16_k, nk_dots_norm_i32_k, nk_dots_norm_u32_k };

/** A threadgroup's piece of one output tile, as @c nk_dots_piece_t is on CUDA: the tile's first
 *  row and column, the slabs the piece takes, and the slab its walk starts from. */
struct nk_dots_piece_metal_t {
    uint first_row, first_column, first_slab, end_slab, turn_slab;
};

/** What a tile's main loop hands its store, as @c nk_dots_tile_position_t is on CUDA: the tile's
 *  first row and column, the bits of the running squared norms of its rows and columns, of which a
 *  thread keeps one line's and zeroes the other, the factor that turns the accumulators into the
 *  products, and the factor that turns the running norms into theirs. */
struct nk_dots_tile_position_t {
    uint first_row, first_column, row_norm, column_norm;
    float output_scale, norm_scale;
};

/** The first row and column of tile @p index of the tiles inside the launch's band, as
 *  @c nk_dots_band_tile_simt_ finds them: down groups of @c group_rows row tiles, then right, or
 *  for a Gram matrix of square tiles row by row, each holding one fewer than the row above it. */
void nk_dots_band_tile_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint index,
                              thread nk_dots_piece_metal_t &piece) {
    uint const tile_rows = arguments.tile_rows, tile_columns = arguments.tile_columns;
    uint const rows_begin = arguments.rows_begin, column_tiles = arguments.column_tiles;
    if (!arguments.upper_triangle) {
        uint const group_rows = arguments.group_rows, group_tiles = group_rows * column_tiles;
        uint const row_tiles = nk::divide_round_up(arguments.rows_end - rows_begin, tile_rows);
        uint const group_first = index / group_tiles * group_rows, within = index % group_tiles;
        uint const rows = min(row_tiles - group_first, group_rows);
        piece.first_row = rows_begin + (group_first + within % rows) * tile_rows;
        piece.first_column = within / rows * tile_columns;
        return;
    }
    ulong const below = rows_begin / tile_rows, width = column_tiles - below;
    // Row r starts at r · width − r · (r − 1) / 2, so the root estimates it and steps settle it.
    ulong const doubled = 2 * width + 1;
    float const root = sqrt(float(doubled * doubled - 8 * ulong(index)));
    ulong row_tile = root < float(doubled) ? ulong((float(doubled) - root) * 0.5f) : 0;
    while (row_tile && row_tile * width - row_tile * (row_tile - 1) / 2 > index) --row_tile;
    while ((row_tile + 1) * width - (row_tile + 1) * row_tile / 2 <= index) ++row_tile;
    ulong const row_start = row_tile * width - (row_tile ? row_tile * (row_tile - 1) / 2 : 0);
    piece.first_row = rows_begin + uint(row_tile) * tile_rows;
    piece.first_column = uint(below + row_tile + index - row_start) * tile_columns;
}

/** The spread piece over slabs @p first to @p end of the line, inside spread tile @p tile , as
 *  @c nk_dots_spread_piece_simt_ cuts it. A piece turns at its first slab a whole number of shares
 *  into the tile and wraps to its own start, so the pieces of the tiles sharing a row or column
 *  read each slab together. */
void nk_dots_spread_piece_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint tile, ulong first, ulong end,
                                 thread nk_dots_piece_metal_t &piece) {
    ulong const spread_blocks = arguments.spread_blocks, depth_slabs = arguments.depth_slabs;
    ulong const spread_slabs = ulong(arguments.tiles - arguments.whole_tiles) * depth_slabs;
    ulong const tile_first = tile * depth_slabs, share = spread_slabs / spread_blocks;
    ulong const first_slab = first - tile_first, end_slab = end - tile_first;
    ulong const rounded = nk::round_up_to_multiple(first_slab, share);
    piece.first_slab = uint(first_slab), piece.end_slab = uint(end_slab);
    piece.turn_slab = uint(rounded < end_slab ? rounded : first_slab);
    nk_dots_band_tile_metal_(arguments, arguments.whole_tiles + tile, piece);
}

/** The piece threadgroup @p block of @p blocks takes at its step @p step , or false past its last,
 *  as @c nk_dots_piece_simt_ orders them. Past the whole tiles, a grid stride apart, the rest lie
 *  on one line of slabs, cut into a share per spreading block, which reaches into at most two
 *  tiles: the later piece first, then the whole tiles, then the piece ending a tile. */
bool nk_dots_piece_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint block, uint blocks, uint step,
                          thread nk_dots_piece_metal_t &piece) {
    ulong const depth_slabs = arguments.depth_slabs, spread_blocks = arguments.spread_blocks;
    ulong const spread_slabs = ulong(arguments.tiles - arguments.whole_tiles) * depth_slabs;
    ulong const low = block < spread_blocks ? block * spread_slabs / spread_blocks : 0;
    ulong const high = block < spread_blocks ? (block + 1) * spread_slabs / spread_blocks : 0;
    uint const last_tile = high > low ? uint((high - 1) / depth_slabs) : 0;
    ulong const last_first = last_tile * depth_slabs;
    bool const head = high > low && high - last_first != depth_slabs;
    if (head && step == 0) {
        nk_dots_spread_piece_metal_(arguments, last_tile, low > last_first ? low : last_first, high, piece);
        return true;
    }
    uint const index = step - head;
    ulong const whole_tile = block + ulong(index) * blocks;
    if (whole_tile < arguments.whole_tiles) {
        piece.first_slab = 0, piece.end_slab = uint(depth_slabs), piece.turn_slab = 0;
        nk_dots_band_tile_metal_(arguments, uint(whole_tile), piece);
        return true;
    }
    if (low >= high || (head && low >= last_first) || index != arguments.whole_tiles / blocks) return false;
    uint const tile = last_tile - head;
    ulong const tile_first = tile * depth_slabs;
    nk_dots_spread_piece_metal_(arguments, tile, low > tile_first ? low : tile_first, tile_first + depth_slabs, piece);
    return true;
}

/** The slab @p piece walks at its @p walked slab from its start: from its turn to its end, then
 *  from its start to its turn, as the two runs of @c nk_dots_spread_piece_simt_ take them. */
inline uint nk_dots_piece_slab_metal_(thread nk_dots_piece_metal_t const &piece, uint walked) {
    uint const slab = piece.turn_slab + walked - piece.first_slab;
    return slab < piece.end_slab ? slab : slab - (piece.end_slab - piece.first_slab);
}

/** The bytes of a slot for a cut piece of a tile of @p tile_rows by @p tile_columns , as
 *  @c nk_dots_slot_bytes_simt_ counts them: its partial sums of @p partial_bytes each, in rows of
 *  the tile, then its partial norms of the rows and of the columns, 32 bits each. */
constexpr uint nk_dots_slot_bytes_metal_(uint tile_rows, uint tile_columns, uint partial_bytes) {
    return tile_rows * tile_columns * partial_bytes + (tile_rows + tile_columns) * 4;
}

/** The slot threadgroup @p block leaves its cut @p piece in, its second for the piece ending the
 *  tile, in slots of @p slot_bytes , or null for a whole tile, which stores into C, picked as
 *  @c nk_dots_piece_slot_simt_ picks it on CUDA. */
inline device uchar *nk_dots_piece_slot_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                               thread nk_dots_piece_metal_t const &piece, uint block, uint slot_bytes) {
    if (!arguments.spread_blocks) return nullptr;
    bool const ends = piece.end_slab == arguments.depth_slabs;
    if (ends && !piece.first_slab) return nullptr;
    return (device uchar *)arguments.slots + ulong(2 * block + ends) * slot_bytes;
}

/** What a tile stores, as @c nk_dots_metric_t says on CUDA: dots, or angular or Euclidean
 *  distances. */
enum nk_dots_metric_t { nk_dots_metric_dot_k, nk_dots_metric_angular_k, nk_dots_metric_euclidean_k };

/** Out of line: inlined into a tile's epilogue, they cut the whole kernel's occupancy. */
__attribute__((noinline)) float nk_f32_angular_subnormal_metal_(float dot, float a_norm, float b_norm);
__attribute__((noinline)) float nk_f32_euclidean_subnormal_metal_(float dot, float a_norm, float b_norm);
float nk_angular_rescaled_bf16_metal_(ulong a, ulong b, uint depth);
float nk_euclidean_rescaled_bf16_metal_(ulong a, ulong b, uint depth);

/** Whether a dot or either norm is subnormal, which the plain formulas would flush. */
inline bool nk_f32_any_subnormal_metal_(uint dot_bits, uint a_bits, uint b_bits) {
    return ((dot_bits & 0x7f800000) == 0 && (dot_bits & 0x7fffff)) ||
           ((a_bits & 0x7f800000) == 0 && (a_bits & 0x7fffff)) || ((b_bits & 0x7f800000) == 0 && (b_bits & 0x7fffff));
}

/** An angular distance from its dot and squared norms, as @c nk_f32_angular_simt_: a NaN dot
 *  gives NaN, two zero norms 0, and one zero norm or a zero dot 1. Bit tests stand in for the
 *  comparisons fast math drops. */
float nk_f32_angular_metal_(float dot, float a_norm, float b_norm) {
    uint const dot_bits = as_type<uint>(dot), a_bits = as_type<uint>(a_norm), b_bits = as_type<uint>(b_norm);
    if ((dot_bits & 0x7fffffff) > 0x7f800000) return dot;
    bool const a_zero = (a_bits & 0x7fffffff) == 0, b_zero = (b_bits & 0x7fffffff) == 0;
    if (a_zero && b_zero) return 0.0f;
    if (a_zero || b_zero || (dot_bits & 0x7fffffff) == 0) return 1.0f;
    if (nk_f32_any_subnormal_metal_(dot_bits, a_bits, b_bits))
        return nk_f32_angular_subnormal_metal_(dot, a_norm, b_norm);
    float const distance = 1.0f - dot * rsqrt(a_norm) * rsqrt(b_norm);
    return distance < 0 ? 0.0f : distance;
}

/** A Euclidean distance from its dot and squared norms, as @c nk_f32_euclidean_simt_: a NaN dot
 *  or squared distance gives NaN. */
float nk_f32_euclidean_metal_(float dot, float a_norm, float b_norm) {
    uint const dot_bits = as_type<uint>(dot), a_bits = as_type<uint>(a_norm), b_bits = as_type<uint>(b_norm);
    if ((dot_bits & 0x7fffffff) > 0x7f800000) return dot;
    if (nk_f32_any_subnormal_metal_(dot_bits, a_bits, b_bits))
        return nk_f32_euclidean_subnormal_metal_(dot, a_norm, b_norm);
    float const squared = a_norm + b_norm - 2.0f * dot;
    return squared < 0 ? 0.0f : sqrt(squared);
}

/** A distance from an exact integer dot and squared norms, as @c nk_dots_integer_metric_simt_ in
 *  <tt>dots/simt.cuh</tt>: ab − d² and a + b − 2d stay exact in 64 bits, so equal rows are exactly 0 apart
 *  and only the correctly rounded F32 tail rounds. */
float nk_dots_integer_metric_metal_(nk_dots_metric_t metric, long dot, uint a_norm, uint b_norm) {
    if (metric == nk_dots_metric_euclidean_k) {
        long const distance_squared = long(a_norm) + long(b_norm) - 2 * dot;
        return distance_squared > 0 ? precise::sqrt(float(distance_squared)) : 0.0f;
    }
    ulong const product = ulong(a_norm) * b_norm;
    if (product == 0) return (a_norm | b_norm) != 0 ? 1.0f : 0.0f;
    float const root = precise::sqrt(float(product));
    if (dot <= 0) return 1.0f - precise::divide(float(dot), root);
    ulong const dot_squared = ulong(dot) * ulong(dot);
    return precise::divide(float(product - dot_squared), float(product) + float(dot) * root);
}

/** Where an output cell sits: off the diagonal, or on the diagonal of a Gram matrix. */
enum nk_dots_cell_metal_t { nk_dots_cell_off_diagonal_metal_k, nk_dots_cell_diagonal_metal_k };

/** Where cell @p row, @p column of C sits, the diagonal counting only for a Gram matrix. */
inline nk_dots_cell_metal_t nk_dots_cell_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint row,
                                                uint column) {
    return arguments.upper_triangle && row == column ? nk_dots_cell_diagonal_metal_k
                                                     : nk_dots_cell_off_diagonal_metal_k;
}

/** The 32 bits one output cell of F32 sums stores, as @c nk_dots_store_tile_f32_simt_ writes them:
 *  the dot itself, or its distance with 0 on the diagonal of a Gram matrix. */
uint nk_dots_output_f32_metal_(nk_dots_metric_t metric, nk_dots_cell_metal_t cell, float dot, float a_norm,
                               float b_norm) {
    if (metric == nk_dots_metric_dot_k) return as_type<uint>(dot);
    if (cell == nk_dots_cell_diagonal_metal_k) return 0;
    return as_type<uint>(metric == nk_dots_metric_angular_k ? nk_f32_angular_metal_(dot, a_norm, b_norm)
                                                            : nk_f32_euclidean_metal_(dot, a_norm, b_norm));
}

/** The 32 bits one output cell of integer sums stores, as @c nk_dots_store_tile_integer_simt_
 *  writes them, from the @p dot its signedness widened to 64 bits. */
uint nk_dots_output_integer_metal_(nk_dots_metric_t metric, nk_dots_cell_metal_t cell, long dot, uint a_norm,
                                   uint b_norm) {
    if (metric == nk_dots_metric_dot_k) return uint(dot);
    if (cell == nk_dots_cell_diagonal_metal_k) return 0;
    return as_type<uint>(nk_dots_integer_metric_metal_(metric, dot, a_norm, b_norm));
}

/** Threadgroup memory of a @c metal tile, as @c nk_dots_tile_f16_cuda_ declares its own: a slab of
 *  A and one of B as 32-bit values, one extra column breaking the 64-word stride that would put a
 *  slab's stores on one bank, and the tile's row and column norms. */
struct nk_dots_shared_metal_t {
    uint a_slab[nk_dots_slab_metal_k][nk_dots_tile_metal_k + 1];
    uint b_slab[nk_dots_slab_metal_k][nk_dots_tile_metal_k + 1];
    uint norms[2][nk_dots_tile_metal_k];
};

/** The F32 squared @p norm of a tile's BF16 line @p line of operand @p operand, a row of A for 0
 *  and a Gram matrix's column of B for 1, rescanned in fixed point when it nears F32's range. The
 *  threads past them sum no line and keep @p norm. */
float nk_dots_line_norm_bf16_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                    uint first_column, uint operand, uint line, float norm) {
    bool const summed = operand == 0 || (operand == 1 && arguments.upper_triangle);
    if (!summed || nk_dots_sumsq_in_range_bf16_metal_(norm, arguments.depth)) return norm;
    uint const index = (operand ? first_column : first_row) + line;
    if (index >= (operand ? arguments.column_count : arguments.rows_end)) return norm;
    return nk_dots_sumsq_fixed_bf16_metal_(
        operand ? arguments.b + index * arguments.b_stride : arguments.a + index * arguments.a_stride, arguments.depth);
}

/** Publishes the tile's row norms and its column norms as 32-bit words, as
 *  @c nk_dots_publish_norms_b32_simt_ does: a Gram matrix sums its columns' own, and a packed B's
 *  come from its pack, after the rows of codes. */
void nk_dots_publish_norms_b32_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                      threadgroup nk_dots_shared_metal_t &shared, uint first_column, uint thread_index,
                                      uint norm) {
    constexpr uint side = nk_dots_tile_metal_k;
    device uint const *packed_norms = (device uint const *)((device uchar const *)arguments.b +
                                                            arguments.column_count * arguments.b_stride);
    uint const norm_line = thread_index % side, column = first_column + norm_line;
    if (thread_index < side) shared.norms[0][norm_line] = norm;
    else if (thread_index < 2 * side)
        shared.norms[1][norm_line] = arguments.upper_triangle          ? norm
                                     : column < arguments.column_count ? packed_norms[column]
                                                                       : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Folds one staged slab of float values into a thread's 4 × 4 sums and, for distances, one staged
 *  line's squares into its norm in depth order, as @c nk_dots_update_slab_f32_cuda_ and
 *  @c nk_dots_update_norms_f32_cuda_ do. */
void nk_dots_update_slab_f32_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_metal_t &shared, uint thread_index,
                                    thread float (&sums)[4][4], thread float &norm) {
    constexpr uint side = nk_dots_tile_metal_k;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    if (metric != nk_dots_metric_dot_k &&
        (thread_index < side || (arguments.upper_triangle && thread_index < 2 * side)))
        for (uint offset = 0; offset != nk_dots_slab_metal_k; ++offset) {
            float const value = (thread_index < side ? a_slab : b_slab)[offset][thread_index % side];
            norm += value * value;
        }
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint offset = 0; offset != nk_dots_slab_metal_k; ++offset) {
        float a_values[4], b_values[4];
        for (uint step = 0; step != 4; ++step)
            a_values[step] = a_slab[offset][thread_row + 16 * step],
            b_values[step] = b_slab[offset][thread_column + 16 * step];
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                sums[row_step][column_step] += a_values[row_step] * b_values[column_step];
    }
}

/** Stores a thread's 4 × 4 float sums, or their distances from the published norms, as
 *  @c nk_dots_store_tile_f32_simt_ does. */
void nk_dots_store_tile_f32_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                   threadgroup nk_dots_shared_metal_t &shared, uint first_row, uint first_column,
                                   uint thread_index, thread float const (&sums)[4][4]) {
    threadgroup float (*norms)[nk_dots_tile_metal_k] = (threadgroup float (*)[nk_dots_tile_metal_k])shared.norms;
    device uint *c = (device uint *)arguments.c;
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint row_step = 0; row_step != 4; ++row_step) {
        uint const row = first_row + thread_row + 16 * row_step;
        if (row >= arguments.rows_end) continue;
        for (uint column_step = 0; column_step != 4; ++column_step) {
            uint const column = first_column + thread_column + 16 * column_step;
            if (column >= arguments.column_count || (arguments.upper_triangle && column < row)) continue;
            c[row * arguments.c_stride + column] = nk_dots_output_f32_metal_(
                metric, nk_dots_cell_metal_(arguments, row, column), sums[row_step][column_step],
                norms[0][row - first_row], norms[1][column - first_column]);
        }
    }
}

/** Recounts from their rows the cells of a BF16 tile's @p side × @p side outputs at @p first_row,
 *  @p first_column whose row or column norm leaves @c nk_dots_norms_in_range_bf16_metal_, after
 *  the tile's store wrote them, as @c nk_dots_recompute_tile_bf16_cuda_ does. Every thread of the
 *  @p threads must reach it, as each simdgroup decides for the threadgroup. */
void nk_dots_recompute_cells_bf16_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                         threadgroup float const *row_norms, threadgroup float const *column_norms,
                                         uint side, uint first_row, uint first_column, uint thread_index, uint lane,
                                         uint threads) {
    // Every simdgroup reads every norm, so all reach the same verdict with no barrier
    bool outside = false;
    for (uint line = lane; line < side; line += 32)
        outside = outside || !nk_dots_norms_in_range_bf16_metal_(row_norms[line], column_norms[line], arguments.depth);
    if (!simd_any(outside)) return;
    // The barrier orders the store's writes before any recount overwrites them
    threadgroup_barrier(mem_flags::mem_device);
    device uint *c = (device uint *)arguments.c;
    for (uint cell = thread_index; cell < side * side; cell += threads) {
        uint const tile_row = cell / side, tile_column = cell % side;
        uint const row = first_row + tile_row, column = first_column + tile_column;
        if (row >= arguments.rows_end || column >= arguments.column_count ||
            (arguments.upper_triangle && column <= row) ||
            nk_dots_norms_in_range_bf16_metal_(row_norms[tile_row], column_norms[tile_column], arguments.depth))
            continue;
        ulong const a_row = arguments.a + row * arguments.a_stride, b_row = arguments.b + column * arguments.b_stride;
        c[row * arguments.c_stride + column] = as_type<uint>(
            metric == nk_dots_metric_angular_k ? nk_angular_rescaled_bf16_metal_(a_row, b_row, arguments.depth)
                                               : nk_euclidean_rescaled_bf16_metal_(a_row, b_row, arguments.depth));
    }
}

/** Signed and unsigned products share the same low 32 bits. */
void nk_dots_update_slab_u32_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                    threadgroup nk_dots_shared_metal_t &shared, uint thread_index,
                                    thread uint (&sums)[4][4], thread uint &norm) {
    constexpr uint side = nk_dots_tile_metal_k;
    if (metric != nk_dots_metric_dot_k &&
        (thread_index < side || (arguments.upper_triangle && thread_index < 2 * side)))
        for (uint offset = 0; offset != nk_dots_slab_metal_k; ++offset) {
            uint const value = (thread_index < side ? shared.a_slab : shared.b_slab)[offset][thread_index % side];
            norm += value * value;
        }
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint offset = 0; offset != nk_dots_slab_metal_k; ++offset) {
        uint a_values[4], b_values[4];
        for (uint step = 0; step != 4; ++step)
            a_values[step] = shared.a_slab[offset][thread_row + 16 * step],
            b_values[step] = shared.b_slab[offset][thread_column + 16 * step];
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                sums[row_step][column_step] += a_values[row_step] * b_values[column_step];
    }
}

/** Stores a thread's 4 × 4 uint sums, or their distances from the published norms, as
 *  @c nk_dots_store_tile_integer_simt_ does. */
template <typename dot_type_>
void nk_dots_store_tile_integer_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                       threadgroup nk_dots_shared_metal_t &shared, uint first_row, uint first_column,
                                       uint thread_index, thread uint const (&sums)[4][4]) {
    device uint *c = (device uint *)arguments.c;
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint row_step = 0; row_step != 4; ++row_step) {
        uint const row = first_row + thread_row + 16 * row_step;
        if (row >= arguments.rows_end) continue;
        for (uint column_step = 0; column_step != 4; ++column_step) {
            uint const column = first_column + thread_column + 16 * column_step;
            if (column >= arguments.column_count || (arguments.upper_triangle && column < row)) continue;
            dot_type_ const dot = as_type<dot_type_>(sums[row_step][column_step]);
            c[row * arguments.c_stride + column] = nk_dots_output_integer_metal_(
                metric, nk_dots_cell_metal_(arguments, row, column), dot, shared.norms[0][row - first_row],
                shared.norms[1][column - first_column]);
        }
    }
}

/** Writes a thread's 4 × 4 sums of a cut piece into its @p slot , in rows of the tile, then the
 *  norm the thread sums, of a row for the first 64 threads and of a column for the next, for a join
 *  to add up, as @c nk_dots_tile_store_slot_ampere_ does. */
template <typename sum_type_, typename norm_type_>
void nk_dots_tile_store_slot_metal_(device uchar *slot, uint thread_index, thread sum_type_ const (&sums)[4][4],
                                    norm_type_ norm) {
    constexpr uint side = nk_dots_tile_metal_k;
    device uint *words = (device uint *)slot;
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step)
            words[(thread_row + 16 * row_step) * side + thread_column + 16 * column_step] = as_type<uint>(
                sums[row_step][column_step]);
    if (thread_index < 2 * side) words[side * side + thread_index] = as_type<uint>(norm);
}

/**
 *  @brief Stamps the @p metric entry of @p dtype on the Metal capability @p isa, as
 *      @c nk_define_dots_entries_simt_ makes CUDA's: one kernel serving both the packed and the
 *      symmetric calls, which declares its tile's threadgroup memory,
 *      @c nk_dots_shared_<dtype>_<isa>_t, and runs @p tile_fn once on its own tile when the launch
 *      cuts nothing, or else over every piece @c nk_dots_piece_metal_ hands its threadgroup, each
 *      after the previous one's last reads of that memory.
 *  @param[in] metric @c dot, @c angular or @c euclidean, naming both the entry and the epilogue.
 */
#define nk_define_dots_tile_metal_(metric, dtype, isa, tile_fn)                                                        \
    kernel void nk_##metric##s_##dtype##_##isa##_kernel_(                                                              \
        constant nk_dots_tile_arguments_metal_t &arguments [[buffer(0)]], uint group [[threadgroup_position_in_grid]], \
        uint groups [[threadgroups_per_grid]], uint thread_index [[thread_index_in_threadgroup]],                      \
        uint simdgroup [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                  \
        threadgroup nk_dots_shared_##dtype##_##isa##_t shared;                                                         \
        nk_dots_piece_metal_t piece;                                                                                   \
        bool const spread = arguments.spread_blocks;                                                                   \
        if (!spread) {                                                                                                 \
            piece.first_slab = 0, piece.end_slab = arguments.depth_slabs, piece.turn_slab = 0;                         \
            nk_dots_band_tile_metal_(arguments, group, piece);                                                         \
        }                                                                                                              \
        else if (!nk_dots_piece_metal_(arguments, group, groups, 0, piece)) return;                                    \
        for (uint step = 1;; ++step) {                                                                                 \
            tile_fn(nk_dots_metric_##metric##_k, arguments, shared, piece, group, thread_index, simdgroup, lane);      \
            if (!spread || !nk_dots_piece_metal_(arguments, group, groups, step, piece)) return;                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
    }

/*  Each dtype's @b [64,64] tile of C = A × Bᵀ, with B given row-major as @b [columns,depth], on the
 *  SIMT cores, beside the threadgroup memory its entries declare: each of 256 threads owns a 4 × 4
 *  grid of outputs strided by 16, so threadgroup reads broadcast along one axis and sweep the banks
 *  along the other. For distances the first 64 threads sum the squares of A's rows out of each
 *  staged slab, and for a Gram matrix the next 64 those of B's columns. */

using nk_dots_shared_i8_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an I8 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_i8_metal_(threadgroup nk_dots_shared_i8_metal_t &shared, nk_dots_metric_t metric,
                                     constant nk_dots_tile_arguments_metal_t &arguments,
                                     thread nk_dots_piece_metal_t const &piece, thread uint (&accumulators)[4][4],
                                     thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                     uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    uint norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            shared.a_slab[offset][line] = inside && row < arguments.rows_end
                                              ? uint(nk_i8_load_i32_metal_(a + row * arguments.a_stride, index))
                                              : 0;
            shared.b_slab[offset][line] = inside && column < arguments.column_count
                                              ? uint(nk_i8_load_i32_metal_(b + column * arguments.b_stride, index))
                                              : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_u32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? norm : 0, position.column_norm = row_line ? 0 : norm;
}

void nk_dots_tile_i8_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                            threadgroup nk_dots_shared_i8_metal_t &shared, thread nk_dots_piece_metal_t const &piece,
                            uint group, uint thread_index, uint simdgroup, uint lane) {
    uint accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_i8_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                    lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    uint norm = (thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, norm);
    nk_dots_store_tile_integer_metal_<nk::i8_t::dot_output_t>(metric, arguments, shared, first_row, first_column,
                                                              thread_index, accumulators);
}

using nk_dots_shared_u8_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of a U8 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_u8_metal_(threadgroup nk_dots_shared_u8_metal_t &shared, nk_dots_metric_t metric,
                                     constant nk_dots_tile_arguments_metal_t &arguments,
                                     thread nk_dots_piece_metal_t const &piece, thread uint (&accumulators)[4][4],
                                     thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                     uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    uint norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            shared.a_slab[offset][line] = inside && row < arguments.rows_end
                                              ? nk_u8_load_u32_metal_(a + row * arguments.a_stride, index)
                                              : 0;
            shared.b_slab[offset][line] = inside && column < arguments.column_count
                                              ? nk_u8_load_u32_metal_(b + column * arguments.b_stride, index)
                                              : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_u32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? norm : 0, position.column_norm = row_line ? 0 : norm;
}

void nk_dots_tile_u8_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                            threadgroup nk_dots_shared_u8_metal_t &shared, thread nk_dots_piece_metal_t const &piece,
                            uint group, uint thread_index, uint simdgroup, uint lane) {
    uint accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_u8_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                    lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    uint norm = (thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, norm);
    nk_dots_store_tile_integer_metal_<nk::u8_t::dot_output_t>(metric, arguments, shared, first_row, first_column,
                                                              thread_index, accumulators);
}

using nk_dots_shared_i4_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an I4 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_i4_metal_(threadgroup nk_dots_shared_i4_metal_t &shared, nk_dots_metric_t metric,
                                     constant nk_dots_tile_arguments_metal_t &arguments,
                                     thread nk_dots_piece_metal_t const &piece, thread uint (&accumulators)[4][4],
                                     thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                     uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    uint norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            shared.a_slab[offset][line] = inside && row < arguments.rows_end
                                              ? uint(nk_i4_load_i32_metal_(a + row * arguments.a_stride, index))
                                              : 0;
            shared.b_slab[offset][line] = inside && column < arguments.column_count
                                              ? uint(nk_i4_load_i32_metal_(b + column * arguments.b_stride, index))
                                              : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_u32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? norm : 0, position.column_norm = row_line ? 0 : norm;
}

void nk_dots_tile_i4_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                            threadgroup nk_dots_shared_i4_metal_t &shared, thread nk_dots_piece_metal_t const &piece,
                            uint group, uint thread_index, uint simdgroup, uint lane) {
    uint accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_i4_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                    lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    uint norm = (thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, norm);
    nk_dots_store_tile_integer_metal_<nk::i4x2_t::dot_output_t>(metric, arguments, shared, first_row, first_column,
                                                                thread_index, accumulators);
}

using nk_dots_shared_u4_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of a U4 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_u4_metal_(threadgroup nk_dots_shared_u4_metal_t &shared, nk_dots_metric_t metric,
                                     constant nk_dots_tile_arguments_metal_t &arguments,
                                     thread nk_dots_piece_metal_t const &piece, thread uint (&accumulators)[4][4],
                                     thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                     uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    uint norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            shared.a_slab[offset][line] = inside && row < arguments.rows_end
                                              ? nk_u4_load_u32_metal_(a + row * arguments.a_stride, index)
                                              : 0;
            shared.b_slab[offset][line] = inside && column < arguments.column_count
                                              ? nk_u4_load_u32_metal_(b + column * arguments.b_stride, index)
                                              : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_u32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? norm : 0, position.column_norm = row_line ? 0 : norm;
}

void nk_dots_tile_u4_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                            threadgroup nk_dots_shared_u4_metal_t &shared, thread nk_dots_piece_metal_t const &piece,
                            uint group, uint thread_index, uint simdgroup, uint lane) {
    uint accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_u4_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                    lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    uint norm = (thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm);
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, norm);
    nk_dots_store_tile_integer_metal_<nk::u4x2_t::dot_output_t>(metric, arguments, shared, first_row, first_column,
                                                                thread_index, accumulators);
}

using nk_dots_shared_f16_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an F16 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_f16_metal_(threadgroup nk_dots_shared_f16_metal_t &shared, nk_dots_metric_t metric,
                                      constant nk_dots_tile_arguments_metal_t &arguments,
                                      thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                      thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                      uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_f16_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_f16_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_f16_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                             threadgroup nk_dots_shared_f16_metal_t &shared, thread nk_dots_piece_metal_t const &piece,
                             uint group, uint thread_index, uint simdgroup, uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_f16_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                     lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

using nk_dots_shared_bf16_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of a BF16 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_bf16_metal_(threadgroup nk_dots_shared_bf16_metal_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_bf16_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_bf16_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_bf16_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_bf16_metal_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_bf16_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    constexpr uint side = nk_dots_tile_metal_k;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k) {
        norm = nk_dots_line_norm_bf16_metal_(arguments, first_row, first_column, thread_index / side,
                                             thread_index % side, norm);
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    }
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_bf16_metal_(metric, arguments, (threadgroup float const *)shared.norms[0],
                                            (threadgroup float const *)shared.norms[1], side, first_row, first_column,
                                            thread_index, lane, nk_dots_threads_metal_k);
}

using nk_dots_shared_e4m3_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an E4M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e4m3_metal_(threadgroup nk_dots_shared_e4m3_metal_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_e4m3_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_e4m3_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e4m3_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_e4m3_metal_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e4m3_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

using nk_dots_shared_e5m2_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an E5M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e5m2_metal_(threadgroup nk_dots_shared_e5m2_metal_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_e5m2_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_e5m2_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e5m2_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_e5m2_metal_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e5m2_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

using nk_dots_shared_e3m2_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an E3M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e3m2_metal_(threadgroup nk_dots_shared_e3m2_metal_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_e3m2_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_e3m2_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e3m2_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_e3m2_metal_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e3m2_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

using nk_dots_shared_e2m3_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an E2M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e2m3_metal_(threadgroup nk_dots_shared_e2m3_metal_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_e2m3_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_e2m3_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e2m3_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_e2m3_metal_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e2m3_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

using nk_dots_shared_e2m1_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an E2M1 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_e2m1_metal_(threadgroup nk_dots_shared_e2m1_metal_t &shared, nk_dots_metric_t metric,
                                       constant nk_dots_tile_arguments_metal_t &arguments,
                                       thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                       thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                       uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    float norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line;
            bool const inside = index < arguments.depth;
            a_slab[offset][line] = inside && row < arguments.rows_end
                                       ? nk_e2m1_load_f32_metal_(a + row * arguments.a_stride, index)
                                       : 0;
            b_slab[offset][line] = inside && column < arguments.column_count
                                       ? nk_e2m1_load_f32_metal_(b + column * arguments.b_stride, index)
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(metric, arguments, shared, thread_index, accumulators, norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(norm) : 0, position.column_norm = row_line ? 0 : as_type<uint>(norm);
}

void nk_dots_tile_e2m1_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                              threadgroup nk_dots_shared_e2m1_metal_t &shared,
                              thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                              uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_e2m1_metal_(shared, metric, arguments, piece, accumulators, position, thread_index, simdgroup,
                                      lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    float norm = as_type<float>(thread_index < nk_dots_tile_metal_k ? position.row_norm : position.column_norm) *
                 position.norm_scale;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 4))) {
        nk_dots_tile_store_slot_metal_(slot, thread_index, accumulators, norm);
        return;
    }
    if (metric != nk_dots_metric_dot_k)
        nk_dots_publish_norms_b32_metal_(arguments, shared, first_column, thread_index, as_type<uint>(norm));
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

#pragma region Gradients

/** The launch record of a gradients kernel, laid out as the C launcher's record of the same name.
 *  It opens with the GPU addresses of C's gradient, A and B's gradient, at any byte alignment. */
struct nk_dots_gradients_arguments_metal_t {
    ulong c_gradient, a, b_gradient;
    ulong c_gradient_stride, a_stride, b_gradient_stride;
    uint rows, columns, depth;
};

static_assert(sizeof(nk_dots_gradients_arguments_metal_t) == 64, "mirrors the C record in dots/metal.h");

/** The F32 bits of value @p index of the F32 row at GPU address @p row, at any alignment. */
inline uint nk_dots_gradients_load_metal_(ulong row, uint index) {
    ulong const address = row + 4 * ulong(index);
    if ((address & 3) == 0) return *(device uint const *)address;
    device uchar const *bytes = (device uchar const *)address;
    return as_type<uint>(uchar4(bytes[0], bytes[1], bytes[2], bytes[3]));
}

/** Stores the F32 @p bits at GPU address @p address, at any alignment. */
inline void nk_dots_gradients_store_metal_(ulong address, uint bits) {
    device uint *word = (device uint *)address;
    device uchar *bytes = (device uchar *)address;
    if ((address & 3) == 0) *word = bits;
    else
        for (uint byte = 0; byte != 4; ++byte) bytes[byte] = uchar(bits >> 8 * byte);
}

/** The 16-bit code @p index of the row at GPU address @p row, at any alignment. */
inline uint nk_dots_gradients_load_code_metal_(ulong row, uint index) {
    ulong const address = row + 2 * ulong(index);
    if ((address & 1) == 0) return *(device ushort const *)address;
    device uchar const *bytes = (device uchar const *)address;
    return uint(bytes[0]) | uint(bytes[1]) << 8;
}

/** A 16-bit code's F32 bits, kept as an integer so no load flushes a subnormal. */
template <typename value_type_>
uint nk_dots_gradients_widen_metal_(uint code);
template <>
inline uint nk_dots_gradients_widen_metal_<nk::f16_t>(uint code) {
    return nk_f16_to_f32_metal_(code);
}
template <>
inline uint nk_dots_gradients_widen_metal_<nk::bf16_t>(uint code) {
    return code << 16;
}

/** The bits of one output of B's gradient, summed again with an exponent of its own, so no product
 *  or partial sum leaves F32's range, and a finite sum saturates at F32's largest value. */
template <typename value_type_>
__attribute__((noinline)) uint nk_dots_gradients_recompute_metal_( //
    constant nk_dots_gradients_arguments_metal_t &arguments, uint column, uint depth_index) {
    nk_dot_wide_sum_t state = {float2(0), 0};
    for (uint row = 0; row != arguments.rows; ++row) {
        uint const c_bits = nk_dots_gradients_load_metal_(arguments.c_gradient + row * arguments.c_gradient_stride,
                                                          column);
        uint const a_bits = nk_dots_gradients_widen_metal_<value_type_>(
            nk_dots_gradients_load_code_metal_(arguments.a + row * arguments.a_stride, depth_index));
        int c_exponent, a_exponent;
        float const c_mantissa = nk_dots_float_mantissa_metal_(as_type<float>(c_bits), c_exponent);
        float const a_mantissa = nk_dots_float_mantissa_metal_(as_type<float>(a_bits), a_exponent);
        nk_dots_wide_add_metal_(&state, c_mantissa * a_mantissa, c_exponent + a_exponent);
    }
    uint const bits = nk_dots_wide_bits_metal_(state.sum, state.exponent);
    return (bits & 0x7FFFFFFFu) == 0x7F800000u && isfinite(state.sum.x) ? bits - 1 : bits;
}

/**
 *  @brief Sums one 64 × 64 tile of B's gradient, columns by depth, over every row in order.
 *  @param[in] value_type_ The dtype class of A's values.
 *
 *  Each thread owns a 4 × 4 grid of the tile and, in every slab, stages four values of C's gradient
 *  and four of A. Apple GPUs flush F32 subnormals, so an output with a subnormal among its factors
 *  sums again, as does one below 2⁻¹⁰⁰, where partial sums flushed at 2⁻¹²⁶ could pass its error
 *  bound, and one that left the range. A column of zeros alone needs no second look.
 */
template <typename value_type_>
void nk_dots_gradients_tile_metal_(constant nk_dots_gradients_arguments_metal_t &arguments,
                                   threadgroup uint (*c_slab)[nk_dots_tile_metal_k + 1],
                                   threadgroup uint (*a_slab)[nk_dots_tile_metal_k + 1], uint2 group,
                                   uint thread_index) {
    uint const first_column = group.x * nk_dots_tile_metal_k, first_depth = group.y * nk_dots_tile_metal_k;
    uint const columns = arguments.columns - first_column, depth = arguments.depth - first_depth;
    uint const slow = thread_index / nk_dots_slab_metal_k, fast = thread_index % nk_dots_slab_metal_k * 4;
    float4 sums[4] = {float4(0), float4(0), float4(0), float4(0)};
    // Doubled magnitudes less one, so zeros wrap past every other value
    uint4 c_smallest = uint4(0xFFFFFFFFu), a_smallest = uint4(0xFFFFFFFFu);
    for (uint slab = 0; slab != nk::divide_round_up(arguments.rows, nk_dots_slab_metal_k); ++slab) {
        uint const first_row = slab * nk_dots_slab_metal_k, rows = arguments.rows - first_row;
        if (slow < rows) {
            ulong const c_row = arguments.c_gradient + (first_row + slow) * arguments.c_gradient_stride;
            ulong const a_row = arguments.a + (first_row + slow) * arguments.a_stride;
            for (uint index = fast; index != fast + 4; ++index) {
                c_slab[slow][index] = index < columns ? nk_dots_gradients_load_metal_(c_row, first_column + index) : 0;
                a_slab[slow][index] = index < depth
                                          ? nk_dots_gradients_widen_metal_<value_type_>(
                                                nk_dots_gradients_load_code_metal_(a_row, first_depth + index))
                                          : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0; row != min(rows, nk_dots_slab_metal_k); ++row) {
            threadgroup uint const *c_values = c_slab[row] + slow * 4, *a_values = a_slab[row] + fast;
            uint4 const c_bits = uint4(c_values[0], c_values[1], c_values[2], c_values[3]);
            uint4 const a_bits = uint4(a_values[0], a_values[1], a_values[2], a_values[3]);
            c_smallest = min(c_smallest, (c_bits << 1) - 1), a_smallest = min(a_smallest, (a_bits << 1) - 1);
            for (uint column = 0; column != 4; ++column)
                sums[column] = fma(float4(as_type<float>(c_bits[column])), as_type<float4>(a_bits), sums[column]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint column = 0; column != 4 && slow * 4 + column < columns; ++column)
        for (uint index = 0; index != 4 && fast + index < depth; ++index) {
            uint bits = as_type<uint>(sums[column][index]);
            uint const magnitude = bits & 0x7FFFFFFFu, smallest = min(c_smallest[column], a_smallest[index]);
            bool const all_zeros = max(c_smallest[column], a_smallest[index]) == 0xFFFFFFFFu;
            bool const in_range = magnitude >= 0x0D800000u && magnitude < 0x7F800000u;
            if ((!in_range || smallest < 0x00FFFFFFu) && (!all_zeros || magnitude))
                bits = nk_dots_gradients_recompute_metal_<value_type_>(arguments, first_column + slow * 4 + column,
                                                                       first_depth + fast + index);
            ulong const address = arguments.b_gradient +
                                  (first_column + slow * 4 + column) * arguments.b_gradient_stride +
                                  4 * ulong(first_depth + fast + index);
            nk_dots_gradients_store_metal_(address, bits);
        }
}

kernel void nk_dots_packed_gradients_f16_metal_kernel_( //
    constant nk_dots_gradients_arguments_metal_t &arguments [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup uint c_slab[nk_dots_slab_metal_k][nk_dots_tile_metal_k + 1];
    threadgroup uint a_slab[nk_dots_slab_metal_k][nk_dots_tile_metal_k + 1];
    nk_dots_gradients_tile_metal_<nk::f16_t>(arguments, c_slab, a_slab, group, thread_index);
}

kernel void nk_dots_packed_gradients_bf16_metal_kernel_( //
    constant nk_dots_gradients_arguments_metal_t &arguments [[buffer(0)]], uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup uint c_slab[nk_dots_slab_metal_k][nk_dots_tile_metal_k + 1];
    threadgroup uint a_slab[nk_dots_slab_metal_k][nk_dots_tile_metal_k + 1];
    nk_dots_gradients_tile_metal_<nk::bf16_t>(arguments, c_slab, a_slab, group, thread_index);
}

#pragma endregion Gradients

#pragma region Kernels

nk_define_dots_pack_rows_metal_(i8, metal, nk_dots_pack_merge_u32_metal_, nk_dots_sumsq_lane_i8_metal_, 0)
nk_define_dots_pack_rows_metal_(u8, metal, nk_dots_pack_merge_u32_metal_, nk_dots_sumsq_lane_u8_metal_, 0)
nk_define_dots_pack_rows_metal_(i4, metal, nk_dots_pack_merge_u32_metal_, nk_dots_sumsq_lane_i4_metal_, 0)
nk_define_dots_pack_rows_metal_(u4, metal, nk_dots_pack_merge_u32_metal_, nk_dots_sumsq_lane_u4_metal_, 0)
nk_define_dots_pack_rows_metal_(f16, metal, nk_dots_pack_merge_f32_metal_, nk_dots_sumsq_lane_f16_metal_, 0)
nk_define_dots_pack_rows_metal_(bf16, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_recomputed_bf16_metal_, 0)
nk_define_dots_pack_rows_metal_(e4m3, metal, nk_dots_pack_merge_f32_metal_, nk_dots_sumsq_lane_e4m3_metal_, 0)
nk_define_dots_pack_rows_metal_(e5m2, metal, nk_dots_pack_merge_f32_metal_, nk_dots_sumsq_lane_e5m2_metal_, 0)
nk_define_dots_pack_rows_metal_(e3m2, metal, nk_dots_pack_merge_f32_metal_, nk_dots_sumsq_lane_e3m2_metal_, 0)
nk_define_dots_pack_rows_metal_(e2m3, metal, nk_dots_pack_merge_f32_metal_, nk_dots_sumsq_lane_e2m3_metal_, 0)
nk_define_dots_pack_rows_metal_(e2m1, metal, nk_dots_pack_merge_f32_metal_, nk_dots_sumsq_lane_e2m1_metal_, 0)

/*  Packs of B from its transpose, one simdgroup per column, into the bytes the kernels above write
 *  over B itself: each norm reads the packed row in the same lanes and order. */

kernel void nk_dots_pack_transposed_f16_metal_kernel_( //
    constant nk_dots_pack_arguments_metal_t &arguments [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint const column = arguments.columns_begin + group * simdgroups + simdgroup;
    ulong const row_address = nk_dots_pack_transposed_b16_metal_(arguments, column, lane);
    if (!row_address) return;
    uint const norm = nk_dots_pack_merge_f32_metal_(
        nk_dots_sumsq_lane_f16_metal_(row_address, arguments.depth, lane, (device uchar const *)0, 1));
    if (lane == 0) nk_dots_pack_transposed_norm_metal_(arguments, column, norm);
}

kernel void nk_dots_pack_transposed_bf16_metal_kernel_( //
    constant nk_dots_pack_arguments_metal_t &arguments [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint const column = arguments.columns_begin + group * simdgroups + simdgroup;
    ulong const row_address = nk_dots_pack_transposed_b16_metal_(arguments, column, lane);
    if (!row_address) return;
    uint const norm = nk_dots_pack_merge_whole_metal_(
        nk_dots_sumsq_recomputed_bf16_metal_(row_address, arguments.depth, lane, (device uchar const *)0, 1));
    if (lane == 0) nk_dots_pack_transposed_norm_metal_(arguments, column, norm);
}

nk_define_dots_tile_metal_(dot, i8, metal, nk_dots_tile_i8_metal_)
nk_define_dots_tile_metal_(dot, u8, metal, nk_dots_tile_u8_metal_)
nk_define_dots_tile_metal_(dot, i4, metal, nk_dots_tile_i4_metal_)
nk_define_dots_tile_metal_(dot, u4, metal, nk_dots_tile_u4_metal_)
nk_define_dots_tile_metal_(dot, f16, metal, nk_dots_tile_f16_metal_)
nk_define_dots_tile_metal_(dot, bf16, metal, nk_dots_tile_bf16_metal_)
nk_define_dots_tile_metal_(dot, e4m3, metal, nk_dots_tile_e4m3_metal_)
nk_define_dots_tile_metal_(dot, e5m2, metal, nk_dots_tile_e5m2_metal_)
nk_define_dots_tile_metal_(dot, e3m2, metal, nk_dots_tile_e3m2_metal_)
nk_define_dots_tile_metal_(dot, e2m3, metal, nk_dots_tile_e2m3_metal_)
nk_define_dots_tile_metal_(dot, e2m1, metal, nk_dots_tile_e2m1_metal_)

#pragma endregion Kernels

#pragma clang fp contract(off) reassociate(off)

/** The product of @p a and @p b as F32 bits, rounded once, subnormals included. */
uint nk_dots_product_bits_metal_(float a, float b) {
    int a_exponent, b_exponent;
    float const a_mantissa = nk_dots_float_mantissa_metal_(a, a_exponent);
    float const b_mantissa = nk_dots_float_mantissa_metal_(b, b_exponent);
    float const product = a_mantissa * b_mantissa;
    return nk_dots_wide_bits_metal_(float2(product, isfinite(product) ? fma(a_mantissa, b_mantissa, -product) : 0),
                                    a_exponent + b_exponent);
}

/** The product of two F32 tensor scales as a mantissa product and a power of two, as
 *  @c nk_dots_tensor_factor_t is on the CPUs and CUDA, so tiny or huge scales never round through
 *  a subnormal or overflow before the result does. */
struct nk_dots_tensor_factor_t {
    float mantissa;
    int exponent;
};

/** The factor of a format without tensor scales. */
constant nk_dots_tensor_factor_t nk_dots_tensor_factor_unit_metal_k = {1, 0};

nk_dots_tensor_factor_t nk_dots_tensor_factor_metal_(float first, float second) {
    int first_exponent, second_exponent;
    float const first_mantissa = nk_dots_float_mantissa_metal_(first, first_exponent);
    nk_dots_tensor_factor_t factor;
    factor.mantissa = first_mantissa * nk_dots_float_mantissa_metal_(second, second_exponent);
    factor.exponent = first_exponent + second_exponent;
    return factor;
}

/** Whether @p factor multiplies by exactly one, so sums pass it untouched. */
inline bool nk_dots_tensor_factor_unit_metal_(nk_dots_tensor_factor_t factor) {
    return factor.mantissa == 1 && factor.exponent == 0;
}

/** @p state times a tensor @p factor , rounded once, as @c nk_dots_wide_times_serial_ multiplies:
 *  the factor's power joins the state's before that rounding, so a sum past F32 that the factor
 *  brings back stays finite. */
float nk_dots_wide_times_metal_(nk_dot_wide_sum_t state, nk_dots_tensor_factor_t factor) {
#pragma clang fp contract(off) reassociate(off)
    int exponent;
    float const high = nk_dots_float_mantissa_metal_(state.sum.x, exponent);
    float const low = isfinite(high) && high != 0 ? ldexp(state.sum.y, -exponent) : 0.0f;
    float const product = high * factor.mantissa;
    float const error = isfinite(product) ? fma(high, factor.mantissa, -product) + low * factor.mantissa : 0.0f;
    float const rounded = error != 0 ? product + error : product;
    return as_type<float>(
        nk_dots_wide_bits_metal_(float2(rounded, error != 0 && isfinite(rounded) ? error - (rounded - product) : 0.0f),
                                 exponent + state.exponent + factor.exponent));
}

float nk_f32_angular_subnormal_metal_(float dot, float a_norm, float b_norm) {
    uint const a_bits = as_type<uint>(a_norm), b_bits = as_type<uint>(b_norm);
    int a_exponent, b_exponent, dot_exponent;
    float const a_mantissa = nk_dots_float_mantissa_metal_(a_norm, a_exponent);
    float const b_mantissa = nk_dots_float_mantissa_metal_(b_norm, b_exponent);
    float const a_inverse = (a_bits & 0x7f800000) == 0 ? ldexp(rsqrt(ldexp(a_mantissa, a_exponent + 24)), 12)
                                                       : rsqrt(a_norm);
    float const b_inverse = (b_bits & 0x7f800000) == 0 ? ldexp(rsqrt(ldexp(b_mantissa, b_exponent + 24)), 12)
                                                       : rsqrt(b_norm);
    nk_dot_wide_sum_t state;
    state.sum = float2(nk_dots_float_mantissa_metal_(dot, dot_exponent), 0);
    state.exponent = dot_exponent;
    float const normalized = nk_dots_wide_times_metal_(state, nk_dots_tensor_factor_metal_(a_inverse, b_inverse));
    float const distance = 1 - normalized;
    return distance < 0 ? 0.0f : distance;
}

float nk_f32_euclidean_subnormal_metal_(float dot, float a_norm, float b_norm) {
    int a_exponent, b_exponent;
    float const a_mantissa = nk_dots_float_mantissa_metal_(a_norm, a_exponent);
    float const b_mantissa = nk_dots_float_mantissa_metal_(b_norm, b_exponent);
    nk_dot_wide_sum_t state = {float2(0), 0};
    nk_dots_wide_add_metal_(&state, a_mantissa, a_exponent);
    nk_dots_wide_add_metal_(&state, b_mantissa, b_exponent);
    float const rounded_norms = as_type<float>(nk_dots_wide_bits_metal_(state.sum, state.exponent));
    float const doubled_dot = as_type<float>(nk_dots_product_bits_metal_(dot, 2));
    state = {float2(0), 0};
    float const rounded_mantissa = nk_dots_float_mantissa_metal_(rounded_norms, a_exponent);
    float const doubled_mantissa = nk_dots_float_mantissa_metal_(doubled_dot, b_exponent);
    nk_dots_wide_add_metal_(&state, rounded_mantissa, a_exponent);
    nk_dots_wide_add_metal_(&state, -doubled_mantissa, b_exponent);
    uint const squared_bits = nk_dots_wide_bits_metal_(state.sum, state.exponent);
    float const squared = as_type<float>(squared_bits);
    if ((squared_bits & 0x7fffffff) > 0x7f800000) return squared;
    if ((squared_bits & 0x80000000) || (squared_bits & 0x7fffffff) == 0) return 0;
    if ((squared_bits & 0x7f800000) != 0) return sqrt(squared);
    int exponent;
    float const mantissa = nk_dots_float_mantissa_metal_(squared, exponent);
    return ldexp(sqrt(ldexp(mantissa, exponent & 1)), exponent >> 1);
}

/** Angular distance between the @p depth BF16 values at GPU addresses @p a and @p b, as
 *  @c nk_angular_rescaled_bf16_cuda_ recounts it: each row divided by its largest value's power of
 *  two before the dot and norms, 0 for two zero rows, 1 for one, and NaN for a NaN or an infinity.
 *  Bit tests stand in for the comparisons fast math drops. */
__attribute__((noinline)) float nk_angular_rescaled_bf16_metal_(ulong a, ulong b, uint depth) {
    device uchar const *a_values = (device uchar const *)a, *b_values = (device uchar const *)b;
    uint a_largest = 0, b_largest = 0;
    bool infinite = false;
    for (uint i = 0; i != depth; ++i) {
        uint const a_bits = as_type<uint>(nk_bf16_load_f32_metal_(a_values, i)) & 0x7FFFFFFFu;
        uint const b_bits = as_type<uint>(nk_bf16_load_f32_metal_(b_values, i)) & 0x7FFFFFFFu;
        if (a_bits > 0x7F800000u || b_bits > 0x7F800000u) return as_type<float>(0x7FC00000u);
        infinite = infinite || a_bits == 0x7F800000u || b_bits == 0x7F800000u;
        a_largest = max(a_largest, a_bits), b_largest = max(b_largest, b_bits);
    }
    if (infinite) return as_type<float>(0x7FC00000u);
    if (a_largest == 0 && b_largest == 0) return 0;
    if (a_largest == 0 || b_largest == 0) return 1;
    uint a_unit = a_largest & 0x7F800000u, b_unit = b_largest & 0x7F800000u;
    // Clamped to normal powers of two, whose exact inverses come from the bits and stay normal
    a_unit = a_unit == 0 ? 0x00800000u : a_unit == 0x7F000000u ? 0x7E800000u : a_unit;
    b_unit = b_unit == 0 ? 0x00800000u : b_unit == 0x7F000000u ? 0x7E800000u : b_unit;
    float const a_inverse = as_type<float>(0x7F000000u - a_unit), b_inverse = as_type<float>(0x7F000000u - b_unit);
    float dot = 0, a_sumsq = 0, b_sumsq = 0;
    for (uint i = 0; i != depth; ++i) {
        float const a_scaled = nk_bf16_load_f32_metal_(a_values, i) * a_inverse;
        float const b_scaled = nk_bf16_load_f32_metal_(b_values, i) * b_inverse;
        dot = fma(a_scaled, b_scaled, dot);
        a_sumsq = fma(a_scaled, a_scaled, a_sumsq), b_sumsq = fma(b_scaled, b_scaled, b_sumsq);
    }
    if (dot == 0) return 1;
    float const angular = 1 - dot * rsqrt(a_sumsq) * rsqrt(b_sumsq);
    return angular < 0 ? 0.0f : angular;
}

/** Euclidean distance between the @p depth BF16 values at GPU addresses @p a and @p b, as
 *  @c nk_euclidean_rescaled_bf16_cuda_ recounts it: each difference and the residual its rounding
 *  drops divided by the largest difference's power of two, their squares and cross term added
 *  through Dot2, and +Inf only past the overflow midpoint by the sum's error bound. Bit tests stand
 *  in for the comparisons fast math drops. */
__attribute__((noinline)) float nk_euclidean_rescaled_bf16_metal_(ulong a, ulong b, uint depth) {
    device uchar const *a_values = (device uchar const *)a, *b_values = (device uchar const *)b;
    uint largest = 0;
    bool infinite = false;
    for (uint i = 0; i != depth; ++i) {
        float const difference = nk_bf16_load_f32_metal_(a_values, i) - nk_bf16_load_f32_metal_(b_values, i);
        uint const bits = as_type<uint>(difference) & 0x7FFFFFFFu;
        if (bits > 0x7F800000u) return as_type<float>(0x7FC00000u);
        // A difference of finite values past the range bounds the distance past it too
        if (bits == 0x7F800000u) infinite = true;
        else largest = max(largest, bits);
    }
    if (infinite) return as_type<float>(0x7F800000u);
    if (largest == 0) return 0;
    uint unit = largest & 0x7F800000u;
    // Clamped to normal powers of two, whose exact inverses come from the bits and stay normal
    unit = unit == 0 ? 0x00800000u : unit == 0x7F000000u ? 0x7E800000u : unit;
    float const scale = as_type<float>(unit), inverse = as_type<float>(0x7F000000u - unit);
    float sum = 0, compensation = 0;
    for (uint i = 0; i != depth; ++i) {
        float const a_value = nk_bf16_load_f32_metal_(a_values, i), b_value = nk_bf16_load_f32_metal_(b_values, i);
        // Fast2Sum, larger operand first, recovers the residual a rounded difference drops
        float const difference = a_value - b_value;
        float const residual = fabs(a_value) >= fabs(b_value) ? (a_value - difference) - b_value
                                                              : a_value - (difference + b_value);
        float const rescaled = difference * inverse, rescaled_residual = residual * inverse;
        float const multiplicands[3] = {rescaled, 2 * rescaled, rescaled_residual};
        float const multipliers[3] = {rescaled, rescaled_residual, rescaled_residual};
        for (uint term = 0; term != 3; ++term) {
            float const product = multiplicands[term] * multipliers[term];
            float const product_error = fma(multiplicands[term], multipliers[term], -product);
            float const running_sum = sum + product, recovered_product = running_sum - sum;
            compensation += (sum - (running_sum - recovered_product)) + (product - recovered_product) + product_error;
            sum = running_sum;
        }
        // Fast2Sum folds the compensation back, so its own rounding grows with n rather than n²
        float const renormalized = sum + compensation;
        compensation -= renormalized - sum, sum = renormalized;
    }
    float const distance = sqrt(sum) * scale;
    if (as_type<uint>(distance) < 0x7F000000u) return distance;
    // The sum strays at most 16n × 2^-48 of itself, so only an excess past twice that overflows
    float const grow = 0x1p127f * inverse, factor = grow * grow;
    float const excess = (sum - 0x1.fffffep1f * factor) + compensation;
    if (excess >= 0x1p-48f * factor + float(depth) * 0x1p-43f * sum) return as_type<float>(0x7F800000u);
    return as_type<uint>(distance) < 0x7F800000u ? distance : 0x1.fffffep127f;
}

/** The compensated F32 pair @p squares plus the square of @p value. */
inline float2 nk_dots_square_add_metal_(float2 squares, float value) {
    float const term = value * value, sum = squares.x + term, split = sum - squares.x;
    float const error = (squares.x - (sum - split)) + (term - split) + squares.y;
    return float2(sum + error, error - ((sum + error) - sum));
}

/** Adds a block's compensated @p squares times its scale, @p scale times 2 to the power of
 *  @p exponent, into @p state. */
inline void nk_dots_wide_squares_add_metal_(thread nk_dot_wide_sum_t *state, float2 squares, float scale,
                                            int exponent) {
    float const product = squares.x * scale;
    nk_dots_wide_add_metal_(state, product, exponent);
    if (isfinite(product)) nk_dots_wide_add_metal_(state, fma(squares.x, scale, -product), exponent);
    nk_dots_wide_add_metal_(state, squares.y * scale, exponent);
}

/** The norm in @p state times the square of the tensor scale @p tensor, rounded once. */
inline float nk_dots_wide_tensor_norm_metal_(nk_dot_wide_sum_t state, float tensor) {
    int exponent;
    float const mantissa = nk_dots_float_mantissa_metal_(tensor, exponent);
    for (uint step = 0; step != 2; ++step) {
        float const product = state.sum.x * mantissa;
        float const error = isfinite(product) ? fma(state.sum.x, mantissa, -product) + state.sum.y * mantissa : 0;
        float const rounded = product + error;
        state.sum = float2(rounded, error - (rounded - product));
    }
    state.exponent += 2 * exponent;
    return as_type<float>(nk_dots_wide_bits_metal_(state.sum, state.exponent));
}

/** The squared norm of the MX row of @p depth values at GPU address @p address with its block
 *  scales at @p scales , wide, so no scale takes it past F32's range. */
template <typename element_type_>
nk_dot_wide_sum_t nk_dots_exact_squares_ue8m0_metal_(ulong address, device uchar const *scales, uint depth) {
    constexpr uint block_dimensions = 32;
    device uchar const *row = (device uchar const *)address;
    nk_dot_wide_sum_t state = {float2(0), 0};
    for (uint block = 0; block != depth / block_dimensions; ++block) {
        float2 squares = float2(0);
        for (uint dimension = block * block_dimensions; dimension != (block + 1) * block_dimensions; ++dimension)
            squares = nk_dots_square_add_metal_(squares, element_type_::load(row, dimension));
        int exponent;
        float const scale = nk_dots_block_scale_ue8m0_metal_(scales[block], scales[block], exponent);
        nk_dots_wide_squares_add_metal_(&state, squares, scale, exponent);
    }
    return state;
}

/*  Each block-scaled dtype's squared norm of one row of @p depth values, with its block scales at
 *  @p scales and tensor scale @p tensor, as @c nk_dots_sumsq_mxfp4_cuda_ finds it: each block's
 *  squares sum in a compensated pair, scaled into one sum that rounds once. */

float nk_dots_sumsq_lane_mxfp8e4m3_metal_(ulong row_address, uint depth, uint, device uchar const *scales,
                                          float tensor) {
    return nk_dots_wide_tensor_norm_metal_(nk_dots_exact_squares_ue8m0_metal_<nk::e4m3_t>(row_address, scales, depth),
                                           tensor);
}

float nk_dots_sumsq_lane_mxfp8e5m2_metal_(ulong row_address, uint depth, uint, device uchar const *scales,
                                          float tensor) {
    return nk_dots_wide_tensor_norm_metal_(nk_dots_exact_squares_ue8m0_metal_<nk::e5m2_t>(row_address, scales, depth),
                                           tensor);
}

float nk_dots_sumsq_lane_mxfp6e2m3_metal_(ulong row_address, uint depth, uint, device uchar const *scales,
                                          float tensor) {
    return nk_dots_wide_tensor_norm_metal_(nk_dots_exact_squares_ue8m0_metal_<nk::e2m3_t>(row_address, scales, depth),
                                           tensor);
}

float nk_dots_sumsq_lane_mxfp6e3m2_metal_(ulong row_address, uint depth, uint, device uchar const *scales,
                                          float tensor) {
    return nk_dots_wide_tensor_norm_metal_(nk_dots_exact_squares_ue8m0_metal_<nk::e3m2_t>(row_address, scales, depth),
                                           tensor);
}

float nk_dots_sumsq_lane_mxfp4_metal_(ulong row_address, uint depth, uint, device uchar const *scales, float tensor) {
    return nk_dots_wide_tensor_norm_metal_(nk_dots_exact_squares_ue8m0_metal_<nk::e2m1x2_t>(row_address, scales, depth),
                                           tensor);
}

float nk_dots_sumsq_lane_nvfp4_metal_(ulong row_address, uint depth, uint, device uchar const *scales, float tensor) {
    device uchar const *row = (device uchar const *)row_address;
    constexpr uint block_dimensions = 16;
    nk_dot_wide_sum_t state = {float2(0), 0};
    for (uint block = 0; block != depth / block_dimensions; ++block) {
        float2 squares = float2(0);
        for (uint dimension = block * block_dimensions; dimension != (block + 1) * block_dimensions; ++dimension)
            squares = nk_dots_square_add_metal_(squares, nk_e2m1_load_f32_metal_(row, dimension));
        int const exponent = 0;
        float const scale = nk_dots_block_scale_ue4m3_metal_(scales[block], scales[block]);
        nk_dots_wide_squares_add_metal_(&state, squares, scale, exponent);
    }
    return nk_dots_wide_tensor_norm_metal_(state, tensor);
}

/** The squared norm a block-scaled pack stores for @p column of B, after its rows and scales. */
inline float nk_dots_scaled_packed_norm_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint column,
                                               uint block_dimensions) {
    uint const stride = nk::round_up_to_multiple(arguments.depth / block_dimensions, 16u);
    device uchar const *b = (device uchar const *)arguments.b;
    return ((device float const *)(b + arguments.column_count * (arguments.b_stride + stride)))[column];
}

/*  Each block-scaled dtype's tile norms, @p side on a side and flat in @p norms, rows of A first:
 *  the first @p side threads each sum one row of A, and one column of B for a Gram matrix, while a
 *  packed B's come from its pack. The closing barrier publishes them. */

void nk_dots_scaled_norms_mxfp8e4m3_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                           uint first_column, uint thread_index, float a_tensor, float b_tensor,
                                           uint side, threadgroup float *norms) {
    constexpr uint block_dimensions = 32;
    if (thread_index < side) {
        device uchar const *a_scales = (device uchar const *)arguments.a_scales;
        device uchar const *b_scales = (device uchar const *)arguments.b_scales;
        uint const row = first_row + thread_index, column = first_column + thread_index;
        norms[thread_index] = row < arguments.rows_end ? nk_dots_sumsq_lane_mxfp8e4m3_metal_(
                                                             arguments.a + row * arguments.a_stride, arguments.depth, 0,
                                                             a_scales + row * arguments.a_scales_stride, a_tensor)
                                                       : 0;
        norms[side + thread_index] = column >= arguments.column_count ? 0
                                     : arguments.upper_triangle
                                         ? nk_dots_sumsq_lane_mxfp8e4m3_metal_(
                                               arguments.b + column * arguments.b_stride, arguments.depth, 0,
                                               b_scales + column * arguments.b_scales_stride, b_tensor)
                                         : nk_dots_scaled_packed_norm_metal_(arguments, column, block_dimensions);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

void nk_dots_scaled_norms_mxfp8e5m2_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                           uint first_column, uint thread_index, float a_tensor, float b_tensor,
                                           uint side, threadgroup float *norms) {
    constexpr uint block_dimensions = 32;
    if (thread_index < side) {
        device uchar const *a_scales = (device uchar const *)arguments.a_scales;
        device uchar const *b_scales = (device uchar const *)arguments.b_scales;
        uint const row = first_row + thread_index, column = first_column + thread_index;
        norms[thread_index] = row < arguments.rows_end ? nk_dots_sumsq_lane_mxfp8e5m2_metal_(
                                                             arguments.a + row * arguments.a_stride, arguments.depth, 0,
                                                             a_scales + row * arguments.a_scales_stride, a_tensor)
                                                       : 0;
        norms[side + thread_index] = column >= arguments.column_count ? 0
                                     : arguments.upper_triangle
                                         ? nk_dots_sumsq_lane_mxfp8e5m2_metal_(
                                               arguments.b + column * arguments.b_stride, arguments.depth, 0,
                                               b_scales + column * arguments.b_scales_stride, b_tensor)
                                         : nk_dots_scaled_packed_norm_metal_(arguments, column, block_dimensions);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

void nk_dots_scaled_norms_mxfp6e2m3_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                           uint first_column, uint thread_index, float a_tensor, float b_tensor,
                                           uint side, threadgroup float *norms) {
    constexpr uint block_dimensions = 32;
    if (thread_index < side) {
        device uchar const *a_scales = (device uchar const *)arguments.a_scales;
        device uchar const *b_scales = (device uchar const *)arguments.b_scales;
        uint const row = first_row + thread_index, column = first_column + thread_index;
        norms[thread_index] = row < arguments.rows_end ? nk_dots_sumsq_lane_mxfp6e2m3_metal_(
                                                             arguments.a + row * arguments.a_stride, arguments.depth, 0,
                                                             a_scales + row * arguments.a_scales_stride, a_tensor)
                                                       : 0;
        norms[side + thread_index] = column >= arguments.column_count ? 0
                                     : arguments.upper_triangle
                                         ? nk_dots_sumsq_lane_mxfp6e2m3_metal_(
                                               arguments.b + column * arguments.b_stride, arguments.depth, 0,
                                               b_scales + column * arguments.b_scales_stride, b_tensor)
                                         : nk_dots_scaled_packed_norm_metal_(arguments, column, block_dimensions);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

void nk_dots_scaled_norms_mxfp6e3m2_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                           uint first_column, uint thread_index, float a_tensor, float b_tensor,
                                           uint side, threadgroup float *norms) {
    constexpr uint block_dimensions = 32;
    if (thread_index < side) {
        device uchar const *a_scales = (device uchar const *)arguments.a_scales;
        device uchar const *b_scales = (device uchar const *)arguments.b_scales;
        uint const row = first_row + thread_index, column = first_column + thread_index;
        norms[thread_index] = row < arguments.rows_end ? nk_dots_sumsq_lane_mxfp6e3m2_metal_(
                                                             arguments.a + row * arguments.a_stride, arguments.depth, 0,
                                                             a_scales + row * arguments.a_scales_stride, a_tensor)
                                                       : 0;
        norms[side + thread_index] = column >= arguments.column_count ? 0
                                     : arguments.upper_triangle
                                         ? nk_dots_sumsq_lane_mxfp6e3m2_metal_(
                                               arguments.b + column * arguments.b_stride, arguments.depth, 0,
                                               b_scales + column * arguments.b_scales_stride, b_tensor)
                                         : nk_dots_scaled_packed_norm_metal_(arguments, column, block_dimensions);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

void nk_dots_scaled_norms_mxfp4_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                       uint first_column, uint thread_index, float a_tensor, float b_tensor, uint side,
                                       threadgroup float *norms) {
    constexpr uint block_dimensions = 32;
    if (thread_index < side) {
        device uchar const *a_scales = (device uchar const *)arguments.a_scales;
        device uchar const *b_scales = (device uchar const *)arguments.b_scales;
        uint const row = first_row + thread_index, column = first_column + thread_index;
        norms[thread_index] = row < arguments.rows_end ? nk_dots_sumsq_lane_mxfp4_metal_(
                                                             arguments.a + row * arguments.a_stride, arguments.depth, 0,
                                                             a_scales + row * arguments.a_scales_stride, a_tensor)
                                                       : 0;
        norms[side + thread_index] = column >= arguments.column_count ? 0
                                     : arguments.upper_triangle
                                         ? nk_dots_sumsq_lane_mxfp4_metal_(
                                               arguments.b + column * arguments.b_stride, arguments.depth, 0,
                                               b_scales + column * arguments.b_scales_stride, b_tensor)
                                         : nk_dots_scaled_packed_norm_metal_(arguments, column, block_dimensions);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

void nk_dots_scaled_norms_nvfp4_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                       uint first_column, uint thread_index, float a_tensor, float b_tensor, uint side,
                                       threadgroup float *norms) {
    constexpr uint block_dimensions = 16;
    if (thread_index < side) {
        device uchar const *a_scales = (device uchar const *)arguments.a_scales;
        device uchar const *b_scales = (device uchar const *)arguments.b_scales;
        uint const row = first_row + thread_index, column = first_column + thread_index;
        norms[thread_index] = row < arguments.rows_end ? nk_dots_sumsq_lane_nvfp4_metal_(
                                                             arguments.a + row * arguments.a_stride, arguments.depth, 0,
                                                             a_scales + row * arguments.a_scales_stride, a_tensor)
                                                       : 0;
        norms[side + thread_index] = column >= arguments.column_count ? 0
                                     : arguments.upper_triangle
                                         ? nk_dots_sumsq_lane_nvfp4_metal_(
                                               arguments.b + column * arguments.b_stride, arguments.depth, 0,
                                               b_scales + column * arguments.b_scales_stride, b_tensor)
                                         : nk_dots_scaled_packed_norm_metal_(arguments, column, block_dimensions);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Rebased MX scales lie in 2^(31 − spread) … 2³¹, as the serial tiles rebase them. Staged values
 *  are codes times them, so a row and a column may span 141 binades together while every staged
 *  value, E5M2's 2⁻¹⁶ granule included, and every product of two stays a normal F32 or BF16. */
constant int nk_dots_scaled_headroom_metal_k = 31, nk_dots_scaled_spread_metal_k = 141;

/** The rebasing exponents of a tile's rows of A, then of its columns of B, and the spreads of
 *  their scales, past the window for a line holding a NaN scale. */
struct nk_dots_rebase_metal_t {
    int bases[2][nk_dots_tile_metal_k];
    int spreads[2][nk_dots_tile_metal_k];
};

/** One UE8M0 scale relative to @p base, as @c nk_relative_ue8m0_to_f32_serial_ decodes it:
 *  2^(code − 127 − base), 0x00 to zero, 0xFF to a NaN. Codes more than 157 binades under the base
 *  decode garbage, which the exact overwrite replaces. */
inline float nk_dots_relative_scale_ue8m0_metal_(uchar code, int base) {
    return as_type<float>(code == 0 ? 0u : code == 0xFF ? 0x7FC00000u : uint(int(code) - base) << 23);
}

/** The dimensions @p piece walks in slabs of @p slab_dimensions , from @p first_dimension up to
 *  @p end_dimension , clipped to the depth. */
inline void nk_dots_piece_dimensions_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                            thread nk_dots_piece_metal_t const &piece, uint slab_dimensions,
                                            thread uint &first_dimension, thread uint &end_dimension) {
    first_dimension = piece.first_slab * slab_dimensions;
    end_dimension = min(piece.end_slab * slab_dimensions, arguments.depth);
}

/** Rebases a tile's rows of A from @p first_row and columns of B from @p first_column over the
 *  blocks @p piece walks in slabs of @p slab_dimensions , one thread a line, as
 *  @c nk_dots_rebase_tile_mxfp4_simt_ rebases a piece; its closing barrier publishes all. */
void nk_dots_rebase_tile_ue8m0_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_row,
                                      uint first_column, thread nk_dots_piece_metal_t const &piece,
                                      uint slab_dimensions, uint thread_index,
                                      threadgroup nk_dots_rebase_metal_t &rebase) {
    constexpr uint side = nk_dots_tile_metal_k, block_dimensions = 32;
    uint const operand = thread_index / side, line = thread_index % side;
    uint const vector = (operand ? first_column : first_row) + line;
    if (operand < 2) {
        uint low = 255, high = 0, first_dimension, end_dimension;
        bool not_a_number = false;
        nk_dots_piece_dimensions_metal_(arguments, piece, slab_dimensions, first_dimension, end_dimension);
        if (vector < (operand ? arguments.column_count : arguments.rows_end)) {
            device uchar const *scales =
                operand ? (device uchar const *)arguments.b_scales + vector * arguments.b_scales_stride
                        : (device uchar const *)arguments.a_scales + vector * arguments.a_scales_stride;
            for (uint block = first_dimension / block_dimensions; block * block_dimensions < end_dimension; ++block) {
                uint const code = scales[block];
                not_a_number = not_a_number || code == 0xFF;
                if (code == 0 || code == 0xFF) continue;
                low = min(low, code), high = max(high, code);
            }
        }
        bool const finite = low <= high;
        rebase.bases[operand][line] = finite ? int(high) - 127 - nk_dots_scaled_headroom_metal_k : 0;
        rebase.spreads[operand][line] = not_a_number ? 255 : finite ? int(high - low) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** The dot of output @p row, @p column of an MX tile over the dimensions @p first_dimension to
 *  @p end_dimension , each block's F32 dot over them added times both scales into a compensated
 *  sum, for cells whose scales spread past the rebased window. It stays out of line: inlined, it
 *  slowed the apple9 tile's main loop threefold. */
template <typename element_type_>
__attribute__((noinline)) nk_dot_wide_sum_t
nk_dots_exact_wide_ue8m0_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint row, uint column,
                                uint first_dimension, uint end_dimension) {
    constexpr uint block_dimensions = 32;
    device uchar const *a = (device uchar const *)(arguments.a + row * arguments.a_stride);
    device uchar const *b = (device uchar const *)(arguments.b + column * arguments.b_stride);
    device uchar const *a_scales = (device uchar const *)arguments.a_scales + row * arguments.a_scales_stride;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales + column * arguments.b_scales_stride;
    nk_dot_wide_sum_t sum = {float2(0), 0};
    for (uint block = first_dimension / block_dimensions; block * block_dimensions < end_dimension; ++block) {
        float dot = 0;
        uint const end = min((block + 1) * block_dimensions, end_dimension);
        for (uint dimension = max(block * block_dimensions, first_dimension); dimension != end; ++dimension)
            dot = fma(element_type_::load(a, dimension), element_type_::load(b, dimension), dot);
        nk_dots_wide_block_ue8m0_metal_(&sum, dot, a_scales[block], b_scales[block]);
    }
    return sum;
}

/** The angular distance of finite wide sums, as @c nk_angular_f32_from_wide_cuda_ finds it: 0 for
 *  two zero vectors, else 1 for a zero dot, else max(0, 1 − cosine). */
float nk_angular_f32_from_wide_metal_(nk_dot_wide_sum_t dot, nk_dot_wide_sum_t a_sumsq, nk_dot_wide_sum_t b_sumsq) {
    if (a_sumsq.sum.x == 0 && b_sumsq.sum.x == 0) return 0;
    if (dot.sum.x == 0) return 1;
    int dot_exponent, a_exponent, b_exponent;
    float const dot_mantissa = nk_dots_float_mantissa_metal_(dot.sum.x, dot_exponent);
    float norms_mantissa = nk_dots_float_mantissa_metal_(a_sumsq.sum.x, a_exponent);
    norms_mantissa *= nk_dots_float_mantissa_metal_(b_sumsq.sum.x, b_exponent);
    int norms_exponent = a_exponent + a_sumsq.exponent + b_exponent + b_sumsq.exponent;
    if (norms_exponent & 1) norms_mantissa *= 2, norms_exponent -= 1;
    float const cosine = ldexp(dot_mantissa * rsqrt(norms_mantissa), dot_exponent + dot.exponent - norms_exponent / 2);
    float const angular = 1 - cosine;
    return angular < 0 ? 0.0f : angular;
}

/** The euclidean distance of finite wide sums, as @c nk_euclidean_f32_from_wide_cuda_ finds it:
 *  the squared norms less twice the dot, clamped at zero, its root through an even exponent. */
float nk_euclidean_f32_from_wide_metal_(nk_dot_wide_sum_t dot, nk_dot_wide_sum_t a_sumsq, nk_dot_wide_sum_t b_sumsq) {
    nk_dot_wide_sum_t squares = a_sumsq;
    nk_dots_wide_add_metal_(&squares, b_sumsq.sum.x, b_sumsq.exponent);
    nk_dots_wide_add_metal_(&squares, -dot.sum.x, dot.exponent + 1);
    nk_dots_wide_add_metal_(&squares, b_sumsq.sum.y, b_sumsq.exponent);
    nk_dots_wide_add_metal_(&squares, -dot.sum.y, dot.exponent + 1);
    if (squares.sum.x <= 0) return 0;
    int exponent;
    float mantissa = nk_dots_float_mantissa_metal_(squares.sum.x, exponent);
    exponent += squares.exponent;
    if (exponent & 1) mantissa *= 2, exponent -= 1;
    return as_type<float>(nk_dots_wide_bits_metal_(float2(sqrt(mantissa), 0), exponent / 2));
}

/** Recounts from their rows the cells of an MX tile's @p side × @p side outputs at @p first_row,
 *  @p first_column whose row or column norm leaves @c nk_dots_sumsq_in_range_bf16_metal_ , zeros
 *  included, as a tiny norm rounds to one, after the tile's store wrote them. Every thread of the
 *  @p threads must reach it, as each simdgroup decides for the threadgroup. */
template <typename element_type_>
void nk_dots_recompute_cells_ue8m0_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                          threadgroup float const *row_norms, threadgroup float const *column_norms,
                                          uint side, uint first_row, uint first_column, uint thread_index, uint lane,
                                          uint threads) {
    uint const depth = arguments.depth;
    // Every simdgroup reads every norm, so all reach the same verdict with no barrier
    bool outside = false;
    for (uint line = lane; line < side; line += 32) {
        bool const row_inside = first_row + line < arguments.rows_end;
        bool const column_inside = first_column + line < arguments.column_count;
        outside = outside || (row_inside && !nk_dots_sumsq_in_range_bf16_metal_(row_norms[line], depth)) ||
                  (column_inside && !nk_dots_sumsq_in_range_bf16_metal_(column_norms[line], depth));
    }
    if (!simd_any(outside)) return;
    // The barrier orders the store's writes before any recount overwrites them
    threadgroup_barrier(mem_flags::mem_device);
    device float *c = (device float *)arguments.c;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    for (uint cell = thread_index; cell < side * side; cell += threads) {
        uint const tile_row = cell / side, tile_column = cell % side;
        uint const row = first_row + tile_row, column = first_column + tile_column;
        if (row >= arguments.rows_end || column >= arguments.column_count ||
            (arguments.upper_triangle && column <= row) ||
            (nk_dots_sumsq_in_range_bf16_metal_(row_norms[tile_row], depth) &&
             nk_dots_sumsq_in_range_bf16_metal_(column_norms[tile_column], depth)))
            continue;
        nk_dot_wide_sum_t const dot = nk_dots_exact_wide_ue8m0_metal_<element_type_>(arguments, row, column, 0, depth);
        // Only an infinity or a NaN among the inputs makes a wide dot non-finite; the store kept it
        if (!isfinite(dot.sum.x)) continue;
        nk_dot_wide_sum_t const a_sumsq = nk_dots_exact_squares_ue8m0_metal_<element_type_>(
            arguments.a + row * arguments.a_stride, a_scales + row * arguments.a_scales_stride, depth);
        nk_dot_wide_sum_t const b_sumsq = nk_dots_exact_squares_ue8m0_metal_<element_type_>(
            arguments.b + column * arguments.b_stride, b_scales + column * arguments.b_scales_stride, depth);
        c[row * arguments.c_stride + column] = metric == nk_dots_metric_angular_k
                                                   ? nk_angular_f32_from_wide_metal_(dot, a_sumsq, b_sumsq)
                                                   : nk_euclidean_f32_from_wide_metal_(dot, a_sumsq, b_sumsq);
    }
}

/** The dot of output @p row, @p column of an MX tile from its rebased F32 @p total: both bases and
 *  the tensor @p factor applied, rounding once each, or the exact block sum where the row and
 *  column spread past the window. A template only over the element type. */
template <typename element_type_>
float nk_dots_rebased_dot_ue8m0_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                       threadgroup nk_dots_rebase_metal_t const &rebase, uint first_row,
                                       uint first_column, uint row, uint column, float total,
                                       nk_dots_tensor_factor_t factor) {
    uint const tile_row = row - first_row, tile_column = column - first_column;
    if (rebase.spreads[0][tile_row] + rebase.spreads[1][tile_column] > nk_dots_scaled_spread_metal_k)
        return nk_dots_wide_times_metal_(
            nk_dots_exact_wide_ue8m0_metal_<element_type_>(arguments, row, column, 0, arguments.depth), factor);
    int const exponent = rebase.bases[0][tile_row] + rebase.bases[1][tile_column];
    // A normal sum staying normal takes the bases into its exponent bits, exactly
    uint const bits = as_type<uint>(total);
    int const biased = int((bits >> 23) & 0xFF) + exponent;
    if (nk_dots_tensor_factor_unit_metal_(factor) && (bits & 0x7F800000) != 0 && (bits & 0x7F800000) != 0x7F800000 &&
        biased >= 1 && biased <= 254)
        return as_type<float>(bits + (uint(exponent) << 23));
    return nk_dots_wide_times_metal_({float2(total, 0), exponent}, factor);
}

/** Turns a thread's 4 × 4 rebased sums into dots in place, as @c nk_dots_rebased_dot_ue8m0_metal_
 *  finds each, past the matrix and below a Gram matrix's diagonal left as they are. */
template <typename element_type_>
void nk_dots_rebased_dots_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                 threadgroup nk_dots_rebase_metal_t const &rebase, uint first_row, uint first_column,
                                 uint thread_index, thread float (&sums)[4][4], nk_dots_tensor_factor_t factor) {
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step) {
            uint const row = first_row + thread_row + 16 * row_step,
                       column = first_column + thread_column + 16 * column_step;
            if (row >= arguments.rows_end || column >= arguments.column_count ||
                (arguments.upper_triangle && column < row))
                continue;
            sums[row_step][column_step] = nk_dots_rebased_dot_ue8m0_metal_<element_type_>(
                arguments, rebase, first_row, first_column, row, column, sums[row_step][column_step], factor);
        }
}

/** The formats whose exact block sum a join recounts over the whole depth, for a cut piece whose
 *  sum needs both of its words. */
enum nk_dots_wide_recompute_metal_t {
    nk_dots_wide_recompute_none_metal_k,
    nk_dots_wide_recompute_e4m3_metal_k,
    nk_dots_wide_recompute_e5m2_metal_k,
    nk_dots_wide_recompute_e2m3_metal_k,
    nk_dots_wide_recompute_e3m2_metal_k,
    nk_dots_wide_recompute_e2m1_metal_k,
};

/** The exponent word marking a wide partial whose mantissa word names a rescan format. */
constant uint nk_dots_wide_recompute_exponent_metal_k = 0x80000000u;

/** The wide partial of output @p row, @p column of a cut piece, as
 *  @c nk_dots_store_slot_rebased_simt_ leaves it: its F32 @p total times two to the power
 *  @p exponent , its line bases added from @p rebase unless null, or the exact block sum over the
 *  piece's dimensions @p first_dimension to @p end_dimension where the row and column spread past
 *  the window, marked for a rescan when its sum needs both words; zero past the matrix or below a
 *  Gram matrix's diagonal. */
template <typename element_type_>
uint2 nk_dots_wide_partial_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                  threadgroup nk_dots_rebase_metal_t const *rebase, uint first_row, uint first_column,
                                  uint row, uint column, float total, int exponent, uint first_dimension,
                                  uint end_dimension) {
    if (row >= arguments.rows_end || column >= arguments.column_count || (arguments.upper_triangle && column < row))
        return uint2(0);
    uint const tile_row = row - first_row, tile_column = column - first_column;
    if (rebase && rebase->spreads[0][tile_row] + rebase->spreads[1][tile_column] > nk_dots_scaled_spread_metal_k) {
        nk_dot_wide_sum_t const exact = nk_dots_exact_wide_ue8m0_metal_<element_type_>(arguments, row, column,
                                                                                       first_dimension, end_dimension);
        constexpr uint rescan = is_same<element_type_, nk::e4m3_t>::value   ? nk_dots_wide_recompute_e4m3_metal_k
                                : is_same<element_type_, nk::e5m2_t>::value ? nk_dots_wide_recompute_e5m2_metal_k
                                : is_same<element_type_, nk::e2m3_t>::value ? nk_dots_wide_recompute_e2m3_metal_k
                                : is_same<element_type_, nk::e3m2_t>::value ? nk_dots_wide_recompute_e3m2_metal_k
                                                                            : nk_dots_wide_recompute_e2m1_metal_k;
        if (exact.sum.y != 0) return uint2(rescan, nk_dots_wide_recompute_exponent_metal_k);
        total = exact.sum.x, exponent = exact.exponent;
    }
    else if (rebase) exponent += rebase->bases[0][tile_row] + rebase->bases[1][tile_column];
    return uint2(as_type<uint>(total), uint(exponent));
}

/** Writes a thread's 4 × 4 sums of cut @p piece into its @p slot as wide partials, in rows of the
 *  tile, as @c nk_dots_wide_partial_metal_ finds each. */
template <typename element_type_>
void nk_dots_tile_store_slot_wide_metal_(device uchar *slot, constant nk_dots_tile_arguments_metal_t &arguments,
                                         threadgroup nk_dots_rebase_metal_t const *rebase,
                                         thread nk_dots_piece_metal_t const &piece, uint first_row, uint first_column,
                                         uint thread_index, thread float const (&sums)[4][4]) {
    constexpr uint side = nk_dots_tile_metal_k;
    uint first_dimension, end_dimension;
    nk_dots_piece_dimensions_metal_(arguments, piece, nk_dots_slab_metal_k, first_dimension, end_dimension);
    device uint2 *partials = (device uint2 *)slot;
    uint const thread_column = thread_index & 15, thread_row = thread_index >> 4;
    for (uint row_step = 0; row_step != 4; ++row_step)
        for (uint column_step = 0; column_step != 4; ++column_step) {
            uint const tile_row = thread_row + 16 * row_step, tile_column = thread_column + 16 * column_step;
            partials[tile_row * side + tile_column] = nk_dots_wide_partial_metal_<element_type_>(
                arguments, rebase, first_row, first_column, first_row + tile_row, first_column + tile_column,
                sums[row_step][column_step], 0, first_dimension, end_dimension);
        }
}

/** Threadgroup memory of an MX @c metal tile: the plain tile's, and the tile's rebasing. */
struct nk_dots_rebased_shared_metal_t {
    nk_dots_shared_metal_t tile;
    nk_dots_rebase_metal_t rebase;
};

nk_define_dots_pack_rows_metal_(mxfp8e4m3, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_lane_mxfp8e4m3_metal_,
                                32)
nk_define_dots_pack_rows_metal_(mxfp8e5m2, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_lane_mxfp8e5m2_metal_,
                                32)
nk_define_dots_pack_rows_metal_(mxfp6e2m3, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_lane_mxfp6e2m3_metal_,
                                32)
nk_define_dots_pack_rows_metal_(mxfp6e3m2, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_lane_mxfp6e3m2_metal_,
                                32)
nk_define_dots_pack_rows_metal_(mxfp4, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_lane_mxfp4_metal_, 32)
nk_define_dots_pack_rows_metal_(nvfp4, metal, nk_dots_pack_merge_whole_metal_, nk_dots_sumsq_lane_nvfp4_metal_, 16)

/*  Each MX tile is its element format's tile with every code times its UE8M0 scale relative to its
 *  line's base as it stages: those values and their products are exact, normal F32 while a row and
 *  a column spread at most 141 binades together, so the sums run the whole depth and only they
 *  round. The epilogue applies both bases, and cells past the window take exact block sums. */

using nk_dots_shared_mxfp8e4m3_metal_t = nk_dots_rebased_shared_metal_t;

/** Walks @p piece of an MXFP8 E4M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp8e4m3_metal_(threadgroup nk_dots_shared_mxfp8e4m3_metal_t &shared,
                                            nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                            thread nk_dots_piece_metal_t const &piece,
                                            thread float (&accumulators)[4][4],
                                            thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                            uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.b_slab;
    threadgroup int const *a_bases = shared.rebase.bases[0], *b_bases = shared.rebase.bases[1];
    if (metric != nk_dots_metric_dot_k)
        nk_dots_scaled_norms_mxfp8e4m3_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, (threadgroup float *)shared.tile.norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, slab_depth, thread_index,
                                     shared.rebase);
    float unused_norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line, block = index / block_dimensions;
            a_slab[offset][line] = row < arguments.rows_end
                                       ? nk_e4m3_load_f32_metal_(a + row * arguments.a_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 a_scales[row * arguments.a_scales_stride + block], a_bases[line])
                                       : 0;
            b_slab[offset][line] = column < arguments.column_count
                                       ? nk_e4m3_load_f32_metal_(b + column * arguments.b_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 b_scales[column * arguments.b_scales_stride + block], b_bases[line])
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, accumulators,
                                       unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(unused_norm) : 0,
    position.column_norm = row_line ? 0 : as_type<uint>(unused_norm);
}

void nk_dots_tile_mxfp8e4m3_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                   threadgroup nk_dots_shared_mxfp8e4m3_metal_t &shared,
                                   thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                   uint simdgroup, uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp8e4m3_metal_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                           simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_metal_<nk::e4m3_t>(slot, arguments, &shared.rebase, piece, first_row, first_column,
                                                        thread_index, accumulators);
        return;
    }
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_metal_<nk::e4m3_t>(arguments, shared.rebase, first_row, first_column, thread_index,
                                            accumulators, factor);
    nk_dots_store_tile_f32_metal_(metric, arguments, shared.tile, first_row, first_column, thread_index, accumulators);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e4m3_t>(
            metric, arguments, (threadgroup float const *)shared.tile.norms[0],
            (threadgroup float const *)shared.tile.norms[1], nk_dots_tile_metal_k, first_row, first_column,
            thread_index, lane, nk_dots_threads_metal_k);
}

using nk_dots_shared_mxfp8e5m2_metal_t = nk_dots_rebased_shared_metal_t;

/** Walks @p piece of an MXFP8 E5M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp8e5m2_metal_(threadgroup nk_dots_shared_mxfp8e5m2_metal_t &shared,
                                            nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                            thread nk_dots_piece_metal_t const &piece,
                                            thread float (&accumulators)[4][4],
                                            thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                            uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.b_slab;
    threadgroup int const *a_bases = shared.rebase.bases[0], *b_bases = shared.rebase.bases[1];
    if (metric != nk_dots_metric_dot_k)
        nk_dots_scaled_norms_mxfp8e5m2_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, (threadgroup float *)shared.tile.norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, slab_depth, thread_index,
                                     shared.rebase);
    float unused_norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line, block = index / block_dimensions;
            a_slab[offset][line] = row < arguments.rows_end
                                       ? nk_e5m2_load_f32_metal_(a + row * arguments.a_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 a_scales[row * arguments.a_scales_stride + block], a_bases[line])
                                       : 0;
            b_slab[offset][line] = column < arguments.column_count
                                       ? nk_e5m2_load_f32_metal_(b + column * arguments.b_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 b_scales[column * arguments.b_scales_stride + block], b_bases[line])
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, accumulators,
                                       unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(unused_norm) : 0,
    position.column_norm = row_line ? 0 : as_type<uint>(unused_norm);
}

void nk_dots_tile_mxfp8e5m2_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                   threadgroup nk_dots_shared_mxfp8e5m2_metal_t &shared,
                                   thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                   uint simdgroup, uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp8e5m2_metal_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                           simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_metal_<nk::e5m2_t>(slot, arguments, &shared.rebase, piece, first_row, first_column,
                                                        thread_index, accumulators);
        return;
    }
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_metal_<nk::e5m2_t>(arguments, shared.rebase, first_row, first_column, thread_index,
                                            accumulators, factor);
    nk_dots_store_tile_f32_metal_(metric, arguments, shared.tile, first_row, first_column, thread_index, accumulators);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e5m2_t>(
            metric, arguments, (threadgroup float const *)shared.tile.norms[0],
            (threadgroup float const *)shared.tile.norms[1], nk_dots_tile_metal_k, first_row, first_column,
            thread_index, lane, nk_dots_threads_metal_k);
}

using nk_dots_shared_mxfp6e2m3_metal_t = nk_dots_rebased_shared_metal_t;

/** Walks @p piece of an MXFP6 E2M3 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp6e2m3_metal_(threadgroup nk_dots_shared_mxfp6e2m3_metal_t &shared,
                                            nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                            thread nk_dots_piece_metal_t const &piece,
                                            thread float (&accumulators)[4][4],
                                            thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                            uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.b_slab;
    threadgroup int const *a_bases = shared.rebase.bases[0], *b_bases = shared.rebase.bases[1];
    if (metric != nk_dots_metric_dot_k)
        nk_dots_scaled_norms_mxfp6e2m3_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, (threadgroup float *)shared.tile.norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, slab_depth, thread_index,
                                     shared.rebase);
    float unused_norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line, block = index / block_dimensions;
            a_slab[offset][line] = row < arguments.rows_end
                                       ? nk_e2m3_load_f32_metal_(a + row * arguments.a_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 a_scales[row * arguments.a_scales_stride + block], a_bases[line])
                                       : 0;
            b_slab[offset][line] = column < arguments.column_count
                                       ? nk_e2m3_load_f32_metal_(b + column * arguments.b_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 b_scales[column * arguments.b_scales_stride + block], b_bases[line])
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, accumulators,
                                       unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(unused_norm) : 0,
    position.column_norm = row_line ? 0 : as_type<uint>(unused_norm);
}

void nk_dots_tile_mxfp6e2m3_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                   threadgroup nk_dots_shared_mxfp6e2m3_metal_t &shared,
                                   thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                   uint simdgroup, uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp6e2m3_metal_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                           simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_metal_<nk::e2m3_t>(slot, arguments, &shared.rebase, piece, first_row, first_column,
                                                        thread_index, accumulators);
        return;
    }
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_metal_<nk::e2m3_t>(arguments, shared.rebase, first_row, first_column, thread_index,
                                            accumulators, factor);
    nk_dots_store_tile_f32_metal_(metric, arguments, shared.tile, first_row, first_column, thread_index, accumulators);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e2m3_t>(
            metric, arguments, (threadgroup float const *)shared.tile.norms[0],
            (threadgroup float const *)shared.tile.norms[1], nk_dots_tile_metal_k, first_row, first_column,
            thread_index, lane, nk_dots_threads_metal_k);
}

using nk_dots_shared_mxfp6e3m2_metal_t = nk_dots_rebased_shared_metal_t;

/** Walks @p piece of an MXFP6 E3M2 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp6e3m2_metal_(threadgroup nk_dots_shared_mxfp6e3m2_metal_t &shared,
                                            nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                            thread nk_dots_piece_metal_t const &piece,
                                            thread float (&accumulators)[4][4],
                                            thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                            uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.b_slab;
    threadgroup int const *a_bases = shared.rebase.bases[0], *b_bases = shared.rebase.bases[1];
    if (metric != nk_dots_metric_dot_k)
        nk_dots_scaled_norms_mxfp6e3m2_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor,
                                              side, (threadgroup float *)shared.tile.norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, slab_depth, thread_index,
                                     shared.rebase);
    float unused_norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line, block = index / block_dimensions;
            a_slab[offset][line] = row < arguments.rows_end
                                       ? nk_e3m2_load_f32_metal_(a + row * arguments.a_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 a_scales[row * arguments.a_scales_stride + block], a_bases[line])
                                       : 0;
            b_slab[offset][line] = column < arguments.column_count
                                       ? nk_e3m2_load_f32_metal_(b + column * arguments.b_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 b_scales[column * arguments.b_scales_stride + block], b_bases[line])
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, accumulators,
                                       unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(unused_norm) : 0,
    position.column_norm = row_line ? 0 : as_type<uint>(unused_norm);
}

void nk_dots_tile_mxfp6e3m2_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                   threadgroup nk_dots_shared_mxfp6e3m2_metal_t &shared,
                                   thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index,
                                   uint simdgroup, uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp6e3m2_metal_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                           simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_metal_<nk::e3m2_t>(slot, arguments, &shared.rebase, piece, first_row, first_column,
                                                        thread_index, accumulators);
        return;
    }
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_metal_<nk::e3m2_t>(arguments, shared.rebase, first_row, first_column, thread_index,
                                            accumulators, factor);
    nk_dots_store_tile_f32_metal_(metric, arguments, shared.tile, first_row, first_column, thread_index, accumulators);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e3m2_t>(
            metric, arguments, (threadgroup float const *)shared.tile.norms[0],
            (threadgroup float const *)shared.tile.norms[1], nk_dots_tile_metal_k, first_row, first_column,
            thread_index, lane, nk_dots_threads_metal_k);
}

using nk_dots_shared_mxfp4_metal_t = nk_dots_rebased_shared_metal_t;

/** Walks @p piece of an MXFP4 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_mxfp4_metal_(threadgroup nk_dots_shared_mxfp4_metal_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k, block_dimensions = 32;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.tile.b_slab;
    threadgroup int const *a_bases = shared.rebase.bases[0], *b_bases = shared.rebase.bases[1];
    if (metric != nk_dots_metric_dot_k)
        nk_dots_scaled_norms_mxfp4_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor, side,
                                          (threadgroup float *)shared.tile.norms);
    nk_dots_rebase_tile_ue8m0_metal_(arguments, first_row, first_column, piece, slab_depth, thread_index,
                                     shared.rebase);
    float unused_norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line, block = index / block_dimensions;
            a_slab[offset][line] = row < arguments.rows_end
                                       ? nk_e2m1_load_f32_metal_(a + row * arguments.a_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 a_scales[row * arguments.a_scales_stride + block], a_bases[line])
                                       : 0;
            b_slab[offset][line] = column < arguments.column_count
                                       ? nk_e2m1_load_f32_metal_(b + column * arguments.b_stride, index) *
                                             nk_dots_relative_scale_ue8m0_metal_(
                                                 b_scales[column * arguments.b_scales_stride + block], b_bases[line])
                                       : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(nk_dots_metric_dot_k, arguments, shared.tile, thread_index, accumulators,
                                       unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(unused_norm) : 0,
    position.column_norm = row_line ? 0 : as_type<uint>(unused_norm);
}

void nk_dots_tile_mxfp4_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_mxfp4_metal_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_mxfp4_metal_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_metal_<nk::e2m1x2_t>(slot, arguments, &shared.rebase, piece, first_row,
                                                          first_column, thread_index, accumulators);
        return;
    }
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    nk_dots_rebased_dots_metal_<nk::e2m1x2_t>(arguments, shared.rebase, first_row, first_column, thread_index,
                                              accumulators, factor);
    nk_dots_store_tile_f32_metal_(metric, arguments, shared.tile, first_row, first_column, thread_index, accumulators);
    if (metric != nk_dots_metric_dot_k)
        nk_dots_recompute_cells_ue8m0_metal_<nk::e2m1x2_t>(
            metric, arguments, (threadgroup float const *)shared.tile.norms[0],
            (threadgroup float const *)shared.tile.norms[1], nk_dots_tile_metal_k, first_row, first_column,
            thread_index, lane, nk_dots_threads_metal_k);
}

/*  The NVFP4 tile is the E2M1 one with each code times its UE4M3 block scale as it stages: those
 *  values and their products are exact in @c float, so the sums run the whole depth and only they
 *  round. Its norms are the scaled ones every NVFP4 tile and pack shares. */

using nk_dots_shared_nvfp4_metal_t = nk_dots_shared_metal_t;

/** Walks @p piece of an NVFP4 tile into @p accumulators and the norm of @p position . */
void nk_dots_tile_mainloop_nvfp4_metal_(threadgroup nk_dots_shared_nvfp4_metal_t &shared, nk_dots_metric_t metric,
                                        constant nk_dots_tile_arguments_metal_t &arguments,
                                        thread nk_dots_piece_metal_t const &piece, thread float (&accumulators)[4][4],
                                        thread nk_dots_tile_position_t &position, uint thread_index, uint simdgroup,
                                        uint lane) {
    constexpr uint side = nk_dots_tile_metal_k, slab_depth = nk_dots_slab_metal_k, block_dimensions = 16;
    uint const first_row = piece.first_row, first_column = piece.first_column;
    device uchar const *a = (device uchar const *)arguments.a;
    device uchar const *b = (device uchar const *)arguments.b;
    device uchar const *a_scales = (device uchar const *)arguments.a_scales;
    device uchar const *b_scales = (device uchar const *)arguments.b_scales;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    threadgroup float (*a_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.a_slab;
    threadgroup float (*b_slab)[side + 1] = (threadgroup float (*)[side + 1]) shared.b_slab;
    if (metric != nk_dots_metric_dot_k)
        nk_dots_scaled_norms_nvfp4_metal_(arguments, first_row, first_column, thread_index, a_tensor, b_tensor, side,
                                          (threadgroup float *)shared.norms);
    float unused_norm = 0;
    for (uint walked = piece.first_slab; walked != piece.end_slab; ++walked) {
        uint const slab = nk_dots_piece_slab_metal_(piece, walked) * slab_depth;
        for (uint element = thread_index; element < side * slab_depth; element += nk_dots_threads_metal_k) {
            uint const line = element / slab_depth, offset = element % slab_depth, index = slab + offset;
            uint const row = first_row + line, column = first_column + line, block = index / block_dimensions;
            a_slab[offset][line] =
                row < arguments.rows_end
                    ? nk_e2m1_load_f32_metal_(a + row * arguments.a_stride, index) *
                          as_type<float>(nk_ue4m3_to_f32_metal_(a_scales[row * arguments.a_scales_stride + block]))
                    : 0;
            b_slab[offset][line] =
                column < arguments.column_count
                    ? nk_e2m1_load_f32_metal_(b + column * arguments.b_stride, index) *
                          as_type<float>(nk_ue4m3_to_f32_metal_(b_scales[column * arguments.b_scales_stride + block]))
                    : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nk_dots_update_slab_f32_metal_(nk_dots_metric_dot_k, arguments, shared, thread_index, accumulators,
                                       unused_norm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    position.first_row = first_row, position.first_column = first_column;
    position.output_scale = 1, position.norm_scale = 1;
    bool const row_line = thread_index < nk_dots_tile_metal_k;
    position.row_norm = row_line ? as_type<uint>(unused_norm) : 0,
    position.column_norm = row_line ? 0 : as_type<uint>(unused_norm);
}

void nk_dots_tile_nvfp4_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                               threadgroup nk_dots_shared_nvfp4_metal_t &shared,
                               thread nk_dots_piece_metal_t const &piece, uint group, uint thread_index, uint simdgroup,
                               uint lane) {
    float accumulators[4][4] = {};
    nk_dots_tile_position_t position;
    nk_dots_tile_mainloop_nvfp4_metal_(shared, metric, arguments, piece, accumulators, position, thread_index,
                                       simdgroup, lane);
    uint const first_row = position.first_row, first_column = position.first_column;
    if (device uchar *slot = nk_dots_piece_slot_metal_(
            arguments, piece, group, nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, 8))) {
        nk_dots_tile_store_slot_wide_metal_<nk::e2m1x2_t>(slot, arguments, nullptr, piece, first_row, first_column,
                                                          thread_index, accumulators);
        return;
    }
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    if (!nk_dots_tensor_factor_unit_metal_(factor))
        for (uint row_step = 0; row_step != 4; ++row_step)
            for (uint column_step = 0; column_step != 4; ++column_step)
                accumulators[row_step][column_step] = nk_dots_wide_times_metal_(
                    {float2(accumulators[row_step][column_step], 0), 0}, factor);
    nk_dots_store_tile_f32_metal_(metric, arguments, shared, first_row, first_column, thread_index, accumulators);
}

nk_define_dots_tile_metal_(dot, mxfp8e4m3, metal, nk_dots_tile_mxfp8e4m3_metal_)
nk_define_dots_tile_metal_(dot, mxfp8e5m2, metal, nk_dots_tile_mxfp8e5m2_metal_)
nk_define_dots_tile_metal_(dot, mxfp6e2m3, metal, nk_dots_tile_mxfp6e2m3_metal_)
nk_define_dots_tile_metal_(dot, mxfp6e3m2, metal, nk_dots_tile_mxfp6e3m2_metal_)
nk_define_dots_tile_metal_(dot, mxfp4, metal, nk_dots_tile_mxfp4_metal_)
nk_define_dots_tile_metal_(dot, nvfp4, metal, nk_dots_tile_nvfp4_metal_)

#pragma region Folds

/** The outputs @p index of a join walks at once over the cut tiles, 16 bytes of partials of
 *  @p partial_bytes each, as @c nk_dots_join_unit_simt_ finds them: their @p row , first @p column
 *  and @p lanes before the last column, the cell of the first in its tile, and the parts
 *  @p first_part to @p last_part whose pieces cut the tile; and whether the row exists at all. */
bool nk_dots_join_unit_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint partial_bytes, uint index,
                              thread uint &row, thread uint &column, thread uint &lanes, thread uint &cell,
                              thread uint &first_part, thread uint &last_part) {
    ulong const depth_slabs = arguments.depth_slabs, spread_blocks = arguments.spread_blocks;
    uint const tile_columns = arguments.tile_columns, cells = 16 / partial_bytes;
    uint const units = arguments.tile_rows * tile_columns / cells, tile = index / units;
    uint const quad_cell = index % units * cells;
    ulong const spread_slabs = ulong(arguments.tiles - arguments.whole_tiles) * depth_slabs;
    ulong const tile_first = tile * depth_slabs;
    nk_dots_piece_metal_t piece;
    nk_dots_band_tile_metal_(arguments, arguments.whole_tiles + tile, piece);
    cell = quad_cell, row = piece.first_row + quad_cell / tile_columns;
    column = piece.first_column + quad_cell % tile_columns;
    first_part = uint(((tile_first + 1) * spread_blocks - 1) / spread_slabs);
    last_part = uint(((tile_first + depth_slabs) * spread_blocks - 1) / spread_slabs);
    if (row >= arguments.rows_end || column >= arguments.column_count) return false;
    lanes = min(arguments.column_count - column, cells);
    return true;
}

/** Where part @p part of the parts up to @p last_part keeps the partial outputs of @p partial_bytes
 *  of its slot from @p cell on, as @c nk_dots_join_partials_simt_ finds them for a cut tile: only
 *  the last part ends the tile. */
inline device uchar const *nk_dots_join_partials_metal_(constant nk_dots_tile_arguments_metal_t &arguments,
                                                        uint partial_bytes, uint part, uint last_part, uint cell) {
    ulong const slot = 2 * ulong(part) + (part == last_part);
    return (device uchar const *)arguments.slots +
           slot * nk_dots_slot_bytes_metal_(arguments.tile_rows, arguments.tile_columns, partial_bytes) +
           cell * partial_bytes;
}

/** The groups of outputs, 16 bytes of partials of @p partial_bytes each, a join walks with a
 *  stride of its grid, those of the cut tiles, as @c nk_dots_join_units_simt_ counts them. */
inline uint nk_dots_join_units_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint partial_bytes) {
    return (arguments.tiles - arguments.whole_tiles) * arguments.tile_rows * arguments.tile_columns /
           (16 / partial_bytes);
}

/** Part @p part 's partial squared norm of the row, or for @p which 1 of the column, at @p place
 *  in a cut tile, as @c nk_dots_join_norm_simt_ finds it. */
inline uint nk_dots_join_norm_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint part, uint last_part,
                                     uint which, uint place) {
    uint const tile_rows = arguments.tile_rows;
    device uint const *norms = (device uint const *)nk_dots_join_partials_metal_(arguments, 4, part, last_part,
                                                                                 tile_rows * arguments.tile_columns);
    return norms[which * tile_rows + place];
}

/** Whether column @p column of row @p row lies inside the launch's band: every column, or those on
 *  and above the diagonal of a Gram matrix. */
inline bool nk_dots_join_inside_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint row, uint column) {
    return column < arguments.column_count && (!arguments.upper_triangle || column >= row);
}

/** Adds part after part the F32 partial dots the cut tiles left, as
 *  @c nk_dots_join_f32_simt_ does, so every run adds the same terms in the same order. */
void nk_dots_join_f32_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_index, uint stride) {
    uint const outputs = nk_dots_join_units_metal_(arguments, sizeof(uint));
    device float *c = (device float *)arguments.c;
    for (uint index = first_index; index < outputs; index += stride) {
        uint row, column, lanes, cell, first_part, last_part;
        if (!nk_dots_join_unit_metal_(arguments, sizeof(uint), index, row, column, lanes, cell, first_part, last_part))
            continue;
        float4 sums = float4(0);
        for (uint part = first_part; part <= last_part; ++part)
            sums += as_type<float4>(
                *(device uint4 const *)nk_dots_join_partials_metal_(arguments, 4, part, last_part, cell));
        for (uint lane = 0; lane != 4; ++lane)
            if (lane < lanes && nk_dots_join_inside_metal_(arguments, row, column + lane))
                c[row * arguments.c_stride + column + lane] = sums[lane];
    }
}

/** The exact block sum of output @p row, @p column over the whole depth, in the rescan @p format
 *  a cut piece marked it with. */
__attribute__((noinline)) nk_dot_wide_sum_t
nk_dots_recompute_wide_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint row, uint column, uint format) {
    uint const depth = arguments.depth;
    switch (format) {
    case nk_dots_wide_recompute_e4m3_metal_k:
        return nk_dots_exact_wide_ue8m0_metal_<nk::e4m3_t>(arguments, row, column, 0, depth);
    case nk_dots_wide_recompute_e5m2_metal_k:
        return nk_dots_exact_wide_ue8m0_metal_<nk::e5m2_t>(arguments, row, column, 0, depth);
    case nk_dots_wide_recompute_e2m3_metal_k:
        return nk_dots_exact_wide_ue8m0_metal_<nk::e2m3_t>(arguments, row, column, 0, depth);
    case nk_dots_wide_recompute_e3m2_metal_k:
        return nk_dots_exact_wide_ue8m0_metal_<nk::e3m2_t>(arguments, row, column, 0, depth);
    default: return nk_dots_exact_wide_ue8m0_metal_<nk::e2m1x2_t>(arguments, row, column, 0, depth);
    }
}

/** Adds part after part the wide partial dots the cut tiles of a block-scaled dtype left, and
 *  rounds each sum once into the F32 output, as @c nk_dots_join_wide_<vendor>_ does, a marked one
 *  recounted over the whole depth. */
void nk_dots_join_wide_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_index, uint stride) {
    uint const outputs = nk_dots_join_units_metal_(arguments, sizeof(uint2));
    device float *c = (device float *)arguments.c;
    float const a_tensor = nk_dots_tensor_scale_metal_(arguments.a_tensor_present, arguments.a_tensor_scale);
    float const b_tensor = nk_dots_tensor_scale_metal_(arguments.b_tensor_present, arguments.b_tensor_scale);
    nk_dots_tensor_factor_t const factor = nk_dots_tensor_factor_metal_(a_tensor, b_tensor);
    for (uint index = first_index; index < outputs; index += stride) {
        uint row, column, lanes, cell, first_part, last_part;
        if (!nk_dots_join_unit_metal_(arguments, sizeof(uint2), index, row, column, lanes, cell, first_part, last_part))
            continue;
        nk_dot_wide_sum_t totals[2] = {{float2(0), 0}, {float2(0), 0}};
        uint2 rescans = uint2(nk_dots_wide_recompute_none_metal_k);
        for (uint part = first_part; part <= last_part; ++part) {
            uint4 const partials = *(device uint4 const *)nk_dots_join_partials_metal_(arguments, sizeof(uint2), part,
                                                                                       last_part, cell);
            for (uint lane = 0; lane != 2; ++lane) {
                uint const mantissa = partials[2 * lane], exponent = partials[2 * lane + 1];
                bool const marked = exponent == nk_dots_wide_recompute_exponent_metal_k;
                rescans[lane] = marked ? mantissa : rescans[lane];
                nk_dots_wide_add_metal_(&totals[lane], marked ? 0.0f : as_type<float>(mantissa),
                                        as_type<int>(exponent));
            }
        }
        for (uint lane = 0; lane != 2; ++lane) {
            if (lane >= lanes || !nk_dots_join_inside_metal_(arguments, row, column + lane)) continue;
            nk_dot_wide_sum_t const total = rescans[lane] ? nk_dots_recompute_wide_metal_(arguments, row, column + lane,
                                                                                          rescans[lane])
                                                          : totals[lane];
            c[row * arguments.c_stride + column + lane] = nk_dots_tensor_factor_unit_metal_(factor)
                                                              ? as_type<float>(
                                                                    nk_dots_wide_bits_metal_(total.sum, total.exponent))
                                                              : nk_dots_wide_times_metal_(total, factor);
        }
    }
}

/** Adds the partial dots as @c nk_dots_join_f32_metal_ does, into the I32 or U32 output,
 *  wrapping as their tiles do. */
void nk_dots_join_u32_metal_(constant nk_dots_tile_arguments_metal_t &arguments, uint first_index, uint stride) {
    uint const outputs = nk_dots_join_units_metal_(arguments, sizeof(uint));
    device uint *c = (device uint *)arguments.c;
    for (uint index = first_index; index < outputs; index += stride) {
        uint row, column, lanes, cell, first_part, last_part;
        if (!nk_dots_join_unit_metal_(arguments, sizeof(uint), index, row, column, lanes, cell, first_part, last_part))
            continue;
        uint4 sums = uint4(0);
        for (uint part = first_part; part <= last_part; ++part)
            sums += *(device uint4 const *)nk_dots_join_partials_metal_(arguments, 4, part, last_part, cell);
        for (uint lane = 0; lane != 4; ++lane)
            if (lane < lanes && nk_dots_join_inside_metal_(arguments, row, column + lane))
                c[row * arguments.c_stride + column + lane] = sums[lane];
    }
}

/** The F32 squared norm of BF16 line @p address summed as @p norm , rescanned in fixed point when
 *  it nears F32's range, as @c nk_dots_line_norm_bf16_metal_ rescans a tile's. */
inline float nk_dots_join_norm_bf16_metal_(ulong address, uint depth, float norm) {
    return nk_dots_sumsq_in_range_bf16_metal_(norm, depth) ? norm : nk_dots_sumsq_fixed_bf16_metal_(address, depth);
}

/** Adds part after part the partial dots and squared norms the cut tiles of the @p metric left,
 *  norms read as the record's @c norm says, then writes the metric into the F32 output, zero on the
 *  diagonal of a Gram matrix, as @c nk_dots_join_metric_<vendor>_ does. BF16 rows whose norms near
 *  F32's range rescan as @c nk_dots_recompute_cells_bf16_metal_ does for a tile. */
void nk_dots_join_metric_metal_(nk_dots_metric_t metric, constant nk_dots_tile_arguments_metal_t &arguments,
                                uint first_index, uint stride) {
    uint const outputs = nk_dots_join_units_metal_(arguments, sizeof(uint)), depth = arguments.depth;
    bool const symmetric = arguments.upper_triangle != 0, bf16 = arguments.norm == nk_dots_norm_bf16_k;
    bool const real = bf16 || arguments.norm == nk_dots_norm_f32_k;
    device uint const *packed_norms = (device uint const *)((device uchar const *)arguments.b +
                                                            arguments.column_count * arguments.b_stride);
    device uint *c = (device uint *)arguments.c;
    for (uint index = first_index; index < outputs; index += stride) {
        uint row, column, lanes, cell, first_part, last_part;
        if (!nk_dots_join_unit_metal_(arguments, sizeof(uint), index, row, column, lanes, cell, first_part, last_part))
            continue;
        uint4 dots = uint4(0), column_norms = uint4(0);
        uint row_norm = 0;
        for (uint lane = 0; lane != 4; ++lane)
            if (!symmetric && lane < lanes) column_norms[lane] = packed_norms[column + lane];
        for (uint part = first_part; part <= last_part; ++part) {
            uint4 const words = *(device uint4 const *)nk_dots_join_partials_metal_(arguments, 4, part, last_part,
                                                                                    cell);
            uint const row_word = nk_dots_join_norm_metal_(arguments, part, last_part, 0,
                                                           cell / arguments.tile_columns);
            row_norm = real ? as_type<uint>(as_type<float>(row_norm) + as_type<float>(row_word)) : row_norm + row_word;
            for (uint lane = 0; lane != 4; ++lane) {
                dots[lane] = real ? as_type<uint>(as_type<float>(dots[lane]) + as_type<float>(words[lane]))
                                  : dots[lane] + words[lane];
                // A packed norm is kept as packed, since adding zero flushes a subnormal
                if (!symmetric || lane >= lanes) continue;
                uint const column_word = nk_dots_join_norm_metal_(arguments, part, last_part, 1,
                                                                  (cell + lane) % arguments.tile_columns);
                column_norms[lane] = real ? as_type<uint>(as_type<float>(column_norms[lane]) +
                                                          as_type<float>(column_word))
                                          : column_norms[lane] + column_word;
            }
        }
        ulong const a_row = arguments.a + row * arguments.a_stride;
        if (bf16) row_norm = as_type<uint>(nk_dots_join_norm_bf16_metal_(a_row, depth, as_type<float>(row_norm)));
        for (uint lane = 0; lane != 4; ++lane) {
            uint const lane_column = column + lane;
            if (lane >= lanes || !nk_dots_join_inside_metal_(arguments, row, lane_column)) continue;
            ulong const b_row = arguments.b + lane_column * arguments.b_stride;
            uint column_norm = column_norms[lane];
            if (bf16 && symmetric)
                column_norm = as_type<uint>(nk_dots_join_norm_bf16_metal_(b_row, depth, as_type<float>(column_norm)));
            nk_dots_cell_metal_t const place = nk_dots_cell_metal_(arguments, row, lane_column);
            uint value;
            if (!real)
                value = nk_dots_output_integer_metal_(
                    metric, place,
                    arguments.norm == nk_dots_norm_i32_k ? long(as_type<int>(dots[lane])) : long(dots[lane]), row_norm,
                    column_norm);
            else if (bf16 && place == nk_dots_cell_off_diagonal_metal_k &&
                     !nk_dots_norms_in_range_bf16_metal_(as_type<float>(row_norm), as_type<float>(column_norm), depth))
                value = as_type<uint>(metric == nk_dots_metric_angular_k
                                          ? nk_angular_rescaled_bf16_metal_(a_row, b_row, depth)
                                          : nk_euclidean_rescaled_bf16_metal_(a_row, b_row, depth));
            else
                value = nk_dots_output_f32_metal_(metric, place, as_type<float>(dots[lane]), as_type<float>(row_norm),
                                                  as_type<float>(column_norm));
            c[row * arguments.c_stride + lane_column] = value;
        }
    }
}

/*  The folds of every capability's cut tiles, a second dispatch of the same command buffer, each
 *  thread walking groups of four outputs with a stride of the grid. */

kernel void nk_dots_join_f32_metal_kernel_(constant nk_dots_tile_arguments_metal_t &arguments [[buffer(0)]],
                                           uint index [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    nk_dots_join_f32_metal_(arguments, index, threads);
}

kernel void nk_dots_join_wide_metal_kernel_(constant nk_dots_tile_arguments_metal_t &arguments [[buffer(0)]],
                                            uint index [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    nk_dots_join_wide_metal_(arguments, index, threads);
}

kernel void nk_dots_join_u32_metal_kernel_(constant nk_dots_tile_arguments_metal_t &arguments [[buffer(0)]],
                                           uint index [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    nk_dots_join_u32_metal_(arguments, index, threads);
}

kernel void nk_angulars_join_metal_kernel_(constant nk_dots_tile_arguments_metal_t &arguments [[buffer(0)]],
                                           uint index [[thread_position_in_grid]], uint threads [[threads_per_grid]]) {
    nk_dots_join_metric_metal_(nk_dots_metric_angular_k, arguments, index, threads);
}

kernel void nk_euclideans_join_metal_kernel_(constant nk_dots_tile_arguments_metal_t &arguments [[buffer(0)]],
                                             uint index [[thread_position_in_grid]],
                                             uint threads [[threads_per_grid]]) {
    nk_dots_join_metric_metal_(nk_dots_metric_euclidean_k, arguments, index, threads);
}

#pragma endregion Folds
