/**
 *  @file include/numkong/attention/rvv.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Ragged attention for RISC-V CPUs with the RVV 1.0 vector extension.
 *
 *  @sa c/numkong/attention.h
 *
 *  Vector-length-agnostic backend: every loop strip-mines with @c __riscv_vsetvl, so there are no
 *  masks, no scalar tails, and no channel padding anywhere in the file. That is a deliberate
 *  divergence from the x86 backends, which zero-pad packed planes to multiples of 16 channels —
 *  here the packed K/V planes are raw and unpadded, and VLA strip-mining absorbs arbitrary depths
 *  and position counts, including odd ones, at full speed.
 *
 *  The panel structure matches the family design — per query row, KV is swept in panels with an
 *  exact online correction and a base-2 streaming softmax sharing the family's degree-7 polynomial
 *  from nk_f32_exp2_serial_. Score and accumulation loops keep operands at LMUL m1/m2 to leave
 *  register-group headroom; the softmax elementwise passes over the score row run wider at e32m4.
 *
 *  Storage mirrors <tt>dots/rvv.h</tt> economics: BF16 stays BF16 at rest and widens to F32 with a
 *  zero-extend + shift, through nk_bf16m1_to_f32m2_rvv_. E4M3 K/V converts once to BF16 at pack
 *  time — the conversion is lossless, 3 mantissa bits fit into 7, the packed plane stays 2 bytes
 *  per value, and the hot loops reuse the cheap BF16 shift loader instead of an in-loop gather.
 *  Only the unpacked query side keeps a 128-entry magnitude-LUT gather loader for E4M3.
 *
 *  The I8 path is exact: scores are true I32 integer dot-products — widening multiply and
 *  accumulate — the row maximum is taken over live columns only, and softmax weights quantize to U8
 *  as round(255 · 2^(s₂ − m₂)) with the vector exponent of each/rvv.h, which tracks the serial
 *  kernel's polynomial to within a unit in the last place. Outputs accumulate in place, so any
 *  depth runs on RVV.
 */
#ifndef NUMKONG_ATTENTION_RVV_H
#define NUMKONG_ATTENTION_RVV_H

#if NUMKONG_ARCH_RISCV64_
#if NUMKONG_ARCH_RISCV64_RVV_

#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`
#include "numkong/cast/rvv.h"         // `nk_bf16m1_to_f32m2_rvv_`, `nk_f32m2_to_bf16m1_rvv_`
#include "numkong/each/rvv.h"         // `nk_exp2_f32m4_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_rvv_k = 512,

    /** Keys of a backward register tile: four K and V rows of scalars against the block's
     *  rows, one F32 (m2) register group of them. */
    nk_attention_backward_keys_rvv_k = 4,
};

/** Widens @p vector_length raw scalars (BF16 or E4M3) to an F32 (m2) register group. */
NUMKONG_INLINE vfloat32m2_t nk_attention_load_bf16_f32m2_rvv_(void const *source, nk_size_t vector_length) {
    return nk_bf16m1_to_f32m2_rvv_(__riscv_vle16_v_u16m1((nk_u16_t const *)source, vector_length), vector_length);
}

NUMKONG_INLINE vfloat32m2_t nk_attention_load_e4m3_f32m2_rvv_(void const *source, nk_size_t vector_length) {
    // Sign-symmetric magnitude LUT, `cast/rvv.h`-style: 128 F32 bit patterns for bits 6:0,
    // the sign bit re-attached separately. Entry 0x7F is the E4M3FN NaN.
    static nk_u32_t const nk_e4m3_mag_to_f32_lut_[128] = {
        0x00000000, 0x3B000000, 0x3B800000, 0x3BC00000, 0x3C000000, 0x3C200000, 0x3C400000, 0x3C600000, /* [  0..  7] */
        0x3C800000, 0x3C900000, 0x3CA00000, 0x3CB00000, 0x3CC00000, 0x3CD00000, 0x3CE00000, 0x3CF00000, /* [  8.. 15] */
        0x3D000000, 0x3D100000, 0x3D200000, 0x3D300000, 0x3D400000, 0x3D500000, 0x3D600000, 0x3D700000, /* [ 16.. 23] */
        0x3D800000, 0x3D900000, 0x3DA00000, 0x3DB00000, 0x3DC00000, 0x3DD00000, 0x3DE00000, 0x3DF00000, /* [ 24.. 31] */
        0x3E000000, 0x3E100000, 0x3E200000, 0x3E300000, 0x3E400000, 0x3E500000, 0x3E600000, 0x3E700000, /* [ 32.. 39] */
        0x3E800000, 0x3E900000, 0x3EA00000, 0x3EB00000, 0x3EC00000, 0x3ED00000, 0x3EE00000, 0x3EF00000, /* [ 40.. 47] */
        0x3F000000, 0x3F100000, 0x3F200000, 0x3F300000, 0x3F400000, 0x3F500000, 0x3F600000, 0x3F700000, /* [ 48.. 55] */
        0x3F800000, 0x3F900000, 0x3FA00000, 0x3FB00000, 0x3FC00000, 0x3FD00000, 0x3FE00000, 0x3FF00000, /* [ 56.. 63] */
        0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000, 0x40600000, 0x40700000, /* [ 64.. 71] */
        0x40800000, 0x40900000, 0x40A00000, 0x40B00000, 0x40C00000, 0x40D00000, 0x40E00000, 0x40F00000, /* [ 72.. 79] */
        0x41000000, 0x41100000, 0x41200000, 0x41300000, 0x41400000, 0x41500000, 0x41600000, 0x41700000, /* [ 80.. 87] */
        0x41800000, 0x41900000, 0x41A00000, 0x41B00000, 0x41C00000, 0x41D00000, 0x41E00000, 0x41F00000, /* [ 88.. 95] */
        0x42000000, 0x42100000, 0x42200000, 0x42300000, 0x42400000, 0x42500000, 0x42600000, 0x42700000, /* [ 96..103] */
        0x42800000, 0x42900000, 0x42A00000, 0x42B00000, 0x42C00000, 0x42D00000, 0x42E00000, 0x42F00000, /* [104..111] */
        0x43000000, 0x43100000, 0x43200000, 0x43300000, 0x43400000, 0x43500000, 0x43600000, 0x43700000, /* [112..119] */
        0x43800000, 0x43900000, 0x43A00000, 0x43B00000, 0x43C00000, 0x43D00000, 0x43E00000, 0x7FC00000  /* [120..127] */
    };
    vuint8mf2_t raw_u8mf2 = __riscv_vle8_v_u8mf2((nk_u8_t const *)source, vector_length);
    vuint16m1_t offsets_u16m1 = __riscv_vsll_vx_u16m1(
        __riscv_vzext_vf2_u16m1(__riscv_vand_vx_u8mf2(raw_u8mf2, 0x7F, vector_length), vector_length), 2,
        vector_length);
    vuint32m2_t magnitude_u32m2 = __riscv_vluxei16_v_u32m2(nk_e4m3_mag_to_f32_lut_, offsets_u16m1, vector_length);
    vuint32m2_t sign_u32m2 = __riscv_vsll_vx_u32m2(
        __riscv_vzext_vf4_u32m2(__riscv_vand_vx_u8mf2(raw_u8mf2, 0x80, vector_length), vector_length), 24,
        vector_length);
    return __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vor_vv_u32m2(magnitude_u32m2, sign_u32m2, vector_length));
}

/** Repacks one row of @p count input scalars into the packed-plane representation. */
NUMKONG_INLINE void nk_attention_pack_row_bf16_rvv_(void const *source, void *destination, nk_size_t count) {
    nk_u16_t const *source_u16 = (nk_u16_t const *)source;
    nk_u16_t *destination_u16 = (nk_u16_t *)destination;
    for (nk_size_t channel_idx = 0, remaining = count, vector_length = 0; remaining > 0;
         remaining -= vector_length, channel_idx += vector_length) {
        vector_length = __riscv_vsetvl_e16m2(remaining);
        __riscv_vse16_v_u16m2(destination_u16 + channel_idx,
                              __riscv_vle16_v_u16m2(source_u16 + channel_idx, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_attention_pack_row_e4m3_rvv_(void const *source, void *destination, nk_size_t count) {
    // E4M3 → BF16 is lossless (3 mantissa bits into 7), so the RNE narrowing is an identity;
    // paying one LUT gather per value here keeps every hot-loop K/V load a two-op shift.
    nk_e4m3_t const *source_e4m3 = (nk_e4m3_t const *)source;
    nk_u16_t *destination_u16 = (nk_u16_t *)destination;
    for (nk_size_t channel_idx = 0, remaining = count, vector_length = 0; remaining > 0;
         remaining -= vector_length, channel_idx += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(remaining);
        vfloat32m2_t values_f32m2 = nk_attention_load_e4m3_f32m2_rvv_(source_e4m3 + channel_idx, vector_length);
        __riscv_vse16_v_u16m1(destination_u16 + channel_idx, nk_f32m2_to_bf16m1_rvv_(values_f32m2, vector_length),
                              vector_length);
    }
}

NUMKONG_INLINE void nk_attention_pack_row_i8_rvv_(void const *source, void *destination, nk_size_t count) {
    nk_i8_t const *source_i8 = (nk_i8_t const *)source;
    nk_i8_t *destination_i8 = (nk_i8_t *)destination;
    for (nk_size_t channel_idx = 0, remaining = count, vector_length = 0; remaining > 0;
         remaining -= vector_length, channel_idx += vector_length) {
        vector_length = __riscv_vsetvl_e8m2(remaining);
        __riscv_vse8_v_i8m2(destination_i8 + channel_idx, __riscv_vle8_v_i8m2(source_i8 + channel_idx, vector_length),
                            vector_length);
    }
}

/** Bytes of a pack of raw unpadded planes, as VLA strip-mining needs no channel padding, of
 *  @p packed_element_bytes each. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_rvv_(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_size_t token_count, nk_size_t segment_count,
                                                     nk_size_t packed_element_bytes) {
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * packed_element_bytes);
}

/** BF16 packing core: repacks K and V rows into raw <tt>[key_value_head][position][channel]</tt> planes
 *  per segment, with no padding in either axis, each plane spanning the segment's slot with zero
 *  rows past its keys. Windows take plane offsets from the slots, so they run in any order. */
NUMKONG_INLINE void nk_attention_pack_bf16_rvv_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                nk_size_t key_value_head_count, nk_size_t depth,
                                                nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth * sizeof(nk_bf16_t), nk_cap_rvv_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth * sizeof(nk_bf16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * depth * sizeof(nk_bf16_t);
        char *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, depth * sizeof(nk_bf16_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, depth * sizeof(nk_bf16_t));
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_attention_pack_row_bf16_rvv_((char const *)keys + (position_first + position_idx) * key_stride +
                                                key_value_head_idx * depth * sizeof(nk_bf16_t),
                                            keys_plane + position_idx * depth * sizeof(nk_bf16_t), depth);
            nk_attention_pack_row_bf16_rvv_((char const *)values + (position_first + position_idx) * value_stride +
                                                key_value_head_idx * depth * sizeof(nk_bf16_t),
                                            values_plane + position_idx * depth * sizeof(nk_bf16_t), depth);
        }
    }
}

/** E4M3 packing core: repacks K and V rows into raw <tt>[key_value_head][position][channel]</tt> planes
 *  per segment, with no padding in either axis, each plane spanning the segment's slot with zero
 *  rows past its keys. Windows take plane offsets from the slots, so they run in any order. */
NUMKONG_INLINE void nk_attention_pack_e4m3_rvv_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                nk_size_t key_value_head_count, nk_size_t depth,
                                                nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth * sizeof(nk_bf16_t), nk_cap_rvv_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth * sizeof(nk_bf16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * depth * sizeof(nk_bf16_t);
        char *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, depth * sizeof(nk_bf16_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, depth * sizeof(nk_bf16_t));
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_attention_pack_row_e4m3_rvv_((char const *)keys + (position_first + position_idx) * key_stride +
                                                key_value_head_idx * depth * sizeof(nk_e4m3_t),
                                            keys_plane + position_idx * depth * sizeof(nk_bf16_t), depth);
            nk_attention_pack_row_e4m3_rvv_((char const *)values + (position_first + position_idx) * value_stride +
                                                key_value_head_idx * depth * sizeof(nk_e4m3_t),
                                            values_plane + position_idx * depth * sizeof(nk_bf16_t), depth);
        }
    }
}

/** I8 packing core: repacks K and V rows into raw <tt>[key_value_head][position][channel]</tt> planes per
 *  segment, with no padding in either axis. Each window derives its plane offsets from
 *  @p key_lengths, so windows run in any order. */
NUMKONG_INLINE void nk_attention_pack_i8_rvv_(nk_i8_t const *keys, nk_i8_t const *values,
                                              nk_size_t key_value_head_count, nk_size_t depth,
                                              nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                              nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                              void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth * sizeof(nk_i8_t), nk_cap_rvv_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth * sizeof(nk_i8_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * depth * sizeof(nk_i8_t);
        char *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, depth * sizeof(nk_i8_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, depth * sizeof(nk_i8_t));
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_attention_pack_row_i8_rvv_((char const *)keys + (position_first + position_idx) * key_stride +
                                              key_value_head_idx * depth * sizeof(nk_i8_t),
                                          keys_plane + position_idx * depth * sizeof(nk_i8_t), depth);
            nk_attention_pack_row_i8_rvv_((char const *)values + (position_first + position_idx) * value_stride +
                                              key_value_head_idx * depth * sizeof(nk_i8_t),
                                          values_plane + position_idx * depth * sizeof(nk_i8_t), depth);
        }
    }
}

NUMKONG_INLINE void nk_attention_zero_row_rvv_(nk_f32_t *output_row, nk_size_t depth) {
    for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
         remaining -= vector_length, channel_idx += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(remaining);
        __riscv_vse32_v_f32m2(output_row + channel_idx, __riscv_vfmv_v_f_f32m2(0.0f, vector_length), vector_length);
    }
}

NUMKONG_INLINE void nk_attention_scale_row_rvv_(nk_f32_t *output_row, nk_size_t depth, nk_f32_t factor) {
    for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
         remaining -= vector_length, channel_idx += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(remaining);
        __riscv_vse32_v_f32m2(output_row + channel_idx,
                              __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(output_row + channel_idx, vector_length),
                                                     factor, vector_length),
                              vector_length);
    }
}

/** Panel max, online correction, output rescale and exp2 in place for one query row. */
NUMKONG_INLINE void nk_attention_softmax_panel_rvv_(nk_f32_t *scores, nk_size_t panel_length, nk_f32_t scale2,
                                                    nk_f32_t *output_row, nk_size_t depth, nk_f32_t *running_max2,
                                                    nk_f32_t *running_sum) {
    nk_size_t const vlmax4 = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t max_f32m4 = __riscv_vfmv_v_f_f32m4(NUMKONG_F32_MIN, vlmax4);
    for (nk_size_t position_idx = 0, remaining = panel_length, vector_length = 0; remaining > 0;
         remaining -= vector_length, position_idx += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(remaining);
        max_f32m4 = __riscv_vfmax_vv_f32m4_tu(
            max_f32m4, max_f32m4, __riscv_vle32_v_f32m4(scores + position_idx, vector_length), vector_length);
    }
    nk_f32_t const panel_max2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m4_f32m1(
                                    max_f32m4, __riscv_vfmv_v_f_f32m1(NUMKONG_F32_MIN, 1), vlmax4)) *
                                scale2;
    nk_f32_t const new_max2 = *running_max2 > panel_max2 ? *running_max2 : panel_max2;
    nk_f32_t const correction = nk_f32_exp2_serial_(*running_max2 - new_max2);
    *running_max2 = new_max2;
    nk_attention_scale_row_rvv_(output_row, depth, correction);

    vfloat32m4_t sum_f32m4 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax4);
    for (nk_size_t position_idx = 0, remaining = panel_length, vector_length = 0; remaining > 0;
         remaining -= vector_length, position_idx += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(remaining);
        vfloat32m4_t weights_f32m4 = nk_exp2_f32m4_rvv_(
            __riscv_vfsub_vf_f32m4(__riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(scores + position_idx, vector_length),
                                                          scale2, vector_length),
                                   new_max2, vector_length),
            vector_length);
        sum_f32m4 = __riscv_vfadd_vv_f32m4_tu(sum_f32m4, sum_f32m4, weights_f32m4, vector_length);
        __riscv_vse32_v_f32m4(scores + position_idx, weights_f32m4, vector_length);
    }
    nk_f32_t const panel_sum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m4_f32m1(sum_f32m4, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax4));
    *running_sum = *running_sum * correction + panel_sum;
}

/** Rounds the panel's @p count weights once to BF16, as the weighted values read BF16
 *  and MX attention. */
NUMKONG_INLINE void nk_attention_round_weights_bf16_rvv_(nk_f32_t *scores, nk_size_t count) {
    for (nk_size_t weight_index = 0, remaining = count, vector_length = 0; remaining > 0;
         remaining -= vector_length, weight_index += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(remaining);
        vfloat32m2_t const weights_f32m2 = __riscv_vle32_v_f32m2(scores + weight_index, vector_length);
        __riscv_vse32_v_f32m2(
            scores + weight_index,
            nk_bf16m1_to_f32m2_rvv_(nk_f32m2_to_bf16m1_rvv_(weights_f32m2, vector_length), vector_length),
            vector_length);
    }
}

/** Rounds the panel's @p count weights once to F16, as the weighted values read F16
 *  and E4M3 attention. */
NUMKONG_INLINE void nk_attention_round_weights_f16_rvv_(nk_f32_t *scores, nk_size_t count) {
    for (nk_size_t weight_index = 0, remaining = count, vector_length = 0; remaining > 0;
         remaining -= vector_length, weight_index += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(remaining);
        vfloat32m2_t const weights_f32m2 = __riscv_vle32_v_f32m2(scores + weight_index, vector_length);
        __riscv_vse32_v_f32m2(
            scores + weight_index,
            nk_f16m1_to_f32m2_rvv_(nk_f32m2_to_f16m1_rvv_(weights_f32m2, vector_length), vector_length), vector_length);
    }
}

/** Adds the panel's weights times its BF16 V rows into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_rvv_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                   nk_byte_t const *values_rows, nk_size_t panel_length,
                                                   nk_size_t depth, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_f32_t const weight = scores[position_idx];
        nk_byte_t const *values_row = values_rows + position_idx * plane_row_bytes;
        for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
             remaining -= vector_length, channel_idx += vector_length) {
            vector_length = __riscv_vsetvl_e32m2(remaining);
            __riscv_vse32_v_f32m2(
                output_row + channel_idx,
                __riscv_vfmacc_vf_f32m2(
                    __riscv_vle32_v_f32m2(output_row + channel_idx, vector_length), weight,
                    nk_attention_load_bf16_f32m2_rvv_(values_row + channel_idx * sizeof(nk_bf16_t), vector_length),
                    vector_length),
                vector_length);
        }
    }
}

/** Scores of one panel of BF16 keys against the BF16 query, one KV row at a time. */
NUMKONG_INLINE void nk_attention_scores_panel_bf16_rvv_(nk_byte_t const *query_source, nk_byte_t const *keys_rows,
                                                        nk_f32_t *scores, nk_size_t panel_length, nk_size_t depth,
                                                        nk_size_t plane_row_bytes) {
    nk_size_t const vlmax2 = __riscv_vsetvlmax_e32m2();
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_byte_t const *keys_row = keys_rows + position_idx * plane_row_bytes;
        vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax2);
        for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
             remaining -= vector_length, channel_idx += vector_length) {
            vector_length = __riscv_vsetvl_e32m2(remaining);
            accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(
                accumulator_f32m2,
                nk_attention_load_bf16_f32m2_rvv_(query_source + channel_idx * sizeof(nk_bf16_t), vector_length),
                nk_attention_load_bf16_f32m2_rvv_(keys_row + channel_idx * sizeof(nk_bf16_t), vector_length),
                vector_length);
        }
        scores[position_idx] = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax2));
    }
}

/** Scores of one panel of BF16 keys against the E4M3 query, one KV row at a time. */
NUMKONG_INLINE void nk_attention_scores_panel_e4m3_rvv_(nk_byte_t const *query_source, nk_byte_t const *keys_rows,
                                                        nk_f32_t *scores, nk_size_t panel_length, nk_size_t depth,
                                                        nk_size_t plane_row_bytes) {
    nk_size_t const vlmax2 = __riscv_vsetvlmax_e32m2();
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_byte_t const *keys_row = keys_rows + position_idx * plane_row_bytes;
        vfloat32m2_t accumulator_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax2);
        for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
             remaining -= vector_length, channel_idx += vector_length) {
            vector_length = __riscv_vsetvl_e32m2(remaining);
            accumulator_f32m2 = __riscv_vfmacc_vv_f32m2_tu(
                accumulator_f32m2,
                nk_attention_load_e4m3_f32m2_rvv_(query_source + channel_idx * sizeof(nk_e4m3_t), vector_length),
                nk_attention_load_bf16_f32m2_rvv_(keys_row + channel_idx * sizeof(nk_bf16_t), vector_length),
                vector_length);
        }
        scores[position_idx] = __riscv_vfmv_f_s_f32m1_f32(
            __riscv_vfredusum_vs_f32m2_f32m1(accumulator_f32m2, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax2));
    }
}

/** Adds the panels of one BF16 query row, keys from @p key_begin up to @p key_end, into
 *  @p output_row: scoring each panel into @p scores and rounding its weights once to BF16, with
 *  the online maximum and sum in @p running_max2 and @p running_sum. */
NUMKONG_INLINE void nk_attention_sweep_panels_bf16_rvv_(nk_byte_t const *query_source, nk_f32_t *scores,
                                                        nk_byte_t const *keys_plane, nk_byte_t const *values_plane,
                                                        nk_size_t key_begin, nk_size_t key_end, nk_size_t depth,
                                                        nk_size_t plane_row_bytes, nk_f32_t scale2,
                                                        nk_f32_t *running_max2, nk_f32_t *running_sum,
                                                        nk_f32_t *output_row) {
    nk_size_t const panel_width = nk_attention_panel_rvv_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_attention_scores_panel_bf16_rvv_(query_source, keys_plane + panel_start * plane_row_bytes, scores,
                                            panel_length, depth, plane_row_bytes);
        nk_attention_softmax_panel_rvv_(scores, panel_length, scale2, output_row, depth, running_max2, running_sum);
        nk_attention_round_weights_bf16_rvv_(scores, panel_length);
        nk_attention_weighted_sum_rvv_(output_row, scores, values_plane + panel_start * plane_row_bytes, panel_length,
                                       depth, plane_row_bytes);
    }
}

/** BF16 attention core over BF16 planes: per query row, panel-flash with an exact online
 *  correction; queries and K/V widen in-loop, softmax elementwise passes run at e32m4. */
NUMKONG_INLINE void nk_attention_packed_bf16_rvv_(                                                   //
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                           //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale,  //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const plane_row_bytes = depth * sizeof(nk_bf16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t scores[nk_attention_panel_rvv_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          (head_idx / head_group_size) * plane_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_byte_t const *query_source = (nk_byte_t const *)queries + (query_first + row_idx) * query_stride +
                                                head_idx * depth * sizeof(nk_bf16_t);
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_attention_zero_row_rvv_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;

                nk_attention_sweep_panels_bf16_rvv_(query_source, scores, keys_plane, values_plane, key_begin, key_end,
                                                    depth, plane_row_bytes, scale2, &running_max2, &running_sum,
                                                    output_row);

                nk_attention_scale_row_rvv_(output_row, depth, running_sum > 0 ? 1 / running_sum : 0.0f);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

/** Adds the panels of one E4M3 query row, keys from @p key_begin up to @p key_end, into
 *  @p output_row: scoring each panel into @p scores and rounding its weights once to F16, with
 *  the online maximum and sum in @p running_max2 and @p running_sum. */
NUMKONG_INLINE void nk_attention_sweep_panels_e4m3_rvv_(nk_byte_t const *query_source, nk_f32_t *scores,
                                                        nk_byte_t const *keys_plane, nk_byte_t const *values_plane,
                                                        nk_size_t key_begin, nk_size_t key_end, nk_size_t depth,
                                                        nk_size_t plane_row_bytes, nk_f32_t scale2,
                                                        nk_f32_t *running_max2, nk_f32_t *running_sum,
                                                        nk_f32_t *output_row) {
    nk_size_t const panel_width = nk_attention_panel_rvv_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_attention_scores_panel_e4m3_rvv_(query_source, keys_plane + panel_start * plane_row_bytes, scores,
                                            panel_length, depth, plane_row_bytes);
        nk_attention_softmax_panel_rvv_(scores, panel_length, scale2, output_row, depth, running_max2, running_sum);
        nk_attention_round_weights_f16_rvv_(scores, panel_length);
        nk_attention_weighted_sum_rvv_(output_row, scores, values_plane + panel_start * plane_row_bytes, panel_length,
                                       depth, plane_row_bytes);
    }
}

/** E4M3 attention core over BF16 planes: per query row, panel-flash with an exact online
 *  correction; queries and K/V widen in-loop, softmax elementwise passes run at e32m4. */
NUMKONG_INLINE void nk_attention_packed_e4m3_rvv_(                                                   //
    nk_e4m3_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                           //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale,  //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const plane_row_bytes = depth * sizeof(nk_bf16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t scores[nk_attention_panel_rvv_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          (head_idx / head_group_size) * plane_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_byte_t const *query_source = (nk_byte_t const *)queries + (query_first + row_idx) * query_stride +
                                                head_idx * depth * sizeof(nk_e4m3_t);
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_attention_zero_row_rvv_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;

                nk_attention_sweep_panels_e4m3_rvv_(query_source, scores, keys_plane, values_plane, key_begin, key_end,
                                                    depth, plane_row_bytes, scale2, &running_max2, &running_sum,
                                                    output_row);

                nk_attention_scale_row_rvv_(output_row, depth, running_sum > 0 ? 1 / running_sum : 0.0f);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

NUMKONG_INLINE void nk_attention_packed_i8_rvv_(                                                    //
    nk_i8_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,  //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                          //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_rvv_k;
    nk_size_t const vlmax4 = __riscv_vsetvlmax_e32m4();
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_i32_t scores[nk_attention_panel_rvv_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * depth;
            nk_i8_t const *keys_plane = (nk_i8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        (head_idx / head_group_size) * plane_bytes;
            nk_i8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_i8_t const *query_row = (nk_i8_t const *)((char const *)queries +
                                                             (query_first + row_idx) * query_stride) +
                                           head_idx * depth;
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
                     remaining -= vector_length, channel_idx += vector_length) {
                    vector_length = __riscv_vsetvl_e32m2(remaining);
                    __riscv_vse32_v_f32m2(output_row + channel_idx, __riscv_vfmv_v_f_f32m2(0.0f, vector_length),
                                          vector_length);
                }
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
                        nk_i8_t const *keys_row = keys_plane + (panel_start + position_idx) * depth;
                        vint32m4_t accumulator_i32m4 = __riscv_vmv_v_x_i32m4(0, vlmax4);
                        for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
                             remaining -= vector_length, channel_idx += vector_length) {
                            vector_length = __riscv_vsetvl_e8m1(remaining);
                            vint16m2_t product_i16m2 = __riscv_vwmul_vv_i16m2(
                                __riscv_vle8_v_i8m1(query_row + channel_idx, vector_length),
                                __riscv_vle8_v_i8m1(keys_row + channel_idx, vector_length), vector_length);
                            accumulator_i32m4 = __riscv_vwadd_wv_i32m4_tu(accumulator_i32m4, accumulator_i32m4,
                                                                          product_i16m2, vector_length);
                        }
                        scores[position_idx] = __riscv_vmv_x_s_i32m1_i32(
                            __riscv_vredsum_vs_i32m4_i32m1(accumulator_i32m4, __riscv_vmv_v_x_i32m1(0, 1), vlmax4));
                    }

                    vfloat32m4_t max_f32m4 = __riscv_vfmv_v_f_f32m4(NUMKONG_F32_MIN, vlmax4);
                    for (nk_size_t position_idx = 0, remaining = panel_length, vector_length = 0; remaining > 0;
                         remaining -= vector_length, position_idx += vector_length) {
                        vector_length = __riscv_vsetvl_e32m4(remaining);
                        vfloat32m4_t scaled_f32m4 = __riscv_vfmul_vf_f32m4(
                            __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4(scores + position_idx, vector_length),
                                                      vector_length),
                            scale2, vector_length);
                        max_f32m4 = __riscv_vfmax_vv_f32m4_tu(max_f32m4, max_f32m4, scaled_f32m4, vector_length);
                    }
                    nk_f32_t const panel_max2 = __riscv_vfmv_f_s_f32m1_f32(
                        __riscv_vfredmax_vs_f32m4_f32m1(max_f32m4, __riscv_vfmv_v_f_f32m1(NUMKONG_F32_MIN, 1), vlmax4));
                    nk_f32_t const new_max2 = running_max2 > panel_max2 ? running_max2 : panel_max2;
                    nk_f32_t const correction = nk_f32_exp2_serial_(running_max2 - new_max2);
                    running_max2 = new_max2;
                    for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
                         remaining -= vector_length, channel_idx += vector_length) {
                        vector_length = __riscv_vsetvl_e32m2(remaining);
                        __riscv_vse32_v_f32m2(
                            output_row + channel_idx,
                            __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(output_row + channel_idx, vector_length),
                                                   correction, vector_length),
                            vector_length);
                    }

                    vuint32m4_t sum_u32m4 = __riscv_vmv_v_x_u32m4(0, vlmax4);
                    for (nk_size_t position_idx = 0, remaining = panel_length, vector_length = 0; remaining > 0;
                         remaining -= vector_length, position_idx += vector_length) {
                        vector_length = __riscv_vsetvl_e32m4(remaining);
                        vfloat32m4_t weights_f32m4 = nk_exp2_f32m4_rvv_(
                            __riscv_vfsub_vf_f32m4(
                                __riscv_vfmul_vf_f32m4(
                                    __riscv_vfcvt_f_x_v_f32m4(
                                        __riscv_vle32_v_i32m4(scores + position_idx, vector_length), vector_length),
                                    scale2, vector_length),
                                new_max2, vector_length),
                            vector_length);
                        vuint32m4_t weights_u32m4 = __riscv_vfcvt_rtz_xu_f_v_u32m4(
                            __riscv_vfmadd_vf_f32m4(weights_f32m4, 255.0f, __riscv_vfmv_v_f_f32m4(0.5f, vector_length),
                                                    vector_length),
                            vector_length);
                        sum_u32m4 = __riscv_vadd_vv_u32m4_tu(sum_u32m4, sum_u32m4, weights_u32m4, vector_length);
                        __riscv_vse32_v_i32m4(scores + position_idx, __riscv_vreinterpret_v_u32m4_i32m4(weights_u32m4),
                                              vector_length);
                    }
                    nk_f32_t const panel_sum = (nk_f32_t)__riscv_vmv_x_s_u32m1_u32(
                        __riscv_vredsum_vs_u32m4_u32m1(sum_u32m4, __riscv_vmv_v_x_u32m1(0, 1), vlmax4));

                    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
                        if (scores[position_idx] == 0) continue;
                        nk_f32_t const weight = (nk_f32_t)scores[position_idx];
                        nk_i8_t const *values_row = values_plane + (panel_start + position_idx) * depth;
                        for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
                             remaining -= vector_length, channel_idx += vector_length) {
                            vector_length = __riscv_vsetvl_e32m2(remaining);
                            vfloat32m2_t value_f32m2 = __riscv_vfcvt_f_x_v_f32m2(
                                __riscv_vsext_vf4_i32m2(__riscv_vle8_v_i8mf2(values_row + channel_idx, vector_length),
                                                        vector_length),
                                vector_length);
                            __riscv_vse32_v_f32m2(
                                output_row + channel_idx,
                                __riscv_vfmacc_vf_f32m2(__riscv_vle32_v_f32m2(output_row + channel_idx, vector_length),
                                                        weight, value_f32m2, vector_length),
                                vector_length);
                        }
                    }
                    running_sum = running_sum * correction + panel_sum;
                }

                nk_f32_t const inverse_sum = running_sum > 0 ? 1 / running_sum : 0.0f;
                for (nk_size_t channel_idx = 0, remaining = depth, vector_length = 0; remaining > 0;
                     remaining -= vector_length, channel_idx += vector_length) {
                    vector_length = __riscv_vsetvl_e32m2(remaining);
                    __riscv_vse32_v_f32m2(
                        output_row + channel_idx,
                        __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(output_row + channel_idx, vector_length),
                                               inverse_sum, vector_length),
                        vector_length);
                }
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum / 255.0f);
            }
        }
    }
}

#if NUMKONG_TARGET_RVV
#if NUMKONG_FAMILY_ATTENTION

/** Appends rows to an RVV BF16 pack through the pack's row writer, after each segment's keys. */
NUMKONG_INLINE void nk_attention_append_bf16_rvv_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                  nk_u32_t const *append_counts, nk_size_t key_stride,
                                                  nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                  nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_pack_row_bf16_rvv_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                task.keys_plane + position * row_bytes, depth);
            nk_attention_pack_row_bf16_rvv_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                task.values_plane + position * row_bytes, depth);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Widens keys @p key_begin up to @p key_end into F32 rows of the depth. */
NUMKONG_INLINE void nk_attention_unpack_bf16_rvv_(nk_byte_t const *keys_head, nk_byte_t const *values_head,
                                                  nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                  nk_f32_t *keys, nk_f32_t *values) {
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t);
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_byte_t const *key_row = keys_head + position_index * row_bytes;
        nk_byte_t const *value_row = values_head + position_index * row_bytes;
        nk_size_t const first_value = (position_index - key_begin) * depth;
        for (nk_size_t channel_index = 0, vector_length; channel_index < depth; channel_index += vector_length) {
            vector_length = __riscv_vsetvl_e32m2(depth - channel_index);
            __riscv_vse32_v_f32m2(
                keys + first_value + channel_index,
                nk_attention_load_bf16_f32m2_rvv_(key_row + channel_index * sizeof(nk_bf16_t), vector_length),
                vector_length);
            __riscv_vse32_v_f32m2(
                values + first_value + channel_index,
                nk_attention_load_bf16_f32m2_rvv_(value_row + channel_index * sizeof(nk_bf16_t), vector_length),
                vector_length);
        }
    }
}

/** F32 values of one call: a panel of key and value rows, as the pack has no F32 fallback, then one
 *  block's Qᵀ, dOᵀ, Q and dO, one key tile's weights, a panel's score gradients and four values per
 *  row, a block being one F32 (m2) register group of rows. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_rvv_(nk_size_t depth) {
    nk_size_t const rows = __riscv_vsetvlmax_e32m2();
    return (2 * nk_attention_panel_rvv_k * depth +
            (4 * depth + nk_attention_backward_keys_rvv_k + nk_attention_panel_rvv_k + 4) * rows) *
           sizeof(nk_f32_t);
}

/** SIMD twin of @c nk_attention_backward_begin_serial_: zeroes the gradient rows of
 *  task @p task_index. */
NUMKONG_INLINE void nk_attention_backward_zero_rvv_(void const *key_value_packed, nk_f32_t *query_gradient,
                                                    nk_f32_t *key_gradient, nk_f32_t *value_gradient,
                                                    nk_size_t head_count, nk_size_t depth,
                                                    nk_u32_t const *query_offsets, nk_size_t query_gradient_stride,
                                                    nk_size_t key_value_gradient_stride, nk_size_t task_index) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    for (nk_size_t position_index = 0; position_index < key_lengths[segment_index]; position_index++) {
        nk_attention_zero_row_rvv_(key_gradient + first_gradient + position_index * gradient_stride_floats, depth);
        nk_attention_zero_row_rvv_(value_gradient + first_gradient + position_index * gradient_stride_floats, depth);
    }
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
        nk_attention_zero_row_rvv_(
            query_gradient + token * query_gradient_stride_floats + key_value_head_index * head_group_size * depth,
            head_group_size * depth);
}

/** Widens one BF16 query row into @p query_row and copies its F32 dO row into @p gradient_row, each
 *  also down one column of @p queries_transposed and @p gradients_transposed, @p rows apart, and
 *  returns D = dO · O against @p output_row. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_row_bf16_rvv_(nk_byte_t const *query_source,
                                                            nk_f32_t const *output_gradient_row,
                                                            nk_f32_t const *output_row, nk_size_t depth, nk_size_t rows,
                                                            nk_f32_t *query_row, nk_f32_t *gradient_row,
                                                            nk_f32_t *queries_transposed,
                                                            nk_f32_t *gradients_transposed) {
    nk_size_t const vlmax2 = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t dot_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, vlmax2);
    for (nk_size_t channel = 0, vector_length; channel < depth; channel += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(depth - channel);
        vfloat32m2_t const query_f32m2 = nk_attention_load_bf16_f32m2_rvv_(query_source + channel * sizeof(nk_bf16_t),
                                                                           vector_length);
        vfloat32m2_t const gradient_f32m2 = __riscv_vle32_v_f32m2(output_gradient_row + channel, vector_length);
        dot_f32m2 = __riscv_vfmacc_vv_f32m2_tu(
            dot_f32m2, gradient_f32m2, __riscv_vle32_v_f32m2(output_row + channel, vector_length), vector_length);
        __riscv_vse32_v_f32m2(query_row + channel, query_f32m2, vector_length);
        __riscv_vse32_v_f32m2(gradient_row + channel, gradient_f32m2, vector_length);
        __riscv_vsse32_v_f32m2(queries_transposed + channel * rows, rows * sizeof(nk_f32_t), query_f32m2,
                               vector_length);
        __riscv_vsse32_v_f32m2(gradients_transposed + channel * rows, rows * sizeof(nk_f32_t), gradient_f32m2,
                               vector_length);
    }
    return __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredusum_vs_f32m2_f32m1(dot_f32m2, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax2));
}

/** Zeroes the Q and dO rows of a block row that sees no key of the panel, and its columns of
 *  @p queries_transposed and @p gradients_transposed, @p rows apart. */
NUMKONG_INLINE void nk_attention_backward_dead_row_rvv_(nk_size_t depth, nk_size_t rows, nk_f32_t *query_row,
                                                        nk_f32_t *gradient_row, nk_f32_t *queries_transposed,
                                                        nk_f32_t *gradients_transposed) {
    for (nk_size_t channel = 0, vector_length; channel < depth; channel += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(depth - channel);
        vfloat32m2_t const zero_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, vector_length);
        __riscv_vse32_v_f32m2(query_row + channel, zero_f32m2, vector_length);
        __riscv_vse32_v_f32m2(gradient_row + channel, zero_f32m2, vector_length);
        __riscv_vsse32_v_f32m2(queries_transposed + channel * rows, rows * sizeof(nk_f32_t), zero_f32m2, vector_length);
        __riscv_vsse32_v_f32m2(gradients_transposed + channel * rows, rows * sizeof(nk_f32_t), zero_f32m2,
                               vector_length);
    }
}

/** Whether all @p count floats are finite; NaN and infinity alike fail. */
NUMKONG_INLINE int nk_attention_backward_finite_f32_rvv_(nk_f32_t const *values, nk_size_t count) {
    for (nk_size_t index = 0, vector_length; index < count; index += vector_length) {
        vector_length = __riscv_vsetvl_e32m8(count - index);
        vbool4_t const finite_b4 = __riscv_vmflt_vf_f32m8_b4(
            __riscv_vfabs_v_f32m8(__riscv_vle32_v_f32m8(values + index, vector_length), vector_length), NUMKONG_F32_INF,
            vector_length);
        if (__riscv_vcpop_m_b4(finite_b4, vector_length) != vector_length) return 0;
    }
    return 1;
}

/** The masked path's vector length: @p vector_length when the row whose band is
 *  @p visible_begin up to @p visible_end sees @p position, else zero, so a tail-undisturbed
 *  accumulation over it leaves its register as is. */
NUMKONG_INLINE nk_size_t nk_attention_backward_masked_length_rvv_(nk_i32_t visible_begin, nk_i32_t visible_end,
                                                                  nk_size_t position, nk_size_t vector_length) {
    return visible_begin <= (nk_i32_t)position && (nk_i32_t)position < visible_end ? vector_length : 0;
}

/** Stores the weights P and score gradients dS of the key at @p position for the first @p live_rows
 *  block rows, from their Sᵀ and dPᵀ lanes, and zeros up to the next multiple of 4 rows, which dQ
 *  reads four at a time. Rows outside whose band the key falls weigh zero, whatever the scores. */
NUMKONG_INLINE void nk_attention_backward_weights_f32m2_rvv_(vfloat32m2_t scores_f32m2, vfloat32m2_t products_f32m2,
                                                             nk_size_t position, nk_f32_t const *log_sum_exp2,
                                                             nk_f32_t const *row_dots, nk_i32_t const *visible_begin,
                                                             nk_i32_t const *visible_end, nk_f32_t scale,
                                                             nk_f32_t scale2, nk_size_t live_rows, nk_f32_t *weights,
                                                             nk_f32_t *score_gradients) {
    nk_size_t const stored_rows = nk_size_round_up_to_multiple_(live_rows, 4);
    vbool16_t const visible_b16 = __riscv_vmand_mm_b16(
        __riscv_vmsle_vx_i32m2_b16(__riscv_vle32_v_i32m2(visible_begin, stored_rows), (nk_i32_t)position, stored_rows),
        __riscv_vmsgt_vx_i32m2_b16(__riscv_vle32_v_i32m2(visible_end, stored_rows), (nk_i32_t)position, stored_rows),
        stored_rows);
    vfloat32m2_t const zero_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, stored_rows);
    vfloat32m2_t const exponent_f32m2 = __riscv_vfmsub_vf_f32m2(
        scores_f32m2, scale2, __riscv_vle32_v_f32m2(log_sum_exp2, live_rows), live_rows);
    // The family's 2ˣ runs at m4; the upper half of the group lies past the vector length
    vfloat32m2_t const weight_f32m2 = __riscv_vmerge_vvm_f32m2(
        zero_f32m2,
        __riscv_vget_v_f32m4_f32m2(
            nk_exp2_f32m4_rvv_(__riscv_vset_v_f32m2_f32m4(__riscv_vundefined_f32m4(), 0, exponent_f32m2), live_rows),
            0),
        visible_b16, stored_rows);
    vfloat32m2_t const gradient_f32m2 = __riscv_vfmul_vf_f32m2(
        __riscv_vfmul_vv_f32m2(
            weight_f32m2, __riscv_vfsub_vv_f32m2(products_f32m2, __riscv_vle32_v_f32m2(row_dots, live_rows), live_rows),
            live_rows),
        scale, live_rows);
    __riscv_vse32_v_f32m2(weights, weight_f32m2, stored_rows);
    __riscv_vse32_v_f32m2(score_gradients,
                          __riscv_vmerge_vvm_f32m2(zero_f32m2, gradient_f32m2, visible_b16, stored_rows), stored_rows);
}

/** Mantissas in [1, 2) of the elements of @p values_f32m2, signs kept, and their powers of two in
 *  @p exponents_i32m2, subnormals included, as @c nk_split_f32_serial_ splits one value; zero and
 *  non-finite elements are the caller's to mask. */
NUMKONG_INLINE vfloat32m2_t nk_attention_backward_split_f32m2_rvv_(vfloat32m2_t values_f32m2,
                                                                   vint32m2_t *exponents_i32m2,
                                                                   nk_size_t vector_length) {
    vuint32m2_t const bits_u32m2 = __riscv_vreinterpret_v_f32m2_u32m2(values_f32m2);
    vbool16_t const subnormal_b16 = __riscv_vmseq_vx_u32m2_b16(
        __riscv_vand_vx_u32m2(bits_u32m2, 0x7F800000u, vector_length), 0, vector_length);
    vuint32m2_t const wide_u32m2 = __riscv_vmerge_vvm_u32m2(
        bits_u32m2,
        __riscv_vreinterpret_v_f32m2_u32m2(__riscv_vfmul_vf_f32m2(values_f32m2, 16777216.0f, vector_length)),
        subnormal_b16, vector_length);
    vint32m2_t const biased_i32m2 = __riscv_vreinterpret_v_u32m2_i32m2(
        __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(wide_u32m2, 23, vector_length), 0xFF, vector_length));
    vint32m2_t const unbiased_i32m2 = __riscv_vsub_vx_i32m2(biased_i32m2, 127, vector_length);
    *exponents_i32m2 = __riscv_vsub_vx_i32m2_mu(subnormal_b16, unbiased_i32m2, unbiased_i32m2, 24, vector_length);
    return __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vor_vx_u32m2(
        __riscv_vand_vx_u32m2(wide_u32m2, 0x807FFFFFu, vector_length), 0x3F800000u, vector_length));
}

/** 2 to each element of @p exponents_i32m2, none above 127: normal down to 2⁻¹²⁶, subnormal down
 *  to 2⁻¹⁴⁹, and zero below. */
NUMKONG_INLINE vfloat32m2_t nk_attention_backward_power_i32m2_rvv_(vint32m2_t exponents_i32m2,
                                                                   nk_size_t vector_length) {
    vuint32m2_t const normal_u32m2 = __riscv_vsll_vx_u32m2(
        __riscv_vreinterpret_v_i32m2_u32m2(__riscv_vadd_vx_i32m2(exponents_i32m2, 127, vector_length)), 23,
        vector_length);
    vbool16_t const is_normal_b16 = __riscv_vmsge_vx_i32m2_b16(exponents_i32m2, -126, vector_length);
    vbool16_t const is_subnormal_b16 = __riscv_vmsge_vx_i32m2_b16(exponents_i32m2, -149, vector_length);
    vuint32m2_t const shifts_u32m2 = __riscv_vreinterpret_v_i32m2_u32m2(
        __riscv_vand_vx_i32m2(__riscv_vadd_vx_i32m2(exponents_i32m2, 149, vector_length), 31, vector_length));
    vuint32m2_t const subnormal_u32m2 = __riscv_vmerge_vvm_u32m2(
        __riscv_vmv_v_x_u32m2(0, vector_length),
        __riscv_vsll_vv_u32m2(__riscv_vmv_v_x_u32m2(1, vector_length), shifts_u32m2, vector_length), is_subnormal_b16,
        vector_length);
    return __riscv_vreinterpret_v_u32m2_f32m2(
        __riscv_vmerge_vvm_u32m2(subnormal_u32m2, normal_u32m2, is_normal_b16, vector_length));
}

/** Rebuilds in place the stored dS of @p live_rows block rows against one key whose entries
 *  overflowed through dP or D from finite dO, V and O: dO · (V − O) again, each term a mantissa
 *  product under the largest term's power of two, which @c nk_attention_backward_recentered_serial_
 *  restores with P and the scale. V halves with O, so V − O never overflows, and entries that meet
 *  a non-finite operand keep their IEEE result. Block row r is flat row @p block_first + r of the
 *  task's (head, row) grid, whose O rows begin at the @p output pointer. */
NUMKONG_INLINE void nk_attention_backward_recenter_rvv_(nk_f32_t *score_gradients, nk_f32_t const *weights,
                                                        nk_size_t live_rows, nk_f32_t const *gradient_rows,
                                                        nk_f32_t const *value_row, nk_f32_t const *output,
                                                        nk_size_t output_stride_floats, nk_size_t first_token,
                                                        nk_size_t first_head, nk_size_t row_count,
                                                        nk_size_t block_first, nk_size_t depth, nk_f32_t scale) {
    vbool16_t const finite_b16 = __riscv_vmflt_vf_f32m2_b16(
        __riscv_vfabs_v_f32m2(__riscv_vle32_v_f32m2(score_gradients, live_rows), live_rows), NUMKONG_F32_INF,
        live_rows);
    if (__riscv_vcpop_m_b16(finite_b16, live_rows) == live_rows) return;
    nk_i32_t const none = -(1 << 30);
    for (nk_size_t row = 0; row < live_rows; row++) {
        if (nk_f32_is_finite_serial_(score_gradients[row])) continue;
        nk_size_t const flat = block_first + row;
        nk_f32_t const *output_row = output + (first_token + flat % row_count) * output_stride_floats +
                                     (first_head + flat / row_count) * depth;
        nk_size_t non_finite = 0;
        vint32m1_t largest_i32m1 = __riscv_vmv_v_x_i32m1(none, 1);
        nk_size_t const lanes = __riscv_vsetvlmax_e32m2();
        for (int pass = 0; pass < 2; pass++) {
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = __riscv_vmv_x_s_i32m1_i32(largest_i32m1) - FLT_MAX_EXP / 2;
            vfloat32m2_t sum_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, lanes), compensation_f32m2 = sum_f32m2;
            for (nk_size_t channel = 0, vector_length; channel < depth; channel += vector_length) {
                vector_length = __riscv_vsetvl_e32m2(depth - channel);
                vfloat32m2_t const value_f32m2 = __riscv_vle32_v_f32m2(value_row + channel, vector_length);
                vfloat32m2_t const output_f32m2 = __riscv_vle32_v_f32m2(output_row + channel, vector_length);
                vfloat32m2_t const gradient_f32m2 = __riscv_vle32_v_f32m2(gradient_rows + row * depth + channel,
                                                                          vector_length);
                vfloat32m2_t const difference_f32m2 = __riscv_vfsub_vv_f32m2(
                    __riscv_vfmul_vf_f32m2(value_f32m2, 0.5f, vector_length),
                    __riscv_vfmul_vf_f32m2(output_f32m2, 0.5f, vector_length), vector_length);
                vint32m2_t gradient_exponents_i32m2, difference_exponents_i32m2;
                vfloat32m2_t const gradient_mantissas_f32m2 = nk_attention_backward_split_f32m2_rvv_(
                    gradient_f32m2, &gradient_exponents_i32m2, vector_length);
                vfloat32m2_t const difference_mantissas_f32m2 = nk_attention_backward_split_f32m2_rvv_(
                    difference_f32m2, &difference_exponents_i32m2, vector_length);
                vint32m2_t const terms_i32m2 = __riscv_vadd_vx_i32m2(
                    __riscv_vadd_vv_i32m2(gradient_exponents_i32m2, difference_exponents_i32m2, vector_length), 1,
                    vector_length);
                vbool16_t const nonzero_b16 = __riscv_vmand_mm_b16(
                    __riscv_vmfne_vf_f32m2_b16(gradient_f32m2, 0.0f, vector_length),
                    __riscv_vmfne_vf_f32m2_b16(difference_f32m2, 0.0f, vector_length), vector_length);
                non_finite += vector_length -
                              __riscv_vcpop_m_b16(
                                  __riscv_vmand_mm_b16(
                                      __riscv_vmflt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(gradient_f32m2, vector_length),
                                                                 NUMKONG_F32_INF, vector_length),
                                      __riscv_vmflt_vf_f32m2_b16(__riscv_vfabs_v_f32m2(difference_f32m2, vector_length),
                                                                 NUMKONG_F32_INF, vector_length),
                                      vector_length),
                                  vector_length);
                largest_i32m1 = __riscv_vredmax_vs_i32m2_i32m1_m(nonzero_b16, terms_i32m2, largest_i32m1,
                                                                 vector_length);
                if (!pass) continue;
                vfloat32m2_t const terms_f32m2 = __riscv_vfmul_vv_f32m2(
                    __riscv_vfmul_vv_f32m2(gradient_mantissas_f32m2, difference_mantissas_f32m2, vector_length),
                    nk_attention_backward_power_i32m2_rvv_(__riscv_vsub_vx_i32m2(terms_i32m2, base, vector_length),
                                                           vector_length),
                    vector_length);
                vfloat32m2_t const term_f32m2 = __riscv_vfmerge_vfm_f32m2(
                    terms_f32m2, 0.0f, __riscv_vmnot_m_b16(nonzero_b16, vector_length), vector_length);
                vfloat32m2_t const running_f32m2 = __riscv_vfadd_vv_f32m2_tu(sum_f32m2, sum_f32m2, term_f32m2,
                                                                             vector_length);
                vfloat32m2_t const recovered_f32m2 = __riscv_vfsub_vv_f32m2(running_f32m2, sum_f32m2, vector_length);
                compensation_f32m2 = __riscv_vfadd_vv_f32m2_tu(
                    compensation_f32m2, compensation_f32m2,
                    __riscv_vfadd_vv_f32m2(
                        __riscv_vfsub_vv_f32m2(sum_f32m2,
                                               __riscv_vfsub_vv_f32m2(running_f32m2, recovered_f32m2, vector_length),
                                               vector_length),
                        __riscv_vfsub_vv_f32m2(term_f32m2, recovered_f32m2, vector_length), vector_length),
                    vector_length);
                sum_f32m2 = running_f32m2;
            }
            if (non_finite) break;
            if (!pass) continue;
            for (nk_size_t half = lanes / 2; half != 0; half >>= 1) {
                vfloat32m2_t const other_sum_f32m2 = __riscv_vslidedown_vx_f32m2(sum_f32m2, half, half);
                vfloat32m2_t const other_compensation_f32m2 = __riscv_vslidedown_vx_f32m2(compensation_f32m2, half,
                                                                                          half);
                vfloat32m2_t const running_f32m2 = __riscv_vfadd_vv_f32m2(sum_f32m2, other_sum_f32m2, half);
                vfloat32m2_t const recovered_f32m2 = __riscv_vfsub_vv_f32m2(running_f32m2, sum_f32m2, half);
                compensation_f32m2 = __riscv_vfadd_vv_f32m2(
                    __riscv_vfadd_vv_f32m2(compensation_f32m2, other_compensation_f32m2, half),
                    __riscv_vfadd_vv_f32m2(
                        __riscv_vfsub_vv_f32m2(sum_f32m2, __riscv_vfsub_vv_f32m2(running_f32m2, recovered_f32m2, half),
                                               half),
                        __riscv_vfsub_vv_f32m2(other_sum_f32m2, recovered_f32m2, half), half),
                    half);
                sum_f32m2 = running_f32m2;
            }
            nk_f32_t const centered = __riscv_vfmv_f_s_f32m2_f32(sum_f32m2) +
                                      __riscv_vfmv_f_s_f32m2_f32(compensation_f32m2);
            score_gradients[row] = nk_attention_backward_recentered_serial_(score_gradients[row], centered, base,
                                                                            weights[row], scale);
        }
    }
}

/** One key tile of a backward block: Sᵀ and dPᵀ for four keys against the block's @p live_rows
 *  rows, their weights P and score gradients dS, then dV and dK of those keys over the rows. Keys
 *  past @p tile_live repeat the last live row; they are invisible to every row and never stored.
 *  Unless @p finite_rows, a row adds only to the keys it sees wherever some row misses a key. Each
 *  row's O for @c nk_attention_backward_recenter_rvv_ comes from @p output up to @p block_first. */
NUMKONG_INLINE void nk_attention_backward_tile_f32m2_rvv_(
    nk_f32_t const *keys, nk_f32_t const *values, nk_size_t tile_first, nk_size_t tile_live, nk_size_t key_first,
    nk_size_t depth, nk_size_t rows, nk_size_t live_rows, nk_f32_t const *queries_transposed,
    nk_f32_t const *gradients_transposed, nk_f32_t const *query_rows, nk_f32_t const *gradient_rows,
    nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_f32_t const *output, nk_size_t output_stride_floats, nk_size_t first_token, nk_size_t first_head,
    nk_size_t row_count, nk_size_t block_first, nk_f32_t scale, nk_f32_t scale2, nk_f32_t *weights,
    nk_f32_t *score_gradients, nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows,
    nk_size_t gradient_stride_floats, int finite_rows) {
    nk_f32_t const *key_rows[4], *value_rows[4];
    nk_f32_t *key_gradient_row[4], *value_gradient_row[4];
    for (nk_size_t key = 0; key < 4; key++) {
        nk_size_t const live_key = key < tile_live ? key : tile_live - 1;
        key_rows[key] = keys + (tile_first - key_first + live_key) * depth;
        value_rows[key] = values + (tile_first - key_first + live_key) * depth;
        key_gradient_row[key] = key_gradient_rows + (tile_first + live_key) * gradient_stride_floats;
        value_gradient_row[key] = value_gradient_rows + (tile_first + live_key) * gradient_stride_floats;
    }
    vfloat32m2_t scores0_f32m2 = __riscv_vfmv_v_f_f32m2(0.0f, live_rows), scores1_f32m2 = scores0_f32m2,
                 scores2_f32m2 = scores0_f32m2, scores3_f32m2 = scores0_f32m2;
    vfloat32m2_t products0_f32m2 = scores0_f32m2, products1_f32m2 = scores0_f32m2, products2_f32m2 = scores0_f32m2,
                 products3_f32m2 = scores0_f32m2;
    for (nk_size_t channel = 0; channel < depth; channel++) {
        vfloat32m2_t const queries_f32m2 = __riscv_vle32_v_f32m2(queries_transposed + channel * rows, live_rows);
        vfloat32m2_t const gradients_f32m2 = __riscv_vle32_v_f32m2(gradients_transposed + channel * rows, live_rows);
        scores0_f32m2 = __riscv_vfmacc_vf_f32m2(scores0_f32m2, key_rows[0][channel], queries_f32m2, live_rows);
        scores1_f32m2 = __riscv_vfmacc_vf_f32m2(scores1_f32m2, key_rows[1][channel], queries_f32m2, live_rows);
        scores2_f32m2 = __riscv_vfmacc_vf_f32m2(scores2_f32m2, key_rows[2][channel], queries_f32m2, live_rows);
        scores3_f32m2 = __riscv_vfmacc_vf_f32m2(scores3_f32m2, key_rows[3][channel], queries_f32m2, live_rows);
        products0_f32m2 = __riscv_vfmacc_vf_f32m2(products0_f32m2, value_rows[0][channel], gradients_f32m2, live_rows);
        products1_f32m2 = __riscv_vfmacc_vf_f32m2(products1_f32m2, value_rows[1][channel], gradients_f32m2, live_rows);
        products2_f32m2 = __riscv_vfmacc_vf_f32m2(products2_f32m2, value_rows[2][channel], gradients_f32m2, live_rows);
        products3_f32m2 = __riscv_vfmacc_vf_f32m2(products3_f32m2, value_rows[3][channel], gradients_f32m2, live_rows);
    }
    nk_f32_t *tile_score_gradients = score_gradients + (tile_first - key_first) * rows;
    // Dead keys read their own zero weights, so no path reads memory this call did not write
    nk_f32_t *key_score_gradients[4];
    for (nk_size_t key = 0; key < 4; key++)
        key_score_gradients[key] = key < tile_live ? tile_score_gradients + key * rows : weights + key * rows;
    nk_attention_backward_weights_f32m2_rvv_(scores0_f32m2, products0_f32m2, tile_first, log_sum_exp2, row_dots,
                                             visible_begin, visible_end, scale, scale2, live_rows, weights,
                                             key_score_gradients[0]);
    nk_attention_backward_weights_f32m2_rvv_(scores1_f32m2, products1_f32m2, tile_first + 1, log_sum_exp2, row_dots,
                                             visible_begin, visible_end, scale, scale2, live_rows, weights + rows,
                                             key_score_gradients[1]);
    nk_attention_backward_weights_f32m2_rvv_(scores2_f32m2, products2_f32m2, tile_first + 2, log_sum_exp2, row_dots,
                                             visible_begin, visible_end, scale, scale2, live_rows, weights + 2 * rows,
                                             key_score_gradients[2]);
    nk_attention_backward_weights_f32m2_rvv_(scores3_f32m2, products3_f32m2, tile_first + 3, log_sum_exp2, row_dots,
                                             visible_begin, visible_end, scale, scale2, live_rows, weights + 3 * rows,
                                             key_score_gradients[3]);
    for (nk_size_t key = 0; key < tile_live; key++)
        nk_attention_backward_recenter_rvv_(key_score_gradients[key], weights + key * rows, live_rows, gradient_rows,
                                            value_rows[key], output, output_stride_floats, first_token, first_head,
                                            row_count, block_first, depth, scale);
    // Zero weights of unseen keys times an infinite or NaN Q or dO would still be NaN
    int const masked = !finite_rows && !nk_attention_backward_covered_serial_(visible_begin, visible_end, live_rows,
                                                                              tile_first, tile_first + tile_live);
    for (nk_size_t channel = 0, vector_length; channel < depth; channel += vector_length) {
        vector_length = __riscv_vsetvl_e32m2(depth - channel);
        vfloat32m2_t value_gradients0_f32m2 = __riscv_vle32_v_f32m2(value_gradient_row[0] + channel, vector_length);
        vfloat32m2_t value_gradients1_f32m2 = __riscv_vle32_v_f32m2(value_gradient_row[1] + channel, vector_length);
        vfloat32m2_t value_gradients2_f32m2 = __riscv_vle32_v_f32m2(value_gradient_row[2] + channel, vector_length);
        vfloat32m2_t value_gradients3_f32m2 = __riscv_vle32_v_f32m2(value_gradient_row[3] + channel, vector_length);
        vfloat32m2_t key_gradients0_f32m2 = __riscv_vle32_v_f32m2(key_gradient_row[0] + channel, vector_length);
        vfloat32m2_t key_gradients1_f32m2 = __riscv_vle32_v_f32m2(key_gradient_row[1] + channel, vector_length);
        vfloat32m2_t key_gradients2_f32m2 = __riscv_vle32_v_f32m2(key_gradient_row[2] + channel, vector_length);
        vfloat32m2_t key_gradients3_f32m2 = __riscv_vle32_v_f32m2(key_gradient_row[3] + channel, vector_length);
        for (nk_size_t row = 0; masked && row < live_rows; row++) {
            vfloat32m2_t const gradient_f32m2 = __riscv_vle32_v_f32m2(gradient_rows + row * depth + channel,
                                                                      vector_length);
            vfloat32m2_t const query_f32m2 = __riscv_vle32_v_f32m2(query_rows + row * depth + channel, vector_length);
            nk_size_t const length0 = nk_attention_backward_masked_length_rvv_(visible_begin[row], visible_end[row],
                                                                               tile_first, vector_length);
            nk_size_t const length1 = nk_attention_backward_masked_length_rvv_(visible_begin[row], visible_end[row],
                                                                               tile_first + 1, vector_length);
            nk_size_t const length2 = nk_attention_backward_masked_length_rvv_(visible_begin[row], visible_end[row],
                                                                               tile_first + 2, vector_length);
            nk_size_t const length3 = nk_attention_backward_masked_length_rvv_(visible_begin[row], visible_end[row],
                                                                               tile_first + 3, vector_length);
            value_gradients0_f32m2 = __riscv_vfmacc_vf_f32m2_tu(value_gradients0_f32m2, weights[row], gradient_f32m2,
                                                                length0);
            value_gradients1_f32m2 = __riscv_vfmacc_vf_f32m2_tu(value_gradients1_f32m2, weights[rows + row],
                                                                gradient_f32m2, length1);
            value_gradients2_f32m2 = __riscv_vfmacc_vf_f32m2_tu(value_gradients2_f32m2, weights[2 * rows + row],
                                                                gradient_f32m2, length2);
            value_gradients3_f32m2 = __riscv_vfmacc_vf_f32m2_tu(value_gradients3_f32m2, weights[3 * rows + row],
                                                                gradient_f32m2, length3);
            key_gradients0_f32m2 = __riscv_vfmacc_vf_f32m2_tu(key_gradients0_f32m2, key_score_gradients[0][row],
                                                              query_f32m2, length0);
            key_gradients1_f32m2 = __riscv_vfmacc_vf_f32m2_tu(key_gradients1_f32m2, key_score_gradients[1][row],
                                                              query_f32m2, length1);
            key_gradients2_f32m2 = __riscv_vfmacc_vf_f32m2_tu(key_gradients2_f32m2, key_score_gradients[2][row],
                                                              query_f32m2, length2);
            key_gradients3_f32m2 = __riscv_vfmacc_vf_f32m2_tu(key_gradients3_f32m2, key_score_gradients[3][row],
                                                              query_f32m2, length3);
        }
        for (nk_size_t row = 0; !masked && row < live_rows; row++) {
            vfloat32m2_t const gradient_f32m2 = __riscv_vle32_v_f32m2(gradient_rows + row * depth + channel,
                                                                      vector_length);
            vfloat32m2_t const query_f32m2 = __riscv_vle32_v_f32m2(query_rows + row * depth + channel, vector_length);
            value_gradients0_f32m2 = __riscv_vfmacc_vf_f32m2(value_gradients0_f32m2, weights[row], gradient_f32m2,
                                                             vector_length);
            value_gradients1_f32m2 = __riscv_vfmacc_vf_f32m2(value_gradients1_f32m2, weights[rows + row],
                                                             gradient_f32m2, vector_length);
            value_gradients2_f32m2 = __riscv_vfmacc_vf_f32m2(value_gradients2_f32m2, weights[2 * rows + row],
                                                             gradient_f32m2, vector_length);
            value_gradients3_f32m2 = __riscv_vfmacc_vf_f32m2(value_gradients3_f32m2, weights[3 * rows + row],
                                                             gradient_f32m2, vector_length);
            key_gradients0_f32m2 = __riscv_vfmacc_vf_f32m2(key_gradients0_f32m2, key_score_gradients[0][row],
                                                           query_f32m2, vector_length);
            key_gradients1_f32m2 = __riscv_vfmacc_vf_f32m2(key_gradients1_f32m2, key_score_gradients[1][row],
                                                           query_f32m2, vector_length);
            key_gradients2_f32m2 = __riscv_vfmacc_vf_f32m2(key_gradients2_f32m2, key_score_gradients[2][row],
                                                           query_f32m2, vector_length);
            key_gradients3_f32m2 = __riscv_vfmacc_vf_f32m2(key_gradients3_f32m2, key_score_gradients[3][row],
                                                           query_f32m2, vector_length);
        }
        // Keys past the live ones share the last live key's rows, so they store nothing
        __riscv_vse32_v_f32m2(value_gradient_row[0] + channel, value_gradients0_f32m2, vector_length);
        __riscv_vse32_v_f32m2(key_gradient_row[0] + channel, key_gradients0_f32m2, vector_length);
        if (tile_live < 2) continue;
        __riscv_vse32_v_f32m2(value_gradient_row[1] + channel, value_gradients1_f32m2, vector_length);
        __riscv_vse32_v_f32m2(key_gradient_row[1] + channel, key_gradients1_f32m2, vector_length);
        if (tile_live < 3) continue;
        __riscv_vse32_v_f32m2(value_gradient_row[2] + channel, value_gradients2_f32m2, vector_length);
        __riscv_vse32_v_f32m2(key_gradient_row[2] + channel, key_gradients2_f32m2, vector_length);
        if (tile_live < 4) continue;
        __riscv_vse32_v_f32m2(value_gradient_row[3] + channel, value_gradients3_f32m2, vector_length);
        __riscv_vse32_v_f32m2(key_gradient_row[3] + channel, key_gradients3_f32m2, vector_length);
    }
}

/** dQ of four block rows, those of @p query_gradient_rows not null, over keys @p range_begin up to
 *  @p range_end: the staged score gradients of those rows, one scalar each, times F32 key rows, one
 *  F32 (m4) register group of channels at a time. Unless @p finite_keys, a row adds only the keys
 *  it sees wherever one of the four misses a key. */
NUMKONG_INLINE void nk_attention_backward_queries_f32m4_rvv_(nk_f32_t const *keys, nk_size_t key_first,
                                                             nk_size_t range_begin, nk_size_t range_end,
                                                             nk_size_t depth, nk_f32_t const *score_gradients,
                                                             nk_size_t rows, nk_i32_t const *visible_begin,
                                                             nk_i32_t const *visible_end, int finite_keys,
                                                             nk_f32_t *const query_gradient_rows[4]) {
    int masked = 0;
    for (nk_size_t row = 0; !finite_keys && row < 4; row++)
        masked |= query_gradient_rows[row] && !nk_attention_backward_covered_serial_(
                                                  visible_begin + row, visible_end + row, 1, range_begin, range_end);
    for (nk_size_t channel = 0, vector_length; channel < depth; channel += vector_length) {
        vector_length = __riscv_vsetvl_e32m4(depth - channel);
        vfloat32m4_t const zero_f32m4 = __riscv_vfmv_v_f_f32m4(0.0f, vector_length);
        vfloat32m4_t gradients0_f32m4 = query_gradient_rows[0]
                                            ? __riscv_vle32_v_f32m4(query_gradient_rows[0] + channel, vector_length)
                                            : zero_f32m4;
        vfloat32m4_t gradients1_f32m4 = query_gradient_rows[1]
                                            ? __riscv_vle32_v_f32m4(query_gradient_rows[1] + channel, vector_length)
                                            : zero_f32m4;
        vfloat32m4_t gradients2_f32m4 = query_gradient_rows[2]
                                            ? __riscv_vle32_v_f32m4(query_gradient_rows[2] + channel, vector_length)
                                            : zero_f32m4;
        vfloat32m4_t gradients3_f32m4 = query_gradient_rows[3]
                                            ? __riscv_vle32_v_f32m4(query_gradient_rows[3] + channel, vector_length)
                                            : zero_f32m4;
        for (nk_size_t position = range_begin; masked && position < range_end; position++) {
            vfloat32m4_t const key_f32m4 = __riscv_vle32_v_f32m4(keys + (position - key_first) * depth + channel,
                                                                 vector_length);
            nk_f32_t const *position_gradients = score_gradients + (position - key_first) * rows;
            gradients0_f32m4 = __riscv_vfmacc_vf_f32m4_tu(
                gradients0_f32m4, position_gradients[0], key_f32m4,
                nk_attention_backward_masked_length_rvv_(visible_begin[0], visible_end[0], position, vector_length));
            gradients1_f32m4 = __riscv_vfmacc_vf_f32m4_tu(
                gradients1_f32m4, position_gradients[1], key_f32m4,
                nk_attention_backward_masked_length_rvv_(visible_begin[1], visible_end[1], position, vector_length));
            gradients2_f32m4 = __riscv_vfmacc_vf_f32m4_tu(
                gradients2_f32m4, position_gradients[2], key_f32m4,
                nk_attention_backward_masked_length_rvv_(visible_begin[2], visible_end[2], position, vector_length));
            gradients3_f32m4 = __riscv_vfmacc_vf_f32m4_tu(
                gradients3_f32m4, position_gradients[3], key_f32m4,
                nk_attention_backward_masked_length_rvv_(visible_begin[3], visible_end[3], position, vector_length));
        }
        for (nk_size_t position = range_begin; !masked && position < range_end; position++) {
            vfloat32m4_t const key_f32m4 = __riscv_vle32_v_f32m4(keys + (position - key_first) * depth + channel,
                                                                 vector_length);
            nk_f32_t const *position_gradients = score_gradients + (position - key_first) * rows;
            gradients0_f32m4 = __riscv_vfmacc_vf_f32m4(gradients0_f32m4, position_gradients[0], key_f32m4,
                                                       vector_length);
            gradients1_f32m4 = __riscv_vfmacc_vf_f32m4(gradients1_f32m4, position_gradients[1], key_f32m4,
                                                       vector_length);
            gradients2_f32m4 = __riscv_vfmacc_vf_f32m4(gradients2_f32m4, position_gradients[2], key_f32m4,
                                                       vector_length);
            gradients3_f32m4 = __riscv_vfmacc_vf_f32m4(gradients3_f32m4, position_gradients[3], key_f32m4,
                                                       vector_length);
        }
        if (query_gradient_rows[0])
            __riscv_vse32_v_f32m4(query_gradient_rows[0] + channel, gradients0_f32m4, vector_length);
        if (query_gradient_rows[1])
            __riscv_vse32_v_f32m4(query_gradient_rows[1] + channel, gradients1_f32m4, vector_length);
        if (query_gradient_rows[2])
            __riscv_vse32_v_f32m4(query_gradient_rows[2] + channel, gradients2_f32m4, vector_length);
        if (query_gradient_rows[3])
            __riscv_vse32_v_f32m4(query_gradient_rows[3] + channel, gradients3_f32m4, vector_length);
    }
}

/**
 *  @brief BF16 attention backward of task @p task_index over keys @p key_begin up to @p key_end
 *      on RVV, whose F32 rows of the depth start at @p keys and @p values, adding into gradients
 *      zeroed by @c nk_attention_backward_zero_rvv_.
 *
 *  Blocks of one F32 (m2) register group of rows walk the task's heads and rows in order, each
 *  against key tiles of its band. Sᵀ and dPᵀ take key and value channels as scalars over transposed
 *  Q and dO, dV and dK add over the block's rows, and dQ adds over the staged score gradients of
 *  the whole range.
 */
NUMKONG_INLINE void nk_attention_backward_keys_f32_rvv_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *keys, nk_f32_t const *values,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_f32_t *scratch) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const position_count = key_lengths[segment_index];
    nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
    nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const rows = __riscv_vsetvlmax_e32m2();
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = queries_transposed + depth * rows;
    nk_f32_t *query_rows = gradients_transposed + depth * rows, *gradient_rows = query_rows + rows * depth;
    nk_f32_t *weights = gradient_rows + rows * depth;
    nk_f32_t *score_gradients = weights + nk_attention_backward_keys_rvv_k * rows;
    nk_f32_t *log_sum_exp2 = score_gradients + nk_attention_panel_rvv_k * rows;
    nk_f32_t *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_size_t const block_rows_total = head_group_size * row_count;
    int const finite_keys = nk_attention_backward_finite_f32_rvv_(keys, (key_end - key_begin) * depth);
    for (nk_size_t block_first = 0; block_first < block_rows_total; block_first += rows) {
        nk_size_t const live_rows = block_rows_total - block_first < rows ? block_rows_total - block_first : rows;
        nk_size_t range_begin = key_end, range_end = key_begin;
        for (nk_size_t row = 0; row < live_rows; row++) {
            nk_size_t visible_first, visible_last;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)((block_first + row) % row_count),
                                        position_count, &visible_first, &visible_last);
            if (visible_first < key_begin) visible_first = key_begin;
            if (visible_last > key_end) visible_last = key_end;
            if (visible_first < visible_last)
                range_begin = nk_min_of_two(range_begin, visible_first),
                range_end = nk_max_of_two(range_end, visible_last);
            else visible_first = visible_last = 0;
            visible_begin[row] = (nk_i32_t)visible_first, visible_end[row] = (nk_i32_t)visible_last;
        }
        // Rows past the live ones see nothing, as dQ reads the bands four rows at a time
        for (nk_size_t row = live_rows; row < nk_size_round_up_to_multiple_(live_rows, 4); row++)
            visible_begin[row] = 0, visible_end[row] = 0;
        if (range_begin >= range_end) continue;
        for (nk_size_t row = 0; row < live_rows; row++) {
            row_dots[row] = 0, log_sum_exp2[row] = 0;
            if (visible_begin[row] == visible_end[row]) {
                nk_attention_backward_dead_row_rvv_(depth, rows, query_rows + row * depth, gradient_rows + row * depth,
                                                    queries_transposed + row, gradients_transposed + row);
                continue;
            }
            nk_size_t const flat = block_first + row, row_index = flat % row_count;
            nk_size_t const head_index = key_value_head_index * head_group_size + flat / row_count;
            nk_size_t const token = query_offsets[segment_index] + row_index;
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            row_dots[row] = nk_attention_backward_row_bf16_rvv_(
                (nk_byte_t const *)queries + token * query_stride + head_index * depth * sizeof(nk_bf16_t),
                output_gradient + first_output, output + first_output, depth, rows, query_rows + row * depth,
                gradient_rows + row * depth, queries_transposed + row, gradients_transposed + row);
            log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
        }
        int const finite_rows = nk_attention_backward_finite_f32_rvv_(query_rows, live_rows * depth) &&
                                nk_attention_backward_finite_f32_rvv_(gradient_rows, live_rows * depth);
        for (nk_size_t tile_first = range_begin; tile_first < range_end;
             tile_first += nk_attention_backward_keys_rvv_k) {
            nk_size_t const tile_live = range_end - tile_first < nk_attention_backward_keys_rvv_k
                                            ? range_end - tile_first
                                            : nk_attention_backward_keys_rvv_k;
            nk_attention_backward_tile_f32m2_rvv_(
                keys, values, tile_first, tile_live, key_begin, depth, rows, live_rows, queries_transposed,
                gradients_transposed, query_rows, gradient_rows, log_sum_exp2, row_dots, visible_begin, visible_end,
                output, output_stride_floats, query_offsets[segment_index], key_value_head_index * head_group_size,
                row_count, block_first, scale, scale2, weights, score_gradients, key_gradient + first_gradient,
                value_gradient + first_gradient, gradient_stride_floats, finite_rows);
        }
        for (nk_size_t row = 0; row < live_rows; row += 4) {
            nk_f32_t *four_rows[4];
            for (nk_size_t lane = 0; lane < 4; lane++) {
                nk_size_t const flat = block_first + row + lane;
                // Rows past the live ones and rows seeing no key of the panel leave dQ untouched
                four_rows[lane] = row + lane < live_rows && visible_begin[row + lane] < visible_end[row + lane]
                                      ? query_gradient +
                                            (query_offsets[segment_index] + flat % row_count) *
                                                query_gradient_stride_floats +
                                            (key_value_head_index * head_group_size + flat / row_count) * depth
                                      : 0;
            }
            nk_attention_backward_queries_f32m4_rvv_(keys, key_begin, range_begin, range_end, depth,
                                                     score_gradients + row, rows, visible_begin + row,
                                                     visible_end + row, finite_keys, four_rows);
        }
    }
}

/** BF16 attention backward on RVV: per task, zeroes its gradient rows, then per 512-key panel
 *  widens the pack's BF16 rows into F32 rows at @p rows and runs
 *  @c nk_attention_backward_keys_f32_rvv_ over them, with the block scratch after them. */
NUMKONG_INLINE void nk_attention_backward_bf16_rvv_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_f32_t *keys = rows, *values = keys + nk_attention_panel_rvv_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_rvv_k * depth;
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const head_bytes = slot_positions * depth * sizeof(nk_bf16_t);
        nk_byte_t const *keys_head = payload_base + payload_offsets[segment_index] +
                                     task_index % key_value_head_count * head_bytes;
        nk_byte_t const *values_head = keys_head + key_value_head_count * head_bytes;
        nk_attention_backward_zero_rvv_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                        depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                        task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_rvv_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_rvv_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_rvv_k;
            nk_attention_unpack_bf16_rvv_(keys_head, values_head, depth, key_begin, key_end, keys, values);
            nk_attention_backward_keys_f32_rvv_(
                queries, key_value_packed, keys, values, output, output_gradient, log_sum_exp, query_gradient,
                key_gradient, value_gradient, head_count, depth, query_offsets, query_stride, output_stride,
                query_gradient_stride, key_value_gradient_stride, scale, band, task_index, key_begin, key_end, scratch);
        }
    }
}

/** @c nk_attention_append_bf16_rvv_ for E4M3, each value widened to BF16 as the pack does. */
NUMKONG_INLINE void nk_attention_append_e4m3_rvv_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                  nk_u32_t const *append_counts, nk_size_t key_stride,
                                                  nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                  nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_pack_row_e4m3_rvv_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                task.keys_plane + position * row_bytes, depth);
            nk_attention_pack_row_e4m3_rvv_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                task.values_plane + position * row_bytes, depth);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_rvv_ for I8. */
NUMKONG_INLINE void nk_attention_append_i8_rvv_(nk_i8_t const *keys, nk_i8_t const *values,
                                                nk_u32_t const *append_counts, nk_size_t key_stride,
                                                nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_i8_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_pack_row_i8_rvv_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_i8_t),
                task.keys_plane + position * row_bytes, depth);
            nk_attention_pack_row_i8_rvv_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_i8_t),
                task.values_plane + position * row_bytes, depth);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_rvv_(key_value_head_count, depth, token_count, segment_count, sizeof(nk_bf16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_rvv(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride,
                                                   nk_bf16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_bf16_rvv_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_bf16_t const *keys, nk_size_t key_stride,
                                                     nk_bf16_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_rvv_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_bf16_rvv_(keys, values, append_counts, key_stride, value_stride, key_value_packed, tasks_begin,
                                  tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_bf16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_rvv_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_bf16_rvv_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                  depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                  tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_rvv(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_rvv_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_rvv_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_rvv_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                    key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                    output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                    tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_rvv(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_rvv_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // E4M3 K/V packs as BF16
    bytes = nk_attention_pack_size_rvv_(key_value_head_count, depth, token_count, segment_count, sizeof(nk_bf16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_rvv(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride,
                                                   nk_e4m3_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_e4m3_rvv_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_e4m3_t const *keys, nk_size_t key_stride,
                                                     nk_e4m3_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_rvv_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_e4m3_rvv_(keys, values, append_counts, key_stride, value_stride, key_value_packed, tasks_begin,
                                  tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_e4m3_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_rvv_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    // queries load as E4M3 through a LUT gather, the packed K/V planes as BF16 through shifts
    nk_attention_packed_e4m3_rvv_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                  depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                  tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_size_t token_count, nk_size_t segment_count,
                                                      nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_rvv(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                         nk_size_t *depth, nk_size_t *segments,
                                                         nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                 nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                 nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                 nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                 nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_i8_rvv_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                              key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *append_counts, nk_size_t segment_count,
                                                   nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_rvv_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_i8_rvv_(keys, values, append_counts, key_stride, value_stride, key_value_packed, tasks_begin,
                                tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                             nk_size_t depth, nk_size_t query_token_count,
                                                             nk_size_t keys_before, nk_size_t keys_after,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                   nk_size_t depth, nk_u32_t const *query_offsets,
                                                   nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                   nk_size_t keys_after, nk_i8_t const *queries, nk_size_t query_stride,
                                                   void const *key_value_packed, nk_f32_t *output,
                                                   nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_rvv_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_i8_rvv_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count, depth,
                                query_offsets, query_stride, output_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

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
#endif // NUMKONG_ATTENTION_RVV_H
