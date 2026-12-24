/**
 *  @file include/numkong/attention/metal.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Ragged attention and rotary position embeddings on the SIMT cores of every Apple GPU.
 *
 *  @sa include/numkong/attention/metal.h, which embeds and launches this source
 *  @sa include/numkong/attention/cuda.cuh, the CUDA sibling
 *
 *  The pack keeps the serial header and directory, then each segment's K planes of every head and
 *  its V planes, rows of raw elements. An attention threadgroup takes a segment and a query head,
 *  and the rows of it the task window holds: four simdgroups share each row of a segment of up to
 *  four queries, other rows get a simdgroup each up to depth 256, and deeper heads make the serial
 *  kernel's two sweeps. The tiled @c apple9 and @c apple10 kernels build on the online softmax
 *  here, over 32-row tiles cut at multiples of 32 within each segment, so every window computes a
 *  row alike. I8 scores stay exact and their weights quantize to U8, as in the serial kernel.
 *
 *  NVFP4 planes keep each element times its block scale, exact in F16, and run the F16 path with
 *  both tensor scales in the score multiplier and the output normalization. MX planes keep each
 *  element rebased by its plane's largest finite block exponent less 31, exact in BF16, with the
 *  plane-exponent table past them, and run the BF16 path, each query row rebasing by its own. Rows
 *  on raw planes, rows past the window and rows whose multiplier is not a normal F32 take the exact
 *  path instead: a simdgroup sweeps their keys twice, adding each block's sum times its scales into
 *  a compensated pair, as the block-scaled dots tiles do.
 *
 *  The BF16 gradients recompute each weight from its row's log-sum-exp in the CUDA kernels' two
 *  passes over segments × K and V heads: a simdgroup per key sums dK and dV over the query rows of
 *  every head of its group, then a simdgroup per query row sums dQ over its keys. A threadgroup
 *  shares eight staged rows of the other side at a time and keeps its sums in registers up to
 *  depth 256, and every gradient sums in one order whatever the window. The tiled @c apple9 and
 *  @c apple10 gradients are FlashAttention-2's over 32-key and 32-row tiles, 128 gradient columns
 *  at a time, P, dS and dO entering their products in BF16.
 *
 *  Every kernel binds only its launch record, at buffer slot 0, and reads its operands through the
 *  GPU addresses that open it, so a caller holding its own heaps may fill the record directly.
 */

/** The launch record of a RoPE kernel, laid out as @c nk_attention_rope_arguments_metal_t, opening
 *  with the GPU addresses of the inputs, the cosine and sine tables, and the outputs. */
struct nk_attention_rope_arguments_metal_t {
    ulong x, cosine, sine, y;
    ulong rows, heads, depth, x_stride, y_stride;
};

static_assert(sizeof(nk_attention_rope_arguments_metal_t) == 72, "mirrors the C record in attention/metal.h");

/** Stamps the RoPE kernel of one dtype, the twin of @c nk_define_attention_rope_cuda_: a simdgroup
 *  per head rotates every pair of it as @c nk_attention_rope_f32_serial does, reading each element
 *  of @p element_bytes through @p load_and_convert and writing it through @p convert_and_store. */
#define nk_define_attention_rope_metal_(input_type, isa, load_and_convert, convert_and_store, element_bytes)        \
    kernel void nk_attention_rope_##input_type##_##isa##_kernel_(                                                   \
        constant nk_attention_rope_arguments_metal_t &arguments [[buffer(0)]],                                      \
        uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],                         \
        uint simdgroup [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {               \
        _Pragma("clang fp contract(off) reassociate(off)")                                                          \
            constant nk_attention_rope_arguments_metal_t &a = arguments;                                            \
        device uchar const *x = (device uchar const *)a.x;                                                          \
        device float const *cosine = (device float const *)a.cosine;                                                \
        device float const *sine = (device float const *)a.sine;                                                    \
        device uchar *y = (device uchar *)a.y;                                                                      \
        uint const half_depth = uint(a.depth / 2);                                                                  \
        ulong const heads = a.rows * a.heads, head_bytes = a.depth * element_bytes;                                 \
        for (ulong head = ulong(group) * 8 + simdgroup; head < heads; head += ulong(groups) * 8) {                  \
            ulong const row = head / a.heads, first = (head - row * a.heads) * head_bytes;                          \
            device uchar const *input = x + row * a.x_stride + first;                                               \
            device uchar *output = y + row * a.y_stride + first;                                                    \
            device float const *cosine_row = cosine + row * half_depth, *sine_row = sine + row * half_depth;        \
            for (uint pair = lane; pair < half_depth; pair += 32) {                                                 \
                float const low = load_and_convert(input, pair), high = load_and_convert(input, pair + half_depth); \
                float const c = cosine_row[pair], s = sine_row[pair];                                               \
                convert_and_store(output, pair, low * c - high * s);                                                \
                convert_and_store(output, pair + half_depth, low * s + high * c);                                   \
            }                                                                                                       \
        }                                                                                                           \
    }

nk_define_attention_rope_metal_(f32, metal, nk::f32_t::load, nk::f32_t::store, 4)
nk_define_attention_rope_metal_(bf16, metal, nk_bf16_load_f32_metal_, nk::bf16_t::store, 2)
nk_define_attention_rope_metal_(e4m3, metal, nk_e4m3_load_f32_metal_, nk::e4m3_t::store, 1)

/** The packed header, laid out as @c nk_attention_packed_header_t. */
struct nk_attention_packed_header_metal_t {
    uint key_value_head_count, depth, segments;
    float key_tensor_scale, value_tensor_scale;
    uint overflowed, append_ticket, mismatched, append_refused;
    uint reserved[5];
    ulong capability;
};

/** The launch record of the pack kernels, laid out as @c nk_attention_pack_arguments_metal_t. It
 *  opens with the GPU addresses of the keys, the values, the key offsets and lengths, the pack,
 *  both sides' block scales and both tensor scales. The key lengths are 0 when absent, with
 *  @c lengths_bytes 0, as are the block scales of formats without them and a tensor scale whose
 *  presence flag is 0. The directory kernels read neither the keys, the values nor their scales. */
struct nk_attention_pack_arguments_metal_t {
    ulong keys, values, key_offsets, key_lengths, packed, key_scales, value_scales, key_tensor_scale,
        value_tensor_scale;
    ulong key_value_head_count, depth, head_bytes, segments, key_stride, value_stride, tasks_begin, tasks_end;
    ulong key_bytes, value_bytes, packed_bytes, lengths_bytes, capability;
    ulong code_bytes, key_scales_stride, value_scales_stride, key_scales_bytes, value_scales_bytes;
    uint key_tensor_present, value_tensor_present;
};

static_assert(sizeof(nk_attention_pack_arguments_metal_t) == 224, "mirrors the C record in attention/metal.h");

/** The launch record of the attention kernels, laid out as @c nk_attention_arguments_metal_t. It
 *  opens with the GPU addresses of the queries, the pack, the outputs, the query offsets, the
 *  log-sum-exp rows, the split workspace, the query block scales and the query tensor scale. The
 *  log-sum-exp rows are 0 when absent, with @c log_sum_exp_bytes 0, the workspace when no split
 *  kernel runs, the block scales for formats without them, and the tensor scale when
 *  @c query_tensor_present is 0. @c head_bytes spans one head's key or value row in the planes. */
struct nk_attention_arguments_metal_t {
    ulong queries, packed, output, query_offsets, log_sum_exp, split, query_scales, query_tensor_scale;
    ulong heads, kv_heads, depth, query_tokens, query_stride, output_stride, keys_before, keys_after;
    ulong tasks_begin, tasks_end, packed_bytes, offsets_bytes, log_sum_exp_bytes, capability;
    float scale2;
    uint query_tensor_present;
    ulong query_scales_stride, head_bytes;
};

static_assert(sizeof(nk_attention_arguments_metal_t) == 200, "mirrors the C record in attention/metal.h");

/** The launch record of the backward kernels, laid out as the C record of the same name: the GPU
 *  addresses of the output, query, key and value gradients, then the attention record, whose own
 *  addresses give the queries, the pack, the outputs, the query offsets and the log-sum-exp rows,
 *  its split workspace and query scales staying 0, with its window over segments × K and V heads,
 *  then the gradients' own fields. */
struct nk_attention_backward_arguments_metal_t {
    ulong output_gradient, query_gradient, key_gradient, value_gradient;
    nk_attention_arguments_metal_t attention;
    ulong query_gradient_stride, key_value_gradient_stride, key_value_gradient_bytes;
    float scale;
};

static_assert(sizeof(nk_attention_backward_arguments_metal_t) == 264, "mirrors the C record in attention/metal.h");

/** The widest span of block exponents an MX plane or query row rebases across, a raw plane's entry,
 *  and the binades a rebase leaves above the largest block, as <tt>serial.h</tt> sets each of them. */
constant int nk_attention_plane_window_metal_k = 89, nk_attention_raw_plane_metal_k = -128,
             nk_attention_headroom_metal_k = 31;

/** Bytes from the start of a pack of @p segments segments to its payload: the header and the
 *  directory, padded as @c nk_attention_pack_directory_size_ pads it. */
inline ulong nk_attention_payload_offset_metal_(ulong segments) {
    return 64 + nk::round_up_to_multiple(segments * 8 + (2 * segments + 1) * 4, 64ul);
}

/** Keys of @p segment at pack time: its length, or its slot when the pack got no lengths. */
inline uint nk_attention_key_count_metal_(device uint const *key_offsets, device uint const *key_lengths,
                                          constant nk_attention_pack_arguments_metal_t &a, ulong segment) {
    return a.lengths_bytes ? key_lengths[segment] : key_offsets[segment + 1] - key_offsets[segment];
}

/** Writes the header, recording the packing capability, and the directory, one simdgroup walking
 *  the segments 32 at a time, each segment's planes past the slots before it, and returns the slot
 *  positions of every segment. */
inline ulong nk_attention_directory_metal_(device uint const *key_offsets, device uint const *key_lengths,
                                           device uchar *packed, constant nk_attention_pack_arguments_metal_t &a,
                                           uint lane) {
    ulong const payload_offset = nk_attention_payload_offset_metal_(a.segments);
    if (payload_offset > a.packed_bytes) return 0;
    for (ulong byte = 64 + lane; byte < payload_offset; byte += 32) packed[byte] = 0;
    simdgroup_barrier(mem_flags::mem_device);
    device nk_attention_packed_header_metal_t *header = (device nk_attention_packed_header_metal_t *)packed;
    if (!lane) {
        header->key_value_head_count = uint(a.key_value_head_count), header->depth = uint(a.depth);
        header->segments = uint(a.segments), header->capability = a.capability;
        header->key_tensor_scale = 0, header->value_tensor_scale = 0;
        header->overflowed = 0, header->append_ticket = 0, header->mismatched = 0, header->append_refused = 0;
        for (uint reserved = 0; reserved != 5; ++reserved) header->reserved[reserved] = 0;
    }
    device ulong *payload_offsets = (device ulong *)(packed + 64);
    device uint *offsets_copy = (device uint *)(payload_offsets + a.segments);
    device uint *lengths_copy = offsets_copy + a.segments + 1;
    ulong const unit_bytes = 2 * a.key_value_head_count * a.head_bytes;
    for (ulong segment = lane; segment < a.segments; segment += 32) {
        payload_offsets[segment] = ulong(key_offsets[segment] - key_offsets[0]) * unit_bytes;
        offsets_copy[segment] = key_offsets[segment];
        lengths_copy[segment] = nk_attention_key_count_metal_(key_offsets, key_lengths, a, segment);
    }
    if (!lane) offsets_copy[a.segments] = key_offsets[a.segments];
    return key_offsets[a.segments] - key_offsets[0];
}

kernel void nk_attention_directory_metal_kernel_(constant nk_attention_pack_arguments_metal_t &arguments [[buffer(0)]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    device uint const *key_offsets = (device uint const *)arguments.key_offsets;
    device uint const *key_lengths = (device uint const *)arguments.key_lengths;
    device uchar *packed = (device uchar *)arguments.packed;
    nk_attention_directory_metal_(key_offsets, key_lengths, packed, arguments, lane);
}

/** Rows an append takes for the segments from @p first up to @p end, which the threadgroup's 256
 *  threads sum together, each in @p partials once per simdgroup. */
inline ulong nk_attention_counts_between_metal_(device uint const *append_counts, ulong first, ulong end,
                                                uint thread_index, uint simdgroup, threadgroup uint *partials) {
    uint passed = 0;
    for (ulong other = first + thread_index; other < end; other += 256) passed += append_counts[other];
    passed = simd_sum(passed);
    if (simd_is_first()) partials[simdgroup] = passed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong keys = 0;
    for (uint other = 0; other < 8; ++other) keys += partials[other];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return keys;
}

/** Zeroes bytes @p begin up to @p end of @p bytes, the threadgroup together. */
inline void nk_attention_zero_bytes_metal_(device uchar *bytes, ulong begin, ulong end, uint thread_index) {
    for (ulong byte = begin + thread_index; byte < end; byte += 256) bytes[byte] = 0;
}

/** The offset in the pack of the K plane of @p head of @p segment, whose planes span its slot of
 *  @p slot positions past the slots before it, or 0 when its K and V planes run past the pack. */
inline ulong nk_attention_keys_offset_metal_(device uint const *key_offsets,
                                             constant nk_attention_pack_arguments_metal_t &a, ulong segment, ulong head,
                                             ulong slot) {
    ulong const keys_offset = nk_attention_payload_offset_metal_(a.segments) +
                              2 * ulong(key_offsets[segment] - key_offsets[0]) * a.key_value_head_count * a.head_bytes +
                              head * slot * a.head_bytes;
    if (keys_offset > a.packed_bytes ||
        (a.key_value_head_count + 1) * slot * a.head_bytes > a.packed_bytes - keys_offset)
        return 0;
    return keys_offset;
}

/** Copies @p rows rows of @p head_bytes from @p keys and @p values, @p key_stride and
 *  @p value_stride bytes apart, into the K and V planes from position @p position_first, with all
 *  of the threadgroup's threads. */
inline void nk_attention_copy_rows_metal_(device uchar const *keys, ulong key_stride, device uchar const *values,
                                          ulong value_stride, ulong rows, ulong head_bytes, ulong position_first,
                                          device uchar *keys_plane, device uchar *values_plane, uint thread_index) {
    for (ulong byte = thread_index; byte < rows * head_bytes; byte += 256) {
        ulong const row = byte / head_bytes, element = byte - row * head_bytes;
        keys_plane[position_first * head_bytes + byte] = keys[row * key_stride + element];
        values_plane[position_first * head_bytes + byte] = values[row * value_stride + element];
    }
}

/** Copies the K and V planes of every task of the window over segments × K and V heads, a
 *  threadgroup per task, each plane spanning its segment's slot with zero rows past its keys, at
 *  offsets the slots before it give, so windows run in any order. */
kernel void nk_attention_pack_metal_kernel_(constant nk_attention_pack_arguments_metal_t &arguments [[buffer(0)]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint groups [[threadgroups_per_grid]],
                                            uint thread_index [[thread_index_in_threadgroup]]) {
    device uchar const *keys = (device uchar const *)arguments.keys;
    device uchar const *values = (device uchar const *)arguments.values;
    device uint const *key_offsets = (device uint const *)arguments.key_offsets;
    device uint const *key_lengths = (device uint const *)arguments.key_lengths;
    device uchar *packed = (device uchar *)arguments.packed;
    ulong const row_bytes = arguments.key_value_head_count * arguments.head_bytes;
    for (ulong task = arguments.tasks_begin + group; task < arguments.tasks_end; task += groups) {
        ulong const segment = task / arguments.key_value_head_count, head = task % arguments.key_value_head_count;
        ulong const length = nk_attention_key_count_metal_(key_offsets, key_lengths, arguments, segment);
        ulong const start = key_offsets[segment], slot = key_offsets[segment + 1] - start;
        ulong const keys_offset = nk_attention_keys_offset_metal_(key_offsets, arguments, segment, head, slot);
        if (!keys_offset || length > slot) continue;
        if (length &&
            (row_bytes > arguments.key_bytes || row_bytes > arguments.value_bytes ||
             (arguments.key_stride && start + length - 1 > (arguments.key_bytes - row_bytes) / arguments.key_stride) ||
             (arguments.value_stride &&
              start + length - 1 > (arguments.value_bytes - row_bytes) / arguments.value_stride)))
            continue;
        ulong const plane_bytes = slot * arguments.head_bytes;
        device uchar *keys_plane = packed + keys_offset;
        device uchar *values_plane = keys_plane + arguments.key_value_head_count * plane_bytes;
        nk_attention_copy_rows_metal_(
            keys + start * arguments.key_stride + head * arguments.head_bytes, arguments.key_stride,
            values + start * arguments.value_stride + head * arguments.head_bytes, arguments.value_stride, length,
            arguments.head_bytes, 0, keys_plane, values_plane, thread_index);
        nk_attention_zero_bytes_metal_(keys_plane, length * arguments.head_bytes, plane_bytes, thread_index);
        nk_attention_zero_bytes_metal_(values_plane, length * arguments.head_bytes, plane_bytes, thread_index);
    }
}

/** Where task @p task of an append writes: its segment and K and V head, the rows the call holds
 *  for it in @p first_row, which @p segment_first and @p rows_before carry from the window's
 *  previous task, its stored keys in @p length and the rows it takes, up to its slot, in @p rows; 0
 *  when its planes run past the pack, else the offset of its K plane. */
inline ulong nk_attention_append_task_metal_(device uint const *append_counts, device uchar const *packed,
                                             constant nk_attention_pack_arguments_metal_t &a, ulong task,
                                             thread ulong &segment_first, thread ulong &rows_before,
                                             thread ulong &length, thread ulong &rows, thread ulong &slot,
                                             uint thread_index, uint simdgroup, threadgroup uint *partials) {
    device uint const *key_offsets = (device uint const *)(packed + 64 + a.segments * 8);
    device uint const *key_lengths = key_offsets + a.segments + 1;
    ulong const segment = task / a.key_value_head_count, head = task % a.key_value_head_count;
    rows_before += nk_attention_counts_between_metal_(append_counts, segment_first, segment, thread_index, simdgroup,
                                                      partials);
    segment_first = segment;
    length = key_lengths[segment], slot = key_offsets[segment + 1] - key_offsets[segment];
    if (length > slot) return 0;
    rows = min(ulong(append_counts[segment]), slot - length);
    return nk_attention_keys_offset_metal_(key_offsets, a, segment, head, slot);
}

/** Ends an append: the window's last threadgroup to take the header's ticket advances the stored
 *  lengths of its whole segments by the rows written, sets the @c overflowed word when a slot
 *  clipped @p append_counts, and resets the ticket for the next append into the pack. */
inline void nk_attention_append_finish_metal_(device uint const *append_counts, device uchar *packed,
                                              constant nk_attention_pack_arguments_metal_t &a, uint groups,
                                              uint thread_index, threadgroup uint *ticket) {
    device nk_attention_packed_header_metal_t *header = (device nk_attention_packed_header_metal_t *)packed;
    device atomic_uint *append_ticket = (device atomic_uint *)&header->append_ticket;
    threadgroup_barrier(mem_flags::mem_device);
    if (!thread_index) {
        // Metal atomics are relaxed, so device fences order planes and lengths around the ticket
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        *ticket = atomic_fetch_add_explicit(append_ticket, 1u, memory_order_relaxed);
        if (*ticket == groups - 1)
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*ticket != groups - 1) return;
    device uint const *key_offsets = (device uint const *)(packed + 64 + a.segments * 8);
    device uint *key_lengths = (device uint *)(key_offsets + a.segments + 1);
    for (ulong segment = a.tasks_begin / a.key_value_head_count + thread_index;
         segment < a.tasks_end / a.key_value_head_count; segment += 256) {
        ulong const length = key_lengths[segment], slot = key_offsets[segment + 1] - key_offsets[segment];
        ulong const rows = min(ulong(append_counts[segment]), slot - min(length, slot));
        key_lengths[segment] = uint(length + rows);
        if (rows != append_counts[segment]) header->overflowed = 1;
    }
    if (!thread_index) atomic_store_explicit(append_ticket, 0u, memory_order_relaxed);
}

/** Appends to the planes @c nk_attention_pack_metal_kernel_ lays out, a threadgroup per task of the
 *  window's whole segments: segment s takes the call's next @c append_counts[s] rows after its
 *  keys, up to its slot, and the last threadgroup to finish advances the stored lengths. */
kernel void nk_attention_append_metal_kernel_(constant nk_attention_pack_arguments_metal_t &arguments [[buffer(0)]],
                                              uint group [[threadgroup_position_in_grid]],
                                              uint groups [[threadgroups_per_grid]],
                                              uint thread_index [[thread_index_in_threadgroup]],
                                              uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    device uchar const *keys = (device uchar const *)arguments.keys;
    device uchar const *values = (device uchar const *)arguments.values;
    device uint const *append_counts = (device uint const *)arguments.key_lengths;
    device uchar *packed = (device uchar *)arguments.packed;
    threadgroup uint partials[8];
    ulong segment_first = 0, rows_before = 0;
    for (ulong task = arguments.tasks_begin + group; task < arguments.tasks_end; task += groups) {
        ulong length, rows, slot;
        ulong const keys_offset = nk_attention_append_task_metal_(append_counts, packed, arguments, task, segment_first,
                                                                  rows_before, length, rows, slot, thread_index,
                                                                  simdgroup, partials);
        ulong const head = task % arguments.key_value_head_count,
                    row_bytes = arguments.key_value_head_count * arguments.head_bytes;
        if (!keys_offset ||
            (rows && (row_bytes > arguments.key_bytes || row_bytes > arguments.value_bytes ||
                      (arguments.key_stride &&
                       rows_before + rows - 1 > (arguments.key_bytes - row_bytes) / arguments.key_stride) ||
                      (arguments.value_stride &&
                       rows_before + rows - 1 > (arguments.value_bytes - row_bytes) / arguments.value_stride))))
            continue;
        device uchar *keys_plane = packed + keys_offset;
        nk_attention_copy_rows_metal_(
            keys + rows_before * arguments.key_stride + head * arguments.head_bytes, arguments.key_stride,
            values + rows_before * arguments.value_stride + head * arguments.head_bytes, arguments.value_stride, rows,
            arguments.head_bytes, length, keys_plane,
            keys_plane + arguments.key_value_head_count * slot * arguments.head_bytes, thread_index);
    }
    nk_attention_append_finish_metal_(append_counts, packed, arguments, groups, thread_index, partials);
}

/** The plane-exponent entry of UE8M0 codes whose finite ones span @p low to @p high: their largest
 *  exponent, 0 when none is finite, or the raw entry past the window, as <tt>serial.h</tt> writes it. */
inline int nk_attention_plane_entry_metal_(uint low, uint high) {
    if (low > high) return 0;
    return int(high - low) > nk_attention_plane_window_metal_k ? nk_attention_raw_plane_metal_k : int(high) - 127;
}

inline int nk_attention_plane_base_ue4m3_metal_(int) { return 0; }

/** MX planes rebase their scale codes by their entry less 31, and raw planes keep them as is. */
inline int nk_attention_plane_base_ue8m0_metal_(int entry) {
    return entry == nk_attention_raw_plane_metal_k ? 0 : entry - nk_attention_headroom_metal_k;
}

/** Widens @p low to @p high over UE8M0 @p code at @p scale: zero codes add nothing, and a NaN one
 *  spans every binade, so its plane goes raw. */
inline void nk_attention_span_ue8m0_metal_(uint code, uint scale, thread uint &low, thread uint &high) {
    if (code == 255) low = 0, high = 255;
    else if (code != 0) low = min(low, scale), high = max(high, scale);
}

/** The plane-exponent entry of a plane once @p positions rows of @p blocks UE8M0 codes,
 *  @p scales_stride bytes apart, join the @p kept rows it holds at entry @p stored, the threadgroup
 *  together, as @c nk_attention_plane_exponent_ue8m0_ finds it over all of them. */
inline int nk_attention_plane_exponent_ue8m0_metal_(device uchar const *scales, ulong scales_stride, ulong positions,
                                                    ulong blocks, device uchar const *plane, ulong kept, int stored,
                                                    constant nk_attention_pack_arguments_metal_t &a, uint thread_index,
                                                    uint simdgroup, threadgroup uint *partials) {
    uint low = 255, high = 0;
    for (ulong cell = thread_index; cell < positions * blocks; cell += 256) {
        uint const code = scales[cell / blocks * scales_stride + cell % blocks];
        nk_attention_span_ue8m0_metal_(code, code, low, high);
    }
    int const stored_base = nk_attention_plane_base_ue8m0_metal_(stored);
    ulong const block_bytes = a.head_bytes / blocks;
    for (ulong cell = thread_index; cell < kept * blocks; cell += 256) {
        uint const code = plane[cell / blocks * a.head_bytes + (cell % blocks + 1) * block_bytes - 1];
        uint const scale = uint(int(code) + stored_base);
        nk_attention_span_ue8m0_metal_(code, scale, low, high);
    }
    low = simd_min(low), high = simd_max(high);
    if (simd_is_first()) partials[simdgroup] = low, partials[8 + simdgroup] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint other = 0; other < 8; ++other) low = min(low, partials[other]), high = max(high, partials[8 + other]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return nk_attention_plane_entry_metal_(low, high);
}

/** @c nk_attention_directory_metal_ for MX planes, zeroing the plane-exponent table's padding. */
inline void nk_attention_directory_ue8m0_metal_(device uint const *key_offsets, device uint const *key_lengths,
                                                device uchar *packed, constant nk_attention_pack_arguments_metal_t &a,
                                                uint lane) {
    ulong const slots = nk_attention_directory_metal_(key_offsets, key_lengths, packed, a, lane);
    ulong const payload_offset = nk_attention_payload_offset_metal_(a.segments);
    if (payload_offset > a.packed_bytes) return;
    ulong const plane_exponents = payload_offset + 2 * slots * a.key_value_head_count * a.head_bytes;
    ulong const entries = 2 * a.segments * a.key_value_head_count;
    for (ulong entry = entries + lane; entry < nk::round_up_to_multiple(entries, 64ul); entry += 32)
        if (plane_exponents + entry < a.packed_bytes) packed[plane_exponents + entry] = 0;
}

/** Whether @p rows rows of codes and @p blocks scales from row @p first stay in the operands. */
inline bool nk_attention_scaled_rows_fit_metal_(constant nk_attention_pack_arguments_metal_t &a, ulong first,
                                                ulong rows, ulong blocks) {
    ulong const codes_row_bytes = a.key_value_head_count * a.code_bytes,
                scales_row_bytes = a.key_value_head_count * blocks, last = first + rows - 1;
    return !(rows &&
             (codes_row_bytes > a.key_bytes || codes_row_bytes > a.value_bytes ||
              scales_row_bytes > a.key_scales_bytes || scales_row_bytes > a.value_scales_bytes ||
              (a.key_stride && last > (a.key_bytes - codes_row_bytes) / a.key_stride) ||
              (a.value_stride && last > (a.value_bytes - codes_row_bytes) / a.value_stride) ||
              (a.key_scales_stride && last > (a.key_scales_bytes - scales_row_bytes) / a.key_scales_stride) ||
              (a.value_scales_stride && last > (a.value_scales_bytes - scales_row_bytes) / a.value_scales_stride)));
}

/** The codes of a block scale of one: 0x38 in UE4M3 and 127 in UE8M0. */
constant uchar nk_attention_unit_ue4m3_metal_k = 0x38, nk_attention_unit_ue8m0_metal_k = 127;

/** @p value times the UE4M3 block scale @p scale over 2 to the power of @p base. */
inline float nk_attention_scaled_ue4m3_metal_(float value, uchar scale, int base) {
    float const multiplier = nk_cross_block_scale_ue4m3_metal_(scale, nk_attention_unit_ue4m3_metal_k);
    return ldexp(value * multiplier, -base);
}

/** @p value times the UE8M0 block scale @p scale over 2 to the power of @p base. */
inline float nk_attention_scaled_ue8m0_metal_(float value, uchar scale, int base) {
    int exponent;
    float const multiplier = nk_cross_block_scale_ue8m0_metal_(scale, nk_attention_unit_ue8m0_metal_k, exponent);
    return ldexp(value * multiplier, exponent - base);
}

/** NVFP4 planes keep exact F16 products, so their entry is 0 and their base too. */
inline int nk_attention_plane_exponent_ue4m3_metal_(device uchar const *, ulong, ulong, ulong, device uchar const *,
                                                    ulong, int, constant nk_attention_pack_arguments_metal_t &, uint,
                                                    uint, threadgroup uint *) {
    return 0;
}

/** @c nk_attention_directory_metal_ for NVFP4 planes, keeping both tensor scales in the header. */
inline void nk_attention_directory_ue4m3_metal_(device uint const *key_offsets, device uint const *key_lengths,
                                                device uchar *packed, constant nk_attention_pack_arguments_metal_t &a,
                                                uint lane) {
    device float const *key_tensor_scale = (device float const *)a.key_tensor_scale;
    device float const *value_tensor_scale = (device float const *)a.value_tensor_scale;
    nk_attention_directory_metal_(key_offsets, key_lengths, packed, a, lane);
    if (nk_attention_payload_offset_metal_(a.segments) > a.packed_bytes) return;
    device nk_attention_packed_header_metal_t *header = (device nk_attention_packed_header_metal_t *)packed;
    if (!lane) {
        header->key_tensor_scale = a.key_tensor_present ? *key_tensor_scale : 1;
        header->value_tensor_scale = a.value_tensor_present ? *value_tensor_scale : 1;
    }
}

/** Where the plane-exponent table of a pack lies: NVFP4 packs keep none, and MX ones keep it past
 *  every segment's slot of planes. */
inline ulong nk_attention_plane_exponents_offset_ue4m3_metal_(device uint const *,
                                                              constant nk_attention_pack_arguments_metal_t &) {
    return 0;
}
inline ulong nk_attention_plane_exponents_offset_ue8m0_metal_(device uint const *key_offsets,
                                                              constant nk_attention_pack_arguments_metal_t &a) {
    return nk_attention_payload_offset_metal_(a.segments) +
           2 * a.key_value_head_count * a.head_bytes * ulong(key_offsets[a.segments] - key_offsets[0]);
}

/** The rows a plane decodes from: codes and block scales, their strides, and the position the first
 *  of them holds. */
struct nk_attention_scaled_rows_metal_t {
    device uchar const *codes, *scales;
    ulong codes_stride, scales_stride, first;
};

/** The plane-exponent entry an append finds at @p entry: 0 for NVFP4 packs, which keep no table. */
inline int nk_attention_stored_exponent_ue4m3_metal_(device uchar const *, ulong) { return 0; }
inline int nk_attention_stored_exponent_ue8m0_metal_(device uchar const *packed, ulong entry) {
    return int(as_type<char>(packed[entry]));
}

/** Records a task's K and V plane entries at @p entry of the plane-exponent table, for MX packs. */
inline void nk_attention_store_plane_exponents_ue4m3_metal_(device uchar *,
                                                            constant nk_attention_pack_arguments_metal_t &, ulong, int,
                                                            int, uint) {}
inline void nk_attention_store_plane_exponents_ue8m0_metal_(device uchar *packed,
                                                            constant nk_attention_pack_arguments_metal_t &a,
                                                            ulong entry, int key_exponent, int value_exponent,
                                                            uint thread_index) {
    ulong const heads = a.key_value_head_count;
    if (!thread_index && entry + heads < a.packed_bytes)
        packed[entry] = uchar(key_exponent), packed[entry + heads] = uchar(value_exponent);
}

/** The natural log-sum-exp of a row whose base-2 scores peak at @p maximum, given the @p sum of its
 *  weights relative to it, each @p unit for a probability of one, −∞ for a row without keys and NaN
 *  for a row a NaN reached. */
inline float nk_attention_log_sum_exp_metal_(float maximum, float sum, float unit) {
    return sum > 0 ? (maximum + log2(sum / unit)) * M_LN2_F : sum == 0 ? -INFINITY : sum;
}

/** One over a plain row's weight @p sum, or 0 for a row without keys. */
inline float nk_attention_normalization_metal_(float sum) { return sum > 0 ? precise::divide(1.0f, sum) : 0; }

/** The queries of a block-scaled launch, or one row of them: its codes and block scales, the base
 *  its elements rebase by, its score multiplier, the factor and power of two its output takes with
 *  the normalization, its K and V plane entries, whether it takes the exact path, and where the
 *  plane-exponent table lies. */
struct nk_attention_scaled_query_metal_t {
    device uchar const *codes, *scales, *plane_exponents;
    ulong plane_exponents_count;
    float multiplier, factor;
    int base, exponent, key_exponent, value_exponent;
    bool exact;
};

/** The inverse of @p query's weight @p sum, or 0 for a row without keys. Its factor waits for the
 *  output, so the partition divides first and a tensor scale near F32's smallest keeps outputs. */
inline float nk_attention_scaled_normalization_metal_(thread nk_attention_scaled_query_metal_t const &query,
                                                      float sum) {
    return sum > 0 ? precise::divide(1.0f, sum) : 0;
}

/** Query row @p row of head @p head of a block-scaled launch, @p dimensions_per_value codes to a
 *  byte under one scale per @p block_size codes, under the launch's multiplier and factor until
 *  @c nk_attention_rebase_ue8m0_metal_ fills its own. */
inline nk_attention_scaled_query_metal_t nk_attention_scaled_query_row_metal_(
    nk_attention_scaled_query_metal_t query, constant nk_attention_arguments_metal_t &a, ulong row, ulong head,
    uint dimensions_per_value, uint block_size) {
    query.codes += row * a.query_stride + head * a.depth / dimensions_per_value;
    query.scales += row * a.query_scales_stride + head * (a.depth / block_size);
    return query;
}

/** One threadgroup's share of a task window: the query rows of one segment and head that the window
 *  holds, and the segment, K and V head and planes they read. */
struct nk_attention_work_metal_t {
    ulong query_first, queries, length, row_begin, row_end, segment, key_value_head;
    long first_position;
    device uchar const *keys, *values;
};

/** The pack's segment count, or 0 when its header disagrees with the launch or its directory runs
 *  past the buffers. */
inline ulong nk_attention_segments_metal_(device uchar const *packed, constant nk_attention_arguments_metal_t &a) {
    device nk_attention_packed_header_metal_t const *header = (device nk_attention_packed_header_metal_t const *)packed;
    if (header->capability != a.capability || header->depth != a.depth || header->key_value_head_count != a.kv_heads)
        return 0;
    ulong const segments = header->segments;
    if (nk_attention_payload_offset_metal_(segments) > a.packed_bytes || (segments + 1) * 4 > a.offsets_bytes) return 0;
    return segments;
}

/** Fills the keys, first position and planes of @p work for @p key_value_head of @p segment,
 *  whose queries it already holds, @p row_bytes per K or V row, its planes spanning its slot,
 *  returning false when they run past the pack. */
inline bool nk_attention_planes_metal_(device uchar const *packed, constant nk_attention_arguments_metal_t &a,
                                       ulong segments, ulong segment, ulong key_value_head, ulong row_bytes,
                                       thread nk_attention_work_metal_t &work) {
    ulong const payload_offset = nk_attention_payload_offset_metal_(segments);
    device ulong const *payload_offsets = (device ulong const *)(packed + 64);
    device uint const *offsets = (device uint const *)(payload_offsets + segments);
    device uint const *lengths = offsets + segments + 1;
    ulong const length = lengths[segment], slot = offsets[segment + 1] - offsets[segment];
    ulong const payload_bytes = a.packed_bytes - payload_offset;
    if (length > slot || slot > payload_bytes / row_bytes / a.kv_heads / 2) return false;
    ulong const plane_bytes = slot * row_bytes;
    if (payload_offsets[segment] > payload_bytes ||
        2 * a.kv_heads * plane_bytes > payload_bytes - payload_offsets[segment])
        return false;
    work.length = length, work.first_position = long(length) - long(work.queries);
    work.segment = segment, work.key_value_head = key_value_head;
    work.keys = packed + payload_offset + payload_offsets[segment] + key_value_head * plane_bytes;
    work.values = work.keys + a.kv_heads * plane_bytes;
    return true;
}

/** Fills @p work for @p pair, segment × heads + head, @p row_bytes per K or V row, returning false
 *  when the window holds none of its rows, its queries run past the rows the call addresses, or its
 *  planes run past the pack. */
inline bool nk_attention_work_metal_(device uchar const *packed, device uint const *query_offsets,
                                     constant nk_attention_arguments_metal_t &a, ulong segments, ulong pair,
                                     ulong row_bytes, thread nk_attention_work_metal_t &work) {
    ulong const segment = pair / a.heads, head = pair % a.heads;
    ulong const tasks_begin = max(a.tasks_begin, ulong(query_offsets[0]) * a.heads);
    ulong const tasks_end = min(a.tasks_end, ulong(query_offsets[segments]) * a.heads);
    ulong const query_first = query_offsets[segment], query_end = query_offsets[segment + 1];
    if (tasks_begin >= tasks_end || query_first > query_end || query_end > a.query_tokens) return false;
    ulong const token_first = (tasks_begin + a.heads - 1 - head) / a.heads;
    ulong const token_end = min((tasks_end + a.heads - 1 - head) / a.heads, query_end);
    work.row_begin = token_first > query_first ? token_first - query_first : 0;
    work.row_end = token_end > query_first ? token_end - query_first : 0;
    work.query_first = query_first, work.queries = query_end - query_first;
    return work.row_begin < work.row_end &&
           nk_attention_planes_metal_(packed, a, segments, segment, head / (a.heads / a.kv_heads), row_bytes, work);
}

/** Stores the log-sum-exp of query token @p row and @p head, when the launch takes them. */
inline void nk_attention_store_log_sum_exp_metal_(device float *log_sum_exp, constant nk_attention_arguments_metal_t &a,
                                                  ulong row, ulong head, float value) {
    ulong const index = row * a.heads + head;
    if (index < a.log_sum_exp_bytes / 4) log_sum_exp[index] = value;
}

/** Writes the keys of a segment of @p length that the band shows to the row at signed @p position,
 *  as @c nk_diagonal_band_row_range_ does. */
inline void nk_attention_row_range_metal_(constant nk_attention_arguments_metal_t &a, long position, ulong length,
                                          thread ulong &begin, thread ulong &end) {
    if (position < 0) {
        ulong const lag = ulong(-position);
        begin = 0;
        end = a.keys_after < lag ? 0 : min(a.keys_after - lag + 1, length);
        return;
    }
    ulong const lead = ulong(position);
    begin = min(lead > a.keys_before ? lead - a.keys_before : 0, length);
    end = lead < length && a.keys_after < length - lead - 1 ? lead + a.keys_after + 1 : length;
}

/** Writes the keys the rows at @p first to @p last see together, as both ends of a row's keys only
 *  grow with the row: from the first row seeing any to the end of the last row's. */
inline void nk_attention_tile_keys_metal_(constant nk_attention_arguments_metal_t &a, long first, long last,
                                          ulong length, thread ulong &begin, thread ulong &end) {
    long const seeing = first < 0 && a.keys_after < ulong(-first) ? -long(a.keys_after) : first;
    ulong unused;
    nk_attention_row_range_metal_(a, seeing, length, begin, unused);
    nk_attention_row_range_metal_(a, last, length, unused, end);
}

/** The queries of a block-scaled launch over @p packed, with the launch's multiplier and a
 *  factor of one. */
inline nk_attention_scaled_query_metal_t nk_attention_scaled_queries_metal_(
    device uchar const *codes, device uchar const *scales, device uchar const *packed,
    constant nk_attention_arguments_metal_t &a) {
    nk_attention_scaled_query_metal_t queries;
    queries.codes = codes, queries.scales = scales, queries.plane_exponents = packed;
    queries.plane_exponents_count = 0, queries.multiplier = a.scale2, queries.factor = 1;
    queries.base = 0, queries.exponent = 0, queries.key_exponent = 0, queries.value_exponent = 0;
    queries.exact = false;
    return queries;
}

/** @p scale2 times 2 to the power of @p exponent when both are normal F32, or zero, which sends a
 *  row to the exact path. */
inline float nk_attention_rebased_multiplier_metal_(float scale2, int exponent) {
    uint const bits = as_type<uint>(scale2);
    int const biased = int((bits >> 23) & 255), rebased = biased + exponent;
    if (biased == 0 || biased == 255 || rebased < 1 || rebased > 254) return 0;
    return as_type<float>((bits & 0x807FFFFFu) | (uint(rebased) << 23));
}

/** Rebases an MX query row by its own largest finite block exponent less 31, as its planes rebase,
 *  folding both bases into its multiplier and its V plane's into its output power: past the window,
 *  on a raw plane, or under a multiplier that is not a normal F32, it takes the exact path. */
inline void nk_attention_rebase_ue8m0_metal_(thread nk_attention_scaled_query_metal_t &query,
                                             constant nk_attention_arguments_metal_t &a,
                                             thread nk_attention_work_metal_t const &work) {
    int const raw = nk_attention_raw_plane_metal_k;
    ulong const entry = 2 * work.segment * a.kv_heads + work.key_value_head;
    query.key_exponent = entry < query.plane_exponents_count ? int(as_type<char>(query.plane_exponents[entry])) : raw;
    query.value_exponent = entry + a.kv_heads < query.plane_exponents_count
                               ? int(as_type<char>(query.plane_exponents[entry + a.kv_heads]))
                               : raw;
    uint low = 255, high = 0;
    for (ulong block = 0; block < a.depth / 32; ++block) {
        nk_attention_span_ue8m0_metal_(query.scales[block], query.scales[block], low, high);
    }
    int const query_exponent = nk_attention_plane_entry_metal_(low, high);
    query.base = query_exponent - nk_attention_headroom_metal_k;
    query.exponent = query.value_exponent - nk_attention_headroom_metal_k;
    query.multiplier = nk_attention_rebased_multiplier_metal_(
        a.scale2, query.base + query.key_exponent - nk_attention_headroom_metal_k);
    query.exact = query_exponent == raw || query.key_exponent == raw || query.value_exponent == raw ||
                  query.multiplier == 0;
}

/** Which part of a row a pass of the rows kernel computes: all of it, or one partition's maximum
 *  and weighted values for @c nk_attention_merge_metal_ to combine. */
enum nk_attention_phase_metal_t {
    nk_attention_complete_metal_k,
    nk_attention_partition_metal_k,
    nk_attention_values_metal_k,
};

/** The output row of query token @p row and @p head. */
inline device float *nk_attention_output_row_metal_(device uchar *output, constant nk_attention_arguments_metal_t &a,
                                                    ulong row, ulong head) {
    return (device float *)(output + row * a.output_stride) + head * a.depth;
}

/** Stores, from the first lane, the log-sum-exp of query token @p row and @p head whose
 *  base-2 scores peak at @p maximum with weights summing to @p sum, each @p unit for a
 *  probability of one. */
inline void nk_attention_store_row_log_sum_exp_metal_(device float *log_sum_exp,
                                                      constant nk_attention_arguments_metal_t &a, ulong row, ulong head,
                                                      float maximum, float sum, float unit, uint lane) {
    if (!lane)
        nk_attention_store_log_sum_exp_metal_(log_sum_exp, a, row, head,
                                              nk_attention_log_sum_exp_metal_(maximum, sum, unit));
}

/** Narrows a row's keys from @p begin to @p end to @p partition of @p partitions for a split
 *  @p phase, and returns the row's slots of @p split, or @p split itself for a complete pass. */
inline device float *nk_attention_split_row_metal_(constant nk_attention_arguments_metal_t &a, device float *split,
                                                   ulong row, ulong head, nk_attention_phase_metal_t phase,
                                                   uint partition, uint partitions, thread ulong &begin,
                                                   thread ulong &end) {
    if (phase == nk_attention_complete_metal_k) return split;
    ulong const width = nk::divide_round_up(end - begin, ulong(partitions));
    begin = min(end, begin + partition * width);
    end = min(end, begin + width);
    return split + (row * a.heads + head) * partitions * (a.depth + 2);
}

/** A panel's @p panel_maximum across the @p subgroup_count simdgroups sharing a row, four or a lone
 *  one, once their scores are staged. */
inline float nk_attention_panel_maximum_metal_(float panel_maximum, threadgroup float *maxima, uint subgroup_count,
                                               uint warp, uint lane) {
    if (subgroup_count == 1) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        return panel_maximum;
    }
    if (!lane) maxima[warp] = panel_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
}

/** Moves a row's running @p maximum to @p panel_maximum, rescaling its weight @p sum and the
 *  lane's @p values. */
inline void nk_attention_rescale_metal_(thread float &maximum, float panel_maximum, thread float &sum,
                                        thread float *values) {
    float const correction = maximum == panel_maximum ? 1 : nk_exp2_metal_(maximum - panel_maximum);
    maximum = panel_maximum, sum *= correction;
#pragma unroll 8
    for (uint index = 0; index != 8; ++index) values[index] *= correction;
}

/** Publishes a row's weight @p sum and the lane's @p values to the four simdgroups sharing it, and
 *  returns their total weight. */
inline float nk_attention_share_row_metal_(threadgroup float *sums, threadgroup float *partials, float sum,
                                           thread float const *values, uint depth, uint warp, uint lane) {
    if (!lane) sums[warp] = sum;
    for (uint channel = lane; channel < depth; channel += 32) partials[warp * 256 + channel] = values[channel / 32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

/** Writes a shared row's partition into its @p slot: the maximum, the weight @p total, then the
 *  channels summed over the four simdgroups' @p partials. */
inline void nk_attention_write_partition_f32_metal_(threadgroup float const *partials, device float *slot,
                                                    float maximum, float total, uint depth, uint lane) {
    if (!lane) slot[0] = maximum, slot[1] = total;
    for (uint channel = lane; channel < depth; channel += 32)
        slot[2 + channel] = (partials[channel] + partials[256 + channel]) +
                            (partials[512 + channel] + partials[768 + channel]);
}

/** @c nk_attention_write_partition_f32_metal_ for U8 weights, whose maximum the
 *  first pass wrote. */
inline void nk_attention_write_partition_u8_metal_(threadgroup float const *partials, device float *slot, float,
                                                   float total, uint depth, uint lane) {
    if (!lane) slot[1] = total;
    for (uint channel = lane; channel < depth; channel += 32)
        slot[2 + channel] = (partials[channel] + partials[256 + channel]) +
                            (partials[512 + channel] + partials[768 + channel]);
}

/** The whole row's maximum that the U8 partitions of a row wrote in their first pass. */
inline float nk_attention_split_maximum_metal_(device float const *split_row,
                                               constant nk_attention_arguments_metal_t &a, uint partitions) {
    float maximum = -INFINITY;
    for (uint part = 0; part < partitions; ++part) maximum = max(maximum, split_row[part * (a.depth + 2)]);
    return maximum;
}

/*  How each query format reads, as the stamps below paste its name: @c plain rows of the plane's
 *  own elements, @c ue4m3 rows of NVFP4 codes, and @c ue8m0 rows of MX codes rebased by their own
 *  largest block. Each format names its query type, its launch's queries, a row of them, whether a
 *  row takes the exact path, and its multiplier, base, normalization and output. */

using nk_attention_query_plain_metal_t = device uchar const *;
using nk_attention_query_ue4m3_metal_t = nk_attention_scaled_query_metal_t;
using nk_attention_query_ue8m0_metal_t = nk_attention_scaled_query_metal_t;

inline device uchar const *nk_attention_queries_plain_metal_(constant nk_attention_arguments_metal_t &arguments) {
    return (device uchar const *)arguments.queries;
}

/** The queries of an NVFP4 launch, folding the query and key tensor scales into the
 *  multiplier and keeping the value one as the factor, left as the launch's for a pack the
 *  launch does not match. */
inline nk_attention_scaled_query_metal_t nk_attention_queries_ue4m3_metal_(
    constant nk_attention_arguments_metal_t &arguments) {
    constant nk_attention_arguments_metal_t &a = arguments;
    device uchar const *packed = (device uchar const *)a.packed;
    device float const *tensor_scale = (device float const *)a.query_tensor_scale;
    nk_attention_scaled_query_metal_t queries = nk_attention_scaled_queries_metal_(
        (device uchar const *)a.queries, (device uchar const *)a.query_scales, packed, a);
    if (!nk_attention_segments_metal_(packed, a)) return queries;
    device nk_attention_packed_header_metal_t const *header = (device nk_attention_packed_header_metal_t const *)packed;
    int query_exponent, key_exponent;
    float const query_mantissa = nk_cross_float_mantissa_metal_(a.query_tensor_present ? *tensor_scale : 1,
                                                                query_exponent);
    float const key_mantissa = nk_cross_float_mantissa_metal_(header->key_tensor_scale, key_exponent);
    queries.multiplier = ldexp(a.scale2 * (query_mantissa * key_mantissa), query_exponent + key_exponent);
    queries.factor = header->value_tensor_scale;
    return queries;
}

/** The queries of an MX launch, finding the plane-exponent table past the planes, left empty for a
 *  pack the launch does not match. */
inline nk_attention_scaled_query_metal_t nk_attention_queries_ue8m0_metal_(
    constant nk_attention_arguments_metal_t &arguments) {
    constant nk_attention_arguments_metal_t &a = arguments;
    device uchar const *packed = (device uchar const *)a.packed;
    nk_attention_scaled_query_metal_t queries = nk_attention_scaled_queries_metal_(
        (device uchar const *)a.queries, (device uchar const *)a.query_scales, packed, a);
    ulong const segments = nk_attention_segments_metal_(packed, a);
    if (!segments) return queries;
    ulong const payload_offset = nk_attention_payload_offset_metal_(segments), row_bytes = a.head_bytes;
    device ulong const *payload_offsets = (device ulong const *)(packed + 64);
    device uint const *offsets = (device uint const *)(payload_offsets + segments);
    ulong const payload_bytes = a.packed_bytes - payload_offset, last = payload_offsets[segments - 1];
    ulong const last_slot = offsets[segments] - offsets[segments - 1];
    if (last > payload_bytes || last_slot > (payload_bytes - last) / row_bytes / a.kv_heads / 2) return queries;
    ulong const offset = payload_offset + last + 2 * a.kv_heads * last_slot * row_bytes;
    if (2 * a.kv_heads * segments > a.packed_bytes - offset) return queries;
    queries.plane_exponents = packed + offset, queries.plane_exponents_count = 2 * a.kv_heads * segments;
    return queries;
}

/** Query row @p row of head @p head, @p element_bytes per element. */
inline device uchar const *nk_attention_query_row_plain_metal_(device uchar const *queries,
                                                               constant nk_attention_arguments_metal_t &a,
                                                               thread nk_attention_work_metal_t const &, ulong row,
                                                               ulong head, ulong element_bytes, uint) {
    return queries + row * a.query_stride + head * a.depth * element_bytes;
}

/** Query row @p row of head @p head, @p dimensions_per_value codes to a byte under one
 *  scale per 16. */
inline nk_attention_scaled_query_metal_t nk_attention_query_row_ue4m3_metal_(nk_attention_scaled_query_metal_t queries,
                                                                             constant nk_attention_arguments_metal_t &a,
                                                                             thread nk_attention_work_metal_t const &,
                                                                             ulong row, ulong head, ulong,
                                                                             uint dimensions_per_value) {
    return nk_attention_scaled_query_row_metal_(queries, a, row, head, dimensions_per_value, 16);
}

/** Query row @p row of head @p head, @p dimensions_per_value codes to a byte under one scale per
 *  32, rebased for the planes of @p work. */
inline nk_attention_scaled_query_metal_t nk_attention_query_row_ue8m0_metal_(
    nk_attention_scaled_query_metal_t queries, constant nk_attention_arguments_metal_t &a,
    thread nk_attention_work_metal_t const &work, ulong row, ulong head, ulong, uint dimensions_per_value) {
    nk_attention_scaled_query_metal_t query = nk_attention_scaled_query_row_metal_(queries, a, row, head,
                                                                                   dimensions_per_value, 32);
    nk_attention_rebase_ue8m0_metal_(query, a, work);
    return query;
}

/** Query row @p row of head @p head as a staged tile reads it, its elements under @p base. */
inline device uchar const *nk_attention_staged_query_plain_metal_(device uchar const *queries,
                                                                  constant nk_attention_arguments_metal_t &a, ulong row,
                                                                  ulong head, ulong element_bytes, uint, int) {
    return queries + row * a.query_stride + head * a.depth * element_bytes;
}

inline nk_attention_scaled_query_metal_t nk_attention_staged_query_ue4m3_metal_(
    nk_attention_scaled_query_metal_t queries, constant nk_attention_arguments_metal_t &a, ulong row, ulong head, ulong,
    uint dimensions_per_value, int base) {
    nk_attention_scaled_query_metal_t query = nk_attention_scaled_query_row_metal_(queries, a, row, head,
                                                                                   dimensions_per_value, 16);
    query.base = base;
    return query;
}

inline nk_attention_scaled_query_metal_t nk_attention_staged_query_ue8m0_metal_(
    nk_attention_scaled_query_metal_t queries, constant nk_attention_arguments_metal_t &a, ulong row, ulong head, ulong,
    uint dimensions_per_value, int base) {
    nk_attention_scaled_query_metal_t query = nk_attention_scaled_query_row_metal_(queries, a, row, head,
                                                                                   dimensions_per_value, 32);
    query.base = base;
    return query;
}

inline bool nk_attention_exact_plain_metal_(device uchar const *) { return false; }
inline bool nk_attention_exact_ue4m3_metal_(thread nk_attention_scaled_query_metal_t const &query) {
    return query.exact;
}
inline bool nk_attention_exact_ue8m0_metal_(thread nk_attention_scaled_query_metal_t const &query) {
    return query.exact;
}

/** Plain rows never take the exact path. */
inline void nk_attention_exact_row_plain_metal_(device uchar const *, thread nk_attention_work_metal_t const &,
                                                constant nk_attention_arguments_metal_t &, ulong, ulong, device uchar *,
                                                device float *, uint) {}

inline float nk_attention_multiplier_plain_metal_(device uchar const *, constant nk_attention_arguments_metal_t &a) {
    return a.scale2;
}
inline float nk_attention_multiplier_ue4m3_metal_(thread nk_attention_scaled_query_metal_t const &query,
                                                  constant nk_attention_arguments_metal_t &) {
    return query.multiplier;
}
inline float nk_attention_multiplier_ue8m0_metal_(thread nk_attention_scaled_query_metal_t const &query,
                                                  constant nk_attention_arguments_metal_t &) {
    return query.multiplier;
}

inline int nk_attention_base_plain_metal_(device uchar const *) { return 0; }
inline int nk_attention_base_ue4m3_metal_(thread nk_attention_scaled_query_metal_t const &query) { return query.base; }
inline int nk_attention_base_ue8m0_metal_(thread nk_attention_scaled_query_metal_t const &query) { return query.base; }

inline float nk_attention_normalization_plain_metal_(device uchar const *, float sum) {
    return nk_attention_normalization_metal_(sum);
}
inline float nk_attention_normalization_ue4m3_metal_(thread nk_attention_scaled_query_metal_t const &query, float sum) {
    return nk_attention_scaled_normalization_metal_(query, sum);
}
inline float nk_attention_normalization_ue8m0_metal_(thread nk_attention_scaled_query_metal_t const &query, float sum) {
    return nk_attention_scaled_normalization_metal_(query, sum);
}

/** @p value times @p query's factor and 2 to the power of @p exponent, rounded once from their
 *  bits, since Metal flushes subnormal operands and results of F32 arithmetic. */
inline float nk_attention_scaled_output_metal_(thread nk_attention_scaled_query_metal_t const &query, float value,
                                               int exponent) {
#pragma clang fp contract(off) reassociate(off)
    int value_exponent, factor_exponent;
    float const value_mantissa = nk_cross_float_mantissa_metal_(value, value_exponent);
    float const factor_mantissa = nk_cross_float_mantissa_metal_(query.factor, factor_exponent);
    float const product = value_mantissa * factor_mantissa;
    return as_type<float>(nk_cross_wide_bits_metal_(
        float2(product, isfinite(product) ? fma(value_mantissa, factor_mantissa, -product) : 0),
        value_exponent + factor_exponent + exponent));
}

inline float nk_attention_output_plain_metal_(device uchar const *, float value) { return value; }
inline float nk_attention_output_ue4m3_metal_(thread nk_attention_scaled_query_metal_t const &query, float value) {
    return nk_attention_scaled_output_metal_(query, value, query.exponent);
}
inline float nk_attention_output_ue8m0_metal_(thread nk_attention_scaled_query_metal_t const &query, float value) {
    return nk_attention_scaled_output_metal_(query, value, query.exponent);
}

/*  How each kind of softmax weights forms, as the stamps below paste its name: @c f32 weights
 *  stay floats, and @c u8 ones round to 255 times the probability, as the serial I8 kernel
 *  does, so a row needs its whole maximum before its first weight, and a split takes a first
 *  pass for maxima. */

constant float nk_attention_unit_f32_metal_k = 1.0f, nk_attention_unit_u8_metal_k = 255.0f;

/** The end of the keys from @p begin a row scores for its maximum before its panels: none
 *  for float weights, and for U8 ones every key but in the values pass, which reads the
 *  maxima of the first. */
inline ulong nk_attention_maximum_end_f32_metal_(nk_attention_phase_metal_t, ulong begin, ulong) { return begin; }
inline ulong nk_attention_maximum_end_u8_metal_(nk_attention_phase_metal_t phase, ulong begin, ulong end) {
    return phase == nk_attention_values_metal_k ? begin : end;
}

/** The maximum a row's panels start from: none for float weights, and for U8 ones the maxima the
 *  first pass wrote to @p split_row, or the four simdgroups' @p maximum of their keys. */
inline float nk_attention_row_maximum_f32_metal_(float maximum, device float const *,
                                                 constant nk_attention_arguments_metal_t &, uint,
                                                 nk_attention_phase_metal_t, threadgroup float *, uint, uint) {
    return maximum;
}
inline float nk_attention_row_maximum_u8_metal_(float maximum, device float const *split_row,
                                                constant nk_attention_arguments_metal_t &a, uint partitions,
                                                nk_attention_phase_metal_t phase, threadgroup float *maxima, uint warp,
                                                uint lane) {
    if (phase == nk_attention_values_metal_k) return nk_attention_split_maximum_metal_(split_row, a, partitions);
    return nk_attention_panel_maximum_metal_(maximum, maxima, 4, warp, lane);
}

/** Whether a row's work ends with its maximum: never for float weights, and for U8 ones in the
 *  first split pass, which writes it to the row's slot of @p partition. */
inline bool nk_attention_maximum_pass_f32_metal_(float, device float *, uint, constant nk_attention_arguments_metal_t &,
                                                 nk_attention_phase_metal_t, uint, uint) {
    return false;
}
inline bool nk_attention_maximum_pass_u8_metal_(float maximum, device float *split_row, uint partition,
                                                constant nk_attention_arguments_metal_t &a,
                                                nk_attention_phase_metal_t phase, uint warp, uint lane) {
    if (phase != nk_attention_partition_metal_k) return false;
    if (!warp && !lane) split_row[partition * (a.depth + 2)] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

/** The weight of a panel's @p score under the row's @p maximum. */
inline float nk_attention_weight_f32_metal_(float score, float maximum) { return nk_exp2_metal_(score - maximum); }

/** A softmax weight rounded once to the type its tier's scores run in, as the weighted values take
 *  it: F16 for F16, E4M3 and NVFP4, BF16 for BF16 and MX, and whole U8 weights as they are. */
inline float nk_attention_rounded_weight_f16_metal_(float weight) { return float(half(weight)); }
inline float nk_attention_rounded_weight_bf16_metal_(float weight) { return float(bfloat(weight)); }
inline float nk_attention_rounded_weight_i8_metal_(float weight) { return weight; }
inline float nk_attention_weight_u8_metal_(float score, float maximum) {
    float weight = nk_exp2_metal_(score - maximum);
    weight = floor(weight * 255.0f + 0.5f);
    return weight;
}

/** The weight of a sweep's @p score under @p multiplier and the row's @p maximum. */
inline float nk_attention_sweep_weight_f32_metal_(float score, float multiplier, float maximum) {
#pragma clang fp contract(off) reassociate(off)
    return nk_exp2_metal_(score * multiplier - maximum);
}
inline float nk_attention_sweep_weight_u8_metal_(float score, float multiplier, float maximum) {
#pragma clang fp contract(off) reassociate(off)
    float weight = nk_exp2_metal_(score * multiplier - maximum);
    weight = floor(weight * 255.0f + 0.5f);
    return weight;
}

/** The correction a partition at @p local_maximum takes under the row's @p maximum, and U8
 *  partitions, which share the row's maximum, none. */
inline float nk_attention_merge_correction_f32_metal_(float local_maximum, float maximum, float local_sum) {
    return local_maximum == maximum ? 1 : local_sum > 0 ? nk_exp2_metal_(local_maximum - maximum) : 0;
}
inline float nk_attention_merge_correction_u8_metal_(float, float, float) { return 1; }

/** Whether a simdgroup takes a row alone: up to depth 256 for float weights, never for U8 ones. */
inline bool nk_attention_lone_rows_f32_metal_(constant nk_attention_arguments_metal_t &a) { return a.depth <= 256; }
inline bool nk_attention_lone_rows_u8_metal_(constant nk_attention_arguments_metal_t &) { return false; }

/** Resets the corrections the U8 maxima of every panel of a tile recorded. */
inline void nk_attention_tile_maximum_f32_metal_(threadgroup float *, uint) {}
inline void nk_attention_tile_maximum_u8_metal_(threadgroup float *corrections, uint thread_index) {
    if (thread_index < 32) corrections[thread_index] = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Channel @p channel of an NVFP4 key or value row, in blocks of 16 channels: 8 code bytes, then
 *  the UE4M3 scale. */
inline float nk_nvfp4_load_f32_metal_(device uchar const *row, uint channel) {
    device uchar const *block = row + channel / 16 * 9;
    return float(nk_e2m1_nibble_to_f16_shifted_metal_(nk_b4_load_metal_(block, channel % 16))) *
           float(nk_ue4m3_to_f16_shifted_metal_(block[8]));
}

/** The power of two a rebased UE8M0 @p code stands for, its bits as an F32 exponent: 0x00 a zero
 *  and 0xFF a NaN, as @c nk_ue8m0_rebased_to_f32_ decodes them. */
inline float nk_attention_rebased_scale_metal_(uchar code) {
    return as_type<float>(code == 255 ? 0x7FC00000u : uint(code) << 23);
}

/** Channel @p channel of an MX key or value row, in blocks of 32 channels: @p code_bytes_
 *  bytes of codes that @p load_ reads, then the UE8M0 scale less the plane's base, which
 *  raw planes keep. */
template <float (&load_)(device uchar const *, uint), uint code_bytes_>
inline float nk_attention_load_ue8m0_metal_(device uchar const *row, uint channel) {
    device uchar const *block = row + channel / 32 * (code_bytes_ + 1);
    return load_(block, channel % 32) * nk_attention_rebased_scale_metal_(block[code_bytes_]);
}

/** A UE8M0 or UE4M3 scale @p code less @p base, keeping the zero 0 and the NaN 0xFF. */
inline uchar nk_attention_rebased_code_metal_(uchar code, int base) {
    return code == 0 || code == 255 ? code : uchar(int(code) - base);
}

/** Writes rows @p begin up to @p end of a plane from @p rows as blocks of their codes then their
 *  scale code less @p base, after moving the scale codes of the @p begin rows it holds from
 *  @p stored_base to @p base, the threadgroup together. */
inline void nk_attention_plane_blocks_metal_(nk_attention_scaled_rows_metal_t rows, ulong begin, ulong end,
                                             ulong blocks, int base, int stored_base,
                                             constant nk_attention_pack_arguments_metal_t &a, device uchar *plane,
                                             uint thread_index) {
    ulong const block_bytes = a.head_bytes / blocks, block_codes = block_bytes - 1;
    for (ulong cell = thread_index; base != stored_base && cell < begin * blocks; cell += 256) {
        device uchar *scale = plane + cell / blocks * a.head_bytes + (cell % blocks + 1) * block_bytes - 1;
        *scale = nk_attention_rebased_code_metal_(*scale, base - stored_base);
    }
    for (ulong cell = thread_index; cell < (end - begin) * blocks; cell += 256) {
        ulong const position = cell / blocks, block = cell - position * blocks, row = begin - rows.first + position;
        device uchar const *codes = rows.codes + row * rows.codes_stride + block * block_codes;
        device uchar *destination = plane + (begin + position) * a.head_bytes + block * block_bytes;
        for (uint within = 0; within != uint(block_codes); ++within) destination[within] = codes[within];
        destination[block_codes] = nk_attention_rebased_code_metal_(rows.scales[row * rows.scales_stride + block],
                                                                    base);
    }
}

/**
 *  @brief Stamps the pack of one block-scaled dtype, the twin of @c nk_define_attention_pack_cuda_:
 *      its element loads, its plane packing and exact path, and its directory and pack kernels,
 *      where @c nk_attention_pack_metal_kernel_ places plain planes.
 *
 *  @param[in] input_type The dtype the kernels are named after, like @c mxfp4.
 *  @param[in] isa The capability, @c metal.
 *  @param[in] code_type The codes, like @c e2m1, read through @c nk_<code_type>_load_f32_metal_.
 *  @param[in] dimensions_per_value Codes per byte, 2 for E2M1 and 1 for the others.
 *  @param[in] block_dimensions Codes per block scale.
 *  @param[in] scale_type The block scales, @c ue4m3 or @c ue8m0, whose steps the pack pastes.
 *  @param[in] plane_load A key or value element of a plane from a row and a channel.
 *  @param[in] stage_kind What the tier's scores run in, @c f16 or @c bf16, so exact weights
 *      round to it.
 */
#define nk_define_attention_pack_metal_(input_type, isa, code_type, dimensions_per_value, block_dimensions,            \
                                        scale_type, plane_load, stage_kind)                                            \
    inline float nk_attention_load_##input_type##_metal_(device uchar const *codes, device uchar const *scales,        \
                                                         uint index, int base) {                                       \
        return nk_attention_scaled_##scale_type##_metal_(nk_##code_type##_load_f32_metal_(codes, index),               \
                                                         scales[index / block_dimensions], base);                      \
    }                                                                                                                  \
    inline float nk_attention_query_##input_type##_metal_(thread nk_attention_scaled_query_metal_t const &query,       \
                                                          uint channel) {                                              \
        return nk_attention_load_##input_type##_metal_(query.codes, query.scales, channel, query.base);                \
    }                                                                                                                  \
    inline int nk_attention_pack_plane_##input_type##_metal_(                                                          \
        nk_attention_scaled_rows_metal_t rows, ulong begin, ulong end, int stored,                                     \
        constant nk_attention_pack_arguments_metal_t &a, device uchar *plane, uint thread_index, uint simdgroup,       \
        threadgroup uint *partials) {                                                                                  \
        ulong const blocks = a.depth / block_dimensions;                                                               \
        int const entry = nk_attention_plane_exponent_##scale_type##_metal_(rows.scales, rows.scales_stride,           \
                                                                            end - begin, blocks, plane, begin, stored, \
                                                                            a, thread_index, simdgroup, partials);     \
        nk_attention_plane_blocks_metal_(                                                                              \
            rows, begin, end, blocks, nk_attention_plane_base_##scale_type##_metal_(entry),                            \
            nk_attention_plane_base_##scale_type##_metal_(stored), a, plane, thread_index);                            \
        return entry;                                                                                                  \
    }                                                                                                                  \
    inline float nk_attention_exact_score_##input_type##_metal_(                                                       \
        thread nk_attention_scaled_query_metal_t const &query, device uchar const *key,                                \
        constant nk_attention_arguments_metal_t &a, uint lane) {                                                       \
        bool const raw = query.key_exponent == nk_attention_raw_plane_metal_k;                                         \
        ulong const block_bytes = block_dimensions / dimensions_per_value + 1;                                         \
        nk_cross_wide_sum_t state = {float2(0), 0};                                                                    \
        for (uint block = 0; block < a.depth / block_dimensions; ++block) {                                            \
            uint const channel = block * block_dimensions + lane;                                                      \
            device uchar const *key_block = key + block * block_bytes;                                                 \
            float product = 0;                                                                                         \
            if (lane < block_dimensions)                                                                               \
                product = nk_##code_type##_load_f32_metal_(query.codes, channel) *                                     \
                          (raw ? nk_##code_type##_load_f32_metal_(key_block, lane) : plane_load(key, channel));        \
            nk_cross_wide_block_##scale_type##_metal_(                                                                 \
                &state, simd_sum(product), query.scales[block],                                                        \
                raw ? key_block[block_bytes - 1] : nk_attention_unit_##scale_type##_metal_k);                          \
        }                                                                                                              \
        if (!raw) state.exponent += query.key_exponent - nk_attention_headroom_metal_k;                                \
        return nk_cross_wide_dot_metal_(state, as_type<uint>(a.scale2));                                               \
    }                                                                                                                  \
    inline void nk_attention_exact_row_##input_type##_metal_(                                                          \
        thread nk_attention_scaled_query_metal_t const &query, thread nk_attention_work_metal_t const &work,           \
        constant nk_attention_arguments_metal_t &a, ulong local, ulong head, device uchar *output,                     \
        device float *log_sum_exp, uint lane) {                                                                        \
        _Pragma("clang fp contract(off) reassociate(off)") bool const raw = query.value_exponent ==                    \
                                                                            nk_attention_raw_plane_metal_k;            \
        uint const depth = uint(a.depth);                                                                              \
        ulong const row = work.query_first + local, row_bytes = a.head_bytes;                                          \
        device float *result = (device float *)(output + row * a.output_stride) + head * a.depth;                      \
        ulong begin, end;                                                                                              \
        nk_attention_row_range_metal_(a, work.first_position + long(local), work.length, begin, end);                  \
        float maximum = -INFINITY;                                                                                     \
        for (ulong position = begin; position < end; ++position)                                                       \
            maximum = max(maximum, nk_attention_exact_score_##input_type##_metal_(                                     \
                                       query, work.keys + position * row_bytes, a, lane));                             \
        for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)             \
            result[channel] = 0;                                                                                       \
        float weights_sum = 0;                                                                                         \
        for (ulong position = begin; position < end; ++position) {                                                     \
            float const weight = nk_attention_rounded_weight_##stage_kind##_metal_(nk_exp2_metal_(                     \
                nk_attention_exact_score_##input_type##_metal_(query, work.keys + position * row_bytes, a, lane) -     \
                maximum));                                                                                             \
            weights_sum += weight;                                                                                     \
            device uchar const *value_row = work.values + position * row_bytes;                                        \
            for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32) {       \
                float const value = plane_load(value_row, channel);                                                    \
                result[channel] = fma(weight, value, result[channel]);                                                 \
            }                                                                                                          \
        }                                                                                                              \
        float const normalization = nk_attention_scaled_normalization_metal_(query, weights_sum);                      \
        for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)             \
            result[channel] = nk_attention_scaled_output_metal_(query, result[channel] * normalization,                \
                                                                raw ? 0 : query.exponent);                             \
        if (!lane)                                                                                                     \
            nk_attention_store_log_sum_exp_metal_(log_sum_exp, a, row, head,                                           \
                                                  nk_attention_log_sum_exp_metal_(maximum, weights_sum, 1));           \
    }                                                                                                                  \
    kernel void nk_attention_directory_##input_type##_##isa##_kernel_(                                                 \
        constant nk_attention_pack_arguments_metal_t &arguments [[buffer(0)]],                                         \
        uint lane [[thread_index_in_simdgroup]]) {                                                                     \
        nk_attention_directory_##scale_type##_metal_((device uint const *)arguments.key_offsets,                       \
                                                     (device uint const *)arguments.key_lengths,                       \
                                                     (device uchar *)arguments.packed, arguments, lane);               \
    }                                                                                                                  \
    kernel void nk_attention_pack_##input_type##_##isa##_kernel_(                                                      \
        constant nk_attention_pack_arguments_metal_t &arguments [[buffer(0)]],                                         \
        uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],                            \
        uint thread_index [[thread_index_in_threadgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {        \
        device uchar const *keys = (device uchar const *)arguments.keys;                                               \
        device uchar const *values = (device uchar const *)arguments.values;                                           \
        device uint const *key_offsets = (device uint const *)arguments.key_offsets;                                   \
        device uint const *key_lengths = (device uint const *)arguments.key_lengths;                                   \
        device uchar *packed = (device uchar *)arguments.packed;                                                       \
        device uchar const *key_scales = (device uchar const *)arguments.key_scales;                                   \
        device uchar const *value_scales = (device uchar const *)arguments.value_scales;                               \
        threadgroup uint partials[16];                                                                                 \
        ulong const heads = arguments.key_value_head_count, blocks = arguments.depth / block_dimensions;               \
        ulong const plane_exponents = nk_attention_plane_exponents_offset_##scale_type##_metal_(key_offsets,           \
                                                                                                arguments);            \
        for (ulong task = arguments.tasks_begin + group; task < arguments.tasks_end; task += groups) {                 \
            ulong const segment = task / heads, head = task % heads;                                                   \
            ulong const length = nk_attention_key_count_metal_(key_offsets, key_lengths, arguments, segment);          \
            ulong const start = key_offsets[segment], slot = key_offsets[segment + 1] - start;                         \
            ulong const keys_offset = nk_attention_keys_offset_metal_(key_offsets, arguments, segment, head, slot);    \
            if (!keys_offset || length > slot ||                                                                       \
                !nk_attention_scaled_rows_fit_metal_(arguments, start, length, blocks))                                \
                continue;                                                                                              \
            ulong const plane_bytes = slot * arguments.head_bytes;                                                     \
            nk_attention_scaled_rows_metal_t const key_rows = {                                                        \
                keys + start * arguments.key_stride + head * arguments.code_bytes,                                     \
                key_scales + start * arguments.key_scales_stride + head * blocks, arguments.key_stride,                \
                arguments.key_scales_stride, 0};                                                                       \
            nk_attention_scaled_rows_metal_t const value_rows = {                                                      \
                values + start * arguments.value_stride + head * arguments.code_bytes,                                 \
                value_scales + start * arguments.value_scales_stride + head * blocks, arguments.value_stride,          \
                arguments.value_scales_stride, 0};                                                                     \
            int exponents[2];                                                                                          \
            for (ulong side = 0; side != 2; ++side) {                                                                  \
                device uchar *plane = packed + keys_offset + side * heads * plane_bytes;                               \
                exponents[side] = nk_attention_pack_plane_##input_type##_metal_(                                       \
                    side ? value_rows : key_rows, 0, length, 0, arguments, plane, thread_index, simdgroup, partials);  \
                nk_attention_zero_bytes_metal_(plane, length * arguments.head_bytes, plane_bytes, thread_index);       \
            }                                                                                                          \
            nk_attention_store_plane_exponents_##scale_type##_metal_(packed, arguments,                                \
                                                                     plane_exponents + 2 * segment * heads + head,     \
                                                                     exponents[0], exponents[1], thread_index);        \
        }                                                                                                              \
    }                                                                                                                  \
    kernel void nk_attention_append_##input_type##_##isa##_kernel_(                                                    \
        constant nk_attention_pack_arguments_metal_t &arguments [[buffer(0)]],                                         \
        uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],                            \
        uint thread_index [[thread_index_in_threadgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {        \
        device uchar const *keys = (device uchar const *)arguments.keys;                                               \
        device uchar const *values = (device uchar const *)arguments.values;                                           \
        device uint const *append_counts = (device uint const *)arguments.key_lengths;                                 \
        device uchar *packed = (device uchar *)arguments.packed;                                                       \
        device uchar const *key_scales = (device uchar const *)arguments.key_scales;                                   \
        device uchar const *value_scales = (device uchar const *)arguments.value_scales;                               \
        device uint const *key_offsets = (device uint const *)(packed + 64 + arguments.segments * 8);                  \
        threadgroup uint partials[16];                                                                                 \
        ulong const heads = arguments.key_value_head_count, blocks = arguments.depth / block_dimensions;               \
        ulong const plane_exponents = nk_attention_plane_exponents_offset_##scale_type##_metal_(key_offsets,           \
                                                                                                arguments);            \
        ulong segment_first = 0, rows_before = 0;                                                                      \
        for (ulong task = arguments.tasks_begin + group; task < arguments.tasks_end; task += groups) {                 \
            ulong length, rows, slot;                                                                                  \
            ulong const keys_offset = nk_attention_append_task_metal_(append_counts, packed, arguments, task,          \
                                                                      segment_first, rows_before, length, rows, slot,  \
                                                                      thread_index, simdgroup, partials);              \
            if (!keys_offset || !nk_attention_scaled_rows_fit_metal_(arguments, rows_before, rows, blocks)) continue;  \
            ulong const segment = task / heads, head = task % heads, plane_bytes = slot * arguments.head_bytes;        \
            nk_attention_scaled_rows_metal_t const key_rows = {                                                        \
                keys + rows_before * arguments.key_stride + head * arguments.code_bytes,                               \
                key_scales + rows_before * arguments.key_scales_stride + head * blocks, arguments.key_stride,          \
                arguments.key_scales_stride, length};                                                                  \
            nk_attention_scaled_rows_metal_t const value_rows = {                                                      \
                values + rows_before * arguments.value_stride + head * arguments.code_bytes,                           \
                value_scales + rows_before * arguments.value_scales_stride + head * blocks, arguments.value_stride,    \
                arguments.value_scales_stride, length};                                                                \
            int exponents[2];                                                                                          \
            for (ulong side = 0; side != 2; ++side) {                                                                  \
                ulong const entry = plane_exponents + 2 * segment * heads + side * heads + head;                       \
                int const stored = nk_attention_stored_exponent_##scale_type##_metal_(packed, entry);                  \
                exponents[side] = nk_attention_pack_plane_##input_type##_metal_(                                       \
                    side ? value_rows : key_rows, length, length + rows, stored, arguments,                            \
                    packed + keys_offset + side * heads * plane_bytes, thread_index, simdgroup, partials);             \
            }                                                                                                          \
            threadgroup_barrier(mem_flags::mem_device);                                                                \
            nk_attention_store_plane_exponents_##scale_type##_metal_(packed, arguments,                                \
                                                                     plane_exponents + 2 * segment * heads + head,     \
                                                                     exponents[0], exponents[1], thread_index);        \
        }                                                                                                              \
        nk_attention_append_finish_metal_(append_counts, packed, arguments, groups, thread_index, partials);           \
    }

nk_define_attention_pack_metal_(nvfp4, metal, e2m1, 2, 16, ue4m3, nk_nvfp4_load_f32_metal_, f16)
nk_define_attention_pack_metal_(mxfp4, metal, e2m1, 2, 32, ue8m0,
                                (nk_attention_load_ue8m0_metal_<nk_e2m1_load_f32_metal_, 16>), bf16)
nk_define_attention_pack_metal_(mxfp6e2m3, metal, e2m3, 1, 32, ue8m0,
                                (nk_attention_load_ue8m0_metal_<nk_e2m3_load_f32_metal_, 32>), bf16)
nk_define_attention_pack_metal_(mxfp6e3m2, metal, e3m2, 1, 32, ue8m0,
                                (nk_attention_load_ue8m0_metal_<nk_e3m2_load_f32_metal_, 32>), bf16)
nk_define_attention_pack_metal_(mxfp8e4m3, metal, e4m3, 1, 32, ue8m0,
                                (nk_attention_load_ue8m0_metal_<nk_e4m3_load_f32_metal_, 32>), bf16)
nk_define_attention_pack_metal_(mxfp8e5m2, metal, e5m2, 1, 32, ue8m0,
                                (nk_attention_load_ue8m0_metal_<nk_e5m2_load_f32_metal_, 32>), bf16)

/** The MX panels of key or value, 64 rows of @p rows from @p key_first, of which @p length
 *  exist, and 32 channels from @p depth_first: a thread of the 128 per row and 16 channels
 *  of a block decodes its scale once, then its 16 codes through @p load_, each scaled
 *  exactly before rounding. */
template <float (&load_)(device uchar const *, uint), uint code_bytes_>
inline void nk_attention_stage_ue8m0_metal_(device uchar const *rows, ulong length,
                                            constant nk_attention_arguments_metal_t &a, uint key_first,
                                            uint depth_first, threadgroup bfloat *right, uint thread_index) {
    uint const key = thread_index / 2, first_channel = depth_first + thread_index % 2 * 16;
    uint const position = key_first + key;
    threadgroup bfloat *destination = right + key * 32 + thread_index % 2 * 16;
    if (position >= length || first_channel >= a.depth) {
        for (uint channel = 0; channel != 16; ++channel) destination[channel] = 0;
        return;
    }
    device uchar const *block = rows + position * a.head_bytes + first_channel / 32 * (code_bytes_ + 1);
    float const scale = nk_attention_rebased_scale_metal_(block[code_bytes_]);
    for (uint channel = 0; channel != 16; ++channel)
        destination[channel] = bfloat(load_(block, first_channel % 32 + channel) * scale);
}

/**
 *  @brief Stamps the @c metal attention of one dtype, the twin of
 *      @c nk_define_attention_baseline_cuda_: its scores, its rows, merge and serial sweeps, its
 *      tile staging, and its packed, split and merge kernels.
 *
 *  Shared rows serve decode segments, a simdgroup per row serves depths up to 256, and deeper
 *  heads, or U8 weights, take the serial kernel's two sweeps. The split passes write each of
 *  @p partitions key ranges of a row to its slot of @p split: the maximum, the weight sum and the
 *  weighted values. Rows on the exact path sweep alone in a complete pass, and the merge takes them
 *  after a split.
 *
 *  @param[in] input_type The dtype the kernels are named after, like @c bf16 or @c mxfp4.
 *  @param[in] isa The capability, @c metal.
 *  @param[in] query_kind How queries read, @c plain, @c ue4m3 or @c ue8m0, whose steps
 *      the body pastes.
 *  @param[in] weights_kind How softmax weights form, @c f32 or @c u8, whose steps the body pastes.
 *  @param[in] query_load A query element from a row of @p query_kind and a channel.
 *  @param[in] plane_load A K or V element from a row and a channel.
 *  @param[in] exact_row The exact path of a row, as
 *      @c nk_attention_exact_row_mxfp4_metal_ takes it.
 *  @param[in] dot_type What a score sums in, @c int for integer codes and @c float otherwise.
 *  @param[in] stage_kind What tiles stage operands in, @c f16, @c bf16 or @c i8.
 *  @param[in] element_bytes Bytes of a plain query element, while key and value rows span the
 *      launch's @c head_bytes, whole blocks and scales included.
 *  @param[in] dimensions_per_value Query codes per byte of a block-scaled row.
 *  @param[in] stage_keys Stages a tile's 64 keys, like @c nk_attention_stage_ue8m0_metal_ a block
 *      per thread, or @c nk_attention_stage_cells_bf16_metal_ a cell per thread.
 */
#define nk_define_attention_baseline_metal_(input_type, isa, query_kind, weights_kind, query_load, plane_load,         \
                                            exact_row, dot_type, stage_kind, element_bytes, dimensions_per_value,      \
                                            stage_keys)                                                                \
    inline float nk_attention_score_##input_type##_metal_(                                                             \
        thread nk_attention_query_##query_kind##_metal_t const &query, device uchar const *key, uint depth,            \
        uint lane) {                                                                                                   \
        dot_type sum = 0;                                                                                              \
        for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)             \
            sum += query_load(query, channel) * plane_load(key, channel);                                              \
        return float(simd_sum(sum));                                                                                   \
    }                                                                                                                  \
    inline float nk_attention_cached_score_##input_type##_metal_(thread float const *query, device uchar const *keys,  \
                                                                 uint depth, uint lane) {                              \
        _Pragma("clang fp contract(off) reassociate(off)") float sum = 0;                                              \
        _Pragma("unroll 8") for (uint index = 0; index != 8; ++index) {                                                \
            uint const channel = lane + index * 32;                                                                    \
            if (channel < depth) sum = fma(query[index], float(plane_load(keys, channel)), sum);                       \
        }                                                                                                              \
        return simd_sum(sum);                                                                                          \
    }                                                                                                                  \
    inline void nk_attention_cache_query_##input_type##_metal_(                                                        \
        thread nk_attention_query_##query_kind##_metal_t const &query, uint depth, uint lane,                          \
        thread float *query_values) {                                                                                  \
        _Pragma("unroll 8") for (uint index = 0; index != 8; ++index) {                                                \
            uint const channel = lane + index * 32;                                                                    \
            if (channel < depth) query_values[index] = query_load(query, channel);                                     \
        }                                                                                                              \
    }                                                                                                                  \
    inline float nk_attention_score_panel_##input_type##_metal_(                                                       \
        thread nk_attention_query_##query_kind##_metal_t const &query, thread float const *query_values,               \
        device uchar const *keys, ulong row_bytes, ulong count, uint subgroup, uint subgroup_count, float multiplier,  \
        uint depth, uint lane, threadgroup float *scratch, float maximum) {                                            \
        bool const cooperative = subgroup_count > 1;                                                                   \
        for (ulong key = subgroup; key < count; key += subgroup_count) {                                               \
            device uchar const *key_row = keys + key * row_bytes;                                                      \
            float const score = (cooperative ? nk_attention_score_##input_type##_metal_(query, key_row, depth, lane)   \
                                             : nk_attention_cached_score_##input_type##_metal_(query_values, key_row,  \
                                                                                               depth, lane)) *         \
                                multiplier;                                                                            \
            if (!lane) scratch[key] = score;                                                                           \
            maximum = max(maximum, score);                                                                             \
        }                                                                                                              \
        return maximum;                                                                                                \
    }                                                                                                                  \
    inline void nk_attention_add_values_##input_type##_metal_(                                                         \
        threadgroup float const *scratch, float maximum, device uchar const *value_rows, ulong row_bytes, ulong count, \
        uint subgroup, uint subgroup_count, uint depth, uint lane, thread float &sum, thread float *values) {          \
        for (ulong key = subgroup; key < count; key += subgroup_count) {                                               \
            float const weight = nk_attention_rounded_weight_##stage_kind##_metal_(                                    \
                nk_attention_weight_##weights_kind##_metal_(scratch[key], maximum));                                   \
            sum += weight;                                                                                             \
            device uchar const *value_row = value_rows + key * row_bytes;                                              \
            _Pragma("unroll 8") for (uint index = 0; index != 8; ++index) {                                            \
                uint const channel = lane + index * 32;                                                                \
                if (channel < depth)                                                                                   \
                    values[index] = fma(weight, float(plane_load(value_row, channel)), values[index]);                 \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    inline nk_attention_query_##query_kind##_metal_t nk_attention_query_row_##input_type##_metal_(                     \
        nk_attention_query_##query_kind##_metal_t queries, constant nk_attention_arguments_metal_t &a,                 \
        thread nk_attention_work_metal_t const &work, ulong row, ulong head) {                                         \
        return nk_attention_query_row_##query_kind##_metal_(queries, a, work, row, head, element_bytes,                \
                                                            dimensions_per_value);                                     \
    }                                                                                                                  \
    inline bool nk_attention_exact_##input_type##_metal_(                                                              \
        thread nk_attention_query_##query_kind##_metal_t const &query, thread nk_attention_work_metal_t const &work,   \
        constant nk_attention_arguments_metal_t &a, ulong local, ulong head, device uchar *output,                     \
        device float *log_sum_exp, uint lane) {                                                                        \
        if (!nk_attention_exact_##query_kind##_metal_(query)) return false;                                            \
        exact_row(query, work, a, local, head, output, log_sum_exp, lane);                                             \
        return true;                                                                                                   \
    }                                                                                                                  \
    inline void nk_attention_write_row_##input_type##_metal_(                                                          \
        thread nk_attention_query_##query_kind##_metal_t const &query, thread float const *values,                     \
        device float *destination, float inverse, uint depth, uint lane) {                                             \
        _Pragma("unroll 8") for (uint index = 0; index != 8; ++index) {                                                \
            uint const channel = lane + index * 32;                                                                    \
            if (channel < depth)                                                                                       \
                destination[channel] = nk_attention_output_##query_kind##_metal_(query, values[index] * inverse);      \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_write_shared_row_##input_type##_metal_(                                                   \
        thread nk_attention_query_##query_kind##_metal_t const &query, threadgroup float const *partials,              \
        device float *destination, float inverse, uint depth, uint lane) {                                             \
        for (uint channel = lane; channel < depth; channel += 32)                                                      \
            destination[channel] = nk_attention_output_##query_kind##_metal_(                                          \
                query, ((partials[channel] + partials[256 + channel]) +                                                \
                        (partials[512 + channel] + partials[768 + channel])) *                                         \
                           inverse);                                                                                   \
    }                                                                                                                  \
    inline void nk_attention_rows_##input_type##_metal_(                                                               \
        nk_attention_query_##query_kind##_metal_t queries, device uchar *output, device float *log_sum_exp,            \
        thread nk_attention_work_metal_t const &work, constant nk_attention_arguments_metal_t &a, ulong head,          \
        uint row_group, uint row_groups, uint warp, uint lane, threadgroup float *scratch, uint subgroup_count,        \
        nk_attention_phase_metal_t phase, device float *split, uint partition, uint partitions) {                      \
        bool const cooperative = subgroup_count > 1;                                                                   \
        uint const depth = uint(a.depth);                                                                              \
        ulong const row_bytes = a.head_bytes;                                                                          \
        uint const subgroup = cooperative ? warp : 0;                                                                  \
        scratch += cooperative ? 0 : warp * 256;                                                                       \
        threadgroup float *maxima = scratch + 256, *sums = maxima + 4, *partials = sums + 4;                           \
        for (ulong local = work.row_begin + (cooperative ? row_group : row_group * 4 + warp); local < work.row_end;    \
             local += cooperative ? row_groups : row_groups * 4) {                                                     \
            ulong const row = work.query_first + local;                                                                \
            nk_attention_query_##query_kind##_metal_t const query = nk_attention_query_row_##input_type##_metal_(      \
                queries, a, work, row, head);                                                                          \
            if (nk_attention_exact_##query_kind##_metal_(query)) {                                                     \
                if (phase == nk_attention_complete_metal_k && !subgroup)                                               \
                    exact_row(query, work, a, local, head, output, log_sum_exp, lane);                                 \
                continue;                                                                                              \
            }                                                                                                          \
            ulong begin, end;                                                                                          \
            nk_attention_row_range_metal_(a, work.first_position + long(local), work.length, begin, end);              \
            device float *split_row = nk_attention_split_row_metal_(a, split, row, head, phase, partition, partitions, \
                                                                    begin, end);                                       \
            float const multiplier = nk_attention_multiplier_##query_kind##_metal_(query, a);                          \
            float query_values[8] = {0};                                                                               \
            if (!cooperative) nk_attention_cache_query_##input_type##_metal_(query, depth, lane, query_values);        \
            float maximum = -INFINITY, sum = 0, values[8] = {0};                                                       \
            for (ulong first = begin; first < nk_attention_maximum_end_##weights_kind##_metal_(phase, begin, end);     \
                 first += 256)                                                                                         \
                maximum = nk_attention_score_panel_##input_type##_metal_(                                              \
                    query, query_values, work.keys + first * row_bytes, row_bytes, min(256ul, end - first), subgroup,  \
                    subgroup_count, multiplier, depth, lane, scratch, maximum);                                        \
            maximum = nk_attention_row_maximum_##weights_kind##_metal_(maximum, split_row, a, partitions, phase,       \
                                                                       maxima, warp, lane);                            \
            if (nk_attention_maximum_pass_##weights_kind##_metal_(maximum, split_row, partition, a, phase, warp,       \
                                                                  lane))                                               \
                continue;                                                                                              \
            for (ulong first = begin; first < end; first += 256) {                                                     \
                ulong const count = min(256ul, end - first);                                                           \
                float const panel_maximum = nk_attention_score_panel_##input_type##_metal_(                            \
                    query, query_values, work.keys + first * row_bytes, row_bytes, count, subgroup, subgroup_count,    \
                    multiplier, depth, lane, scratch, maximum);                                                        \
                nk_attention_rescale_metal_(                                                                           \
                    maximum, nk_attention_panel_maximum_metal_(panel_maximum, maxima, subgroup_count, warp, lane),     \
                    sum, values);                                                                                      \
                nk_attention_add_values_##input_type##_metal_(scratch, maximum, work.values + first * row_bytes,       \
                                                              row_bytes, count, subgroup, subgroup_count, depth, lane, \
                                                              sum, values);                                            \
                if (cooperative) threadgroup_barrier(mem_flags::mem_threadgroup);                                      \
                else simdgroup_barrier(mem_flags::mem_threadgroup);                                                    \
            }                                                                                                          \
            device float *destination = nk_attention_output_row_metal_(output, a, row, head);                          \
            if (!cooperative) {                                                                                        \
                nk_attention_write_row_##input_type##_metal_(                                                          \
                    query, values, destination, nk_attention_normalization_##query_kind##_metal_(query, sum), depth,   \
                    lane);                                                                                             \
                nk_attention_store_row_log_sum_exp_metal_(log_sum_exp, a, row, head, maximum, sum,                     \
                                                          nk_attention_unit_##weights_kind##_metal_k, lane);           \
                simdgroup_barrier(mem_flags::mem_threadgroup);                                                         \
                continue;                                                                                              \
            }                                                                                                          \
            float const total = nk_attention_share_row_metal_(sums, partials, sum, values, depth, warp, lane);         \
            if (!warp && phase == nk_attention_complete_metal_k) {                                                     \
                nk_attention_write_shared_row_##input_type##_metal_(                                                   \
                    query, partials, destination, nk_attention_normalization_##query_kind##_metal_(query, total),      \
                    depth, lane);                                                                                      \
                nk_attention_store_row_log_sum_exp_metal_(log_sum_exp, a, row, head, maximum, total,                   \
                                                          nk_attention_unit_##weights_kind##_metal_k, lane);           \
            }                                                                                                          \
            if (!warp && phase != nk_attention_complete_metal_k)                                                       \
                nk_attention_write_partition_##weights_kind##_metal_(partials, split_row + partition * (a.depth + 2),  \
                                                                     maximum, total, depth, lane);                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_merge_row_##input_type##_metal_(                                                          \
        thread nk_attention_query_##query_kind##_metal_t const &query, device float const *split,                      \
        device uchar *output, device float *log_sum_exp, constant nk_attention_arguments_metal_t &a, ulong row,        \
        ulong head, uint lane) {                                                                                       \
        constexpr uint partitions = 16;                                                                                \
        device float const *parts = split + (row * a.heads + head) * partitions * (a.depth + 2);                       \
        float const local_maximum = lane < partitions ? parts[lane * (a.depth + 2)] : -INFINITY;                       \
        float const local_sum = lane < partitions ? parts[lane * (a.depth + 2) + 1] : 0;                               \
        float const maximum = simd_max(local_maximum);                                                                 \
        float const correction = nk_attention_merge_correction_##weights_kind##_metal_(local_maximum, maximum,         \
                                                                                       local_sum);                     \
        float const sum = simd_sum(local_sum * correction);                                                            \
        float const inverse = nk_attention_normalization_##query_kind##_metal_(query, sum);                            \
        device float *destination = nk_attention_output_row_metal_(output, a, row, head);                              \
        for (uint first = 0; first < a.depth; first += 32) {                                                           \
            uint const channel = first + lane;                                                                         \
            float value = 0;                                                                                           \
            for (uint part = 0; part < partitions; ++part) {                                                           \
                float const factor = simd_shuffle(correction, part);                                                   \
                if (channel < a.depth) value = fma(parts[part * (a.depth + 2) + 2 + channel], factor, value);          \
            }                                                                                                          \
            if (channel < a.depth)                                                                                     \
                destination[channel] = nk_attention_output_##query_kind##_metal_(query, value * inverse);              \
        }                                                                                                              \
        nk_attention_store_row_log_sum_exp_metal_(log_sum_exp, a, row, head, maximum, sum,                             \
                                                  nk_attention_unit_##weights_kind##_metal_k, lane);                   \
    }                                                                                                                  \
    inline void nk_attention_merge_##input_type##_metal_(                                                              \
        nk_attention_query_##query_kind##_metal_t queries, device uchar const *packed, device uchar *output,           \
        device uint const *query_offsets, constant nk_attention_arguments_metal_t &a, device float *log_sum_exp,       \
        device float const *split, uint2 group, uint2 groups, uint lane) {                                             \
        ulong const segments = nk_attention_segments_metal_(packed, a), row_bytes = a.head_bytes;                      \
        for (ulong pair = group.x; pair < segments * a.heads; pair += groups.x) {                                      \
            ulong const head = pair % a.heads;                                                                         \
            nk_attention_work_metal_t work;                                                                            \
            if (!nk_attention_work_metal_(packed, query_offsets, a, segments, pair, row_bytes, work)) continue;        \
            for (ulong local = work.row_begin + group.y; local < work.row_end; local += groups.y) {                    \
                ulong const row = work.query_first + local;                                                            \
                nk_attention_query_##query_kind##_metal_t const query = nk_attention_query_row_##input_type##_metal_(  \
                    queries, a, work, row, head);                                                                      \
                if (nk_attention_exact_##input_type##_metal_(query, work, a, local, head, output, log_sum_exp, lane))  \
                    continue;                                                                                          \
                nk_attention_merge_row_##input_type##_metal_(query, split, output, log_sum_exp, a, row, head, lane);   \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_sweep_row_##input_type##_metal_(                                                          \
        thread nk_attention_query_##query_kind##_metal_t const &query, thread nk_attention_work_metal_t const &work,   \
        constant nk_attention_arguments_metal_t &a, ulong local, ulong head, device uchar *output,                     \
        device float *log_sum_exp, uint lane) {                                                                        \
        _Pragma("clang fp contract(off) reassociate(off)") uint const depth = uint(a.depth);                           \
        ulong const row = work.query_first + local, row_bytes = a.head_bytes;                                          \
        float const multiplier = nk_attention_multiplier_##query_kind##_metal_(query, a);                              \
        device float *result = nk_attention_output_row_metal_(output, a, row, head);                                   \
        ulong begin, end;                                                                                              \
        nk_attention_row_range_metal_(a, work.first_position + long(local), work.length, begin, end);                  \
        float maximum = -INFINITY;                                                                                     \
        for (ulong position = begin; position < end; ++position)                                                       \
            maximum = max(maximum, nk_attention_score_##input_type##_metal_(query, work.keys + position * row_bytes,   \
                                                                            depth, lane) *                             \
                                       multiplier);                                                                    \
        for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)             \
            result[channel] = 0;                                                                                       \
        float weights_sum = 0;                                                                                         \
        for (ulong position = begin; position < end; ++position) {                                                     \
            float const score = nk_attention_score_##input_type##_metal_(query, work.keys + position * row_bytes,      \
                                                                         depth, lane);                                 \
            float const weight = nk_attention_rounded_weight_##stage_kind##_metal_(                                    \
                nk_attention_sweep_weight_##weights_kind##_metal_(score, multiplier, maximum));                        \
            weights_sum += weight;                                                                                     \
            device uchar const *value_row = work.values + position * row_bytes;                                        \
            for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)         \
                result[channel] = fma(weight, float(plane_load(value_row, channel)), result[channel]);                 \
        }                                                                                                              \
        float const inverse = nk_attention_normalization_##query_kind##_metal_(query, weights_sum);                    \
        for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)             \
            result[channel] = nk_attention_output_##query_kind##_metal_(query, result[channel] * inverse);             \
        nk_attention_store_row_log_sum_exp_metal_(log_sum_exp, a, row, head, maximum, weights_sum,                     \
                                                  nk_attention_unit_##weights_kind##_metal_k, lane);                   \
    }                                                                                                                  \
    inline void nk_attention_fallback_##input_type##_metal_(                                                           \
        nk_attention_query_##query_kind##_metal_t queries, device uchar const *packed, device uchar *output,           \
        device uint const *query_offsets, constant nk_attention_arguments_metal_t &a, device float *log_sum_exp,       \
        uint2 group, uint2 groups, uint warp, uint lane, threadgroup float *scratch) {                                 \
        ulong const segments = nk_attention_segments_metal_(packed, a), row_bytes = a.head_bytes;                      \
        for (ulong pair = group.x; pair < segments * a.heads; pair += groups.x) {                                      \
            ulong const head = pair % a.heads;                                                                         \
            nk_attention_work_metal_t work;                                                                            \
            if (!nk_attention_work_metal_(packed, query_offsets, a, segments, pair, row_bytes, work)) continue;        \
            if (a.depth <= 256 && work.queries <= 4) {                                                                 \
                nk_attention_rows_##input_type##_metal_(queries, output, log_sum_exp, work, a, head, group.y,          \
                                                        groups.y, warp, lane, scratch, 4,                              \
                                                        nk_attention_complete_metal_k, nullptr, 0, 1);                 \
                continue;                                                                                              \
            }                                                                                                          \
            if (nk_attention_lone_rows_##weights_kind##_metal_(a)) {                                                   \
                nk_attention_rows_##input_type##_metal_(queries, output, log_sum_exp, work, a, head, group.y,          \
                                                        groups.y, warp, lane, scratch, 1,                              \
                                                        nk_attention_complete_metal_k, nullptr, 0, 1);                 \
                continue;                                                                                              \
            }                                                                                                          \
            for (ulong local = work.row_begin + ulong(group.y) * 4 + warp; local < work.row_end;                       \
                 local += ulong(groups.y) * 4) {                                                                       \
                nk_attention_query_##query_kind##_metal_t const query = nk_attention_query_row_##input_type##_metal_(  \
                    queries, a, work, work.query_first + local, head);                                                 \
                if (nk_attention_exact_##input_type##_metal_(query, work, a, local, head, output, log_sum_exp, lane))  \
                    continue;                                                                                          \
                nk_attention_sweep_row_##input_type##_metal_(query, work, a, local, head, output, log_sum_exp, lane);  \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_split_##input_type##_metal_(                                                              \
        constant nk_attention_arguments_metal_t &arguments, uint3 group, uint3 groups, uint warp, uint lane,           \
        threadgroup float *scratch, nk_attention_phase_metal_t phase) {                                                \
        device uchar const *packed = (device uchar const *)arguments.packed;                                           \
        device uint const *query_offsets = (device uint const *)arguments.query_offsets;                               \
        nk_attention_query_##query_kind##_metal_t const queries = nk_attention_queries_##query_kind##_metal_(          \
            arguments);                                                                                                \
        ulong const segments = nk_attention_segments_metal_(packed, arguments);                                        \
        for (ulong pair = group.x; pair < segments * arguments.heads; pair += groups.x) {                              \
            nk_attention_work_metal_t work;                                                                            \
            if (!nk_attention_work_metal_(packed, query_offsets, arguments, segments, pair, arguments.head_bytes,      \
                                          work))                                                                       \
                continue;                                                                                              \
            nk_attention_rows_##input_type##_metal_(queries, nullptr, nullptr, work, arguments,                        \
                                                    pair % arguments.heads, group.y, groups.y, warp, lane, scratch, 4, \
                                                    phase, (device float *)arguments.split, group.z, groups.z);        \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_stage_cells_##input_type##_metal_(                                                        \
        device uchar const *rows, ulong length, constant nk_attention_arguments_metal_t &a, uint key_first,            \
        uint depth_first, threadgroup nk_attention_stage_##stage_kind##_metal_t *right, uint thread_index) {           \
        constexpr uint step = 64 / sizeof(nk_attention_stage_##stage_kind##_metal_t);                                  \
        for (uint cell = thread_index; cell < 64 * step; cell += 128) {                                                \
            uint const position = key_first + cell / step, channel = depth_first + cell % step;                        \
            float value = 0;                                                                                           \
            if (position < length && channel < a.depth)                                                                \
                value = float(plane_load(rows + position * a.head_bytes, channel));                                    \
            right[cell] = nk_attention_stage_##stage_kind##_metal_t(value);                                            \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_stage_queries_and_keys_##input_type##_metal_(                                             \
        nk_attention_query_##query_kind##_metal_t queries, thread nk_attention_work_metal_t const &work,               \
        constant nk_attention_arguments_metal_t &a, uint head, uint row_first, uint key_first, uint depth_first,       \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *left,                                                   \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *right, threadgroup int const *bases,                    \
        uint thread_index) {                                                                                           \
        constexpr uint step = 64 / sizeof(nk_attention_stage_##stage_kind##_metal_t);                                  \
        for (uint cell = thread_index; cell < 32 * step; cell += 128) {                                                \
            uint const row = cell / step, channel = cell % step, local = row_first + row;                              \
            float value = 0;                                                                                           \
            if (local < work.queries && depth_first + channel < a.depth)                                               \
                value = float(query_load(                                                                              \
                    nk_attention_staged_query_##query_kind##_metal_(queries, a, work.query_first + local, head,        \
                                                                    element_bytes, dimensions_per_value, bases[row]),  \
                    depth_first + channel));                                                                           \
            left[cell] = nk_attention_stage_##stage_kind##_metal_t(value);                                             \
        }                                                                                                              \
        stage_keys(work.keys, work.length, a, key_first, depth_first, right, thread_index);                            \
    }                                                                                                                  \
    kernel void nk_attention_packed_##input_type##_##isa##_kernel_(                                                    \
        constant nk_attention_arguments_metal_t &arguments [[buffer(0)]],                                              \
        uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],                          \
        uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                       \
        threadgroup float scratch[1288];                                                                               \
        nk_attention_fallback_##input_type##_metal_(                                                                   \
            nk_attention_queries_##query_kind##_metal_(arguments), (device uchar const *)arguments.packed,             \
            (device uchar *)arguments.output, (device uint const *)arguments.query_offsets, arguments,                 \
            (device float *)arguments.log_sum_exp, group, groups, warp, lane, scratch);                                \
    }                                                                                                                  \
    kernel void nk_attention_split_##input_type##_##isa##_kernel_(                                                     \
        constant nk_attention_arguments_metal_t &arguments [[buffer(0)]],                                              \
        uint3 group [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],                          \
        uint warp [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                       \
        threadgroup float scratch[1288];                                                                               \
        nk_attention_split_##input_type##_metal_(arguments, group, groups, warp, lane, scratch,                        \
                                                 nk_attention_partition_metal_k);                                      \
    }                                                                                                                  \
    kernel void nk_attention_merge_##input_type##_##isa##_kernel_(                                                     \
        constant nk_attention_arguments_metal_t &arguments [[buffer(0)]],                                              \
        uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                                                     \
        nk_attention_merge_##input_type##_metal_(                                                                      \
            nk_attention_queries_##query_kind##_metal_(arguments), (device uchar const *)arguments.packed,             \
            (device uchar *)arguments.output, (device uint const *)arguments.query_offsets, arguments,                 \
            (device float *)arguments.log_sum_exp, (device float const *)arguments.split, group, groups, lane);        \
    }

/*  The pieces each dtype's stamp varies: how its queries read, how its weights form, its loads, its
 *  exact path, what its scores sum in, what tiles stage it in, and its element sizes. */

using nk_attention_stage_f16_metal_t = half;
using nk_attention_stage_bf16_metal_t = bfloat;
using nk_attention_stage_i8_metal_t = int8_t;

/** The NVFP4 panel, a thread of the 128 per key and 16-channel block: its scale decodes once, then
 *  its 16 codes, each times the scale exactly in @c half, as both are normal. */
inline void nk_attention_stage_blocks_nvfp4_metal_(device uchar const *rows, ulong length,
                                                   constant nk_attention_arguments_metal_t &a, uint key_first,
                                                   uint depth_first, threadgroup half *right, uint thread_index) {
    uint const key = thread_index / 2, first_channel = depth_first + thread_index % 2 * 16;
    uint const position = key_first + key;
    threadgroup half *destination = right + key * 32 + thread_index % 2 * 16;
    if (position >= length || first_channel >= a.depth) {
        for (uint channel = 0; channel != 16; ++channel) destination[channel] = 0;
        return;
    }
    device uchar const *block = rows + position * a.head_bytes + first_channel / 16 * 9;
    half const scale = half(as_type<float>(nk_ue4m3_to_f32_metal_(block[8])));
    for (uint pair = 0; pair != 8; ++pair) {
        uint const codes = block[pair];
        destination[2 * pair] = half(as_type<float>(nk_e2m1_nibble_to_f32_metal_(codes & 15))) * scale;
        destination[2 * pair + 1] = half(as_type<float>(nk_e2m1_nibble_to_f32_metal_(codes >> 4))) * scale;
    }
}

/** @c nk_attention_stage_blocks_nvfp4_metal_ for values, staging blocks of NaN scale as zeros, as
 *  a NaN times a hidden row's zero weight would still reach it, for
 *  @c nk_attention_value_nans_ue4m3_metal_ to set the cells of the rows that see one. */
inline void nk_attention_stage_values_nvfp4_metal_(device uchar const *rows, ulong length,
                                                   constant nk_attention_arguments_metal_t &a, uint key_first,
                                                   uint depth_first, threadgroup half *right, uint thread_index) {
    uint const position = key_first + thread_index / 2, first_channel = depth_first + thread_index % 2 * 16;
    if (position < length && first_channel < a.depth &&
        (rows[position * a.head_bytes + first_channel / 16 * 9 + 8] & 0x7F) == 0x7F) {
        threadgroup half *destination = right + thread_index / 2 * 32 + thread_index % 2 * 16;
        for (uint channel = 0; channel != 16; ++channel) destination[channel] = 0;
        return;
    }
    nk_attention_stage_blocks_nvfp4_metal_(rows, length, a, key_first, depth_first, right, thread_index);
}

nk_define_attention_baseline_metal_(bf16, metal, plain, f32, nk_bf16_load_f32_metal_, nk_bf16_load_f32_metal_,
                                    nk_attention_exact_row_plain_metal_, float, bf16, 2, 1,
                                    nk_attention_stage_cells_bf16_metal_)
nk_define_attention_baseline_metal_(f16, metal, plain, f32, nk_f16_load_f32_metal_, nk_f16_load_f32_metal_,
                                    nk_attention_exact_row_plain_metal_, float, f16, 2, 1,
                                    nk_attention_stage_cells_f16_metal_)
nk_define_attention_baseline_metal_(e4m3, metal, plain, f32, nk_e4m3_load_f32_metal_, nk_e4m3_load_f32_metal_,
                                    nk_attention_exact_row_plain_metal_, float, f16, 1, 1,
                                    nk_attention_stage_cells_e4m3_metal_)
nk_define_attention_baseline_metal_(i8, metal, plain, u8, nk_i8_load_i32_metal_, nk_i8_load_i32_metal_,
                                    nk_attention_exact_row_plain_metal_, int, i8, 1, 1,
                                    nk_attention_stage_cells_i8_metal_)
nk_define_attention_baseline_metal_(nvfp4, metal, ue4m3, f32, nk_attention_query_nvfp4_metal_, nk_nvfp4_load_f32_metal_,
                                    nk_attention_exact_row_nvfp4_metal_, float, f16, 2, 2,
                                    nk_attention_stage_blocks_nvfp4_metal_)
nk_define_attention_baseline_metal_(mxfp4, metal, ue8m0, f32, nk_attention_query_mxfp4_metal_,
                                    (nk_attention_load_ue8m0_metal_<nk_e2m1_load_f32_metal_, 16>),
                                    nk_attention_exact_row_mxfp4_metal_, float, bf16, 2, 2,
                                    (nk_attention_stage_ue8m0_metal_<nk_e2m1_load_f32_metal_, 16>))
nk_define_attention_baseline_metal_(mxfp6e2m3, metal, ue8m0, f32, nk_attention_query_mxfp6e2m3_metal_,
                                    (nk_attention_load_ue8m0_metal_<nk_e2m3_load_f32_metal_, 32>),
                                    nk_attention_exact_row_mxfp6e2m3_metal_, float, bf16, 2, 1,
                                    (nk_attention_stage_ue8m0_metal_<nk_e2m3_load_f32_metal_, 32>))
nk_define_attention_baseline_metal_(mxfp6e3m2, metal, ue8m0, f32, nk_attention_query_mxfp6e3m2_metal_,
                                    (nk_attention_load_ue8m0_metal_<nk_e3m2_load_f32_metal_, 32>),
                                    nk_attention_exact_row_mxfp6e3m2_metal_, float, bf16, 2, 1,
                                    (nk_attention_stage_ue8m0_metal_<nk_e3m2_load_f32_metal_, 32>))
nk_define_attention_baseline_metal_(mxfp8e4m3, metal, ue8m0, f32, nk_attention_query_mxfp8e4m3_metal_,
                                    (nk_attention_load_ue8m0_metal_<nk_e4m3_load_f32_metal_, 32>),
                                    nk_attention_exact_row_mxfp8e4m3_metal_, float, bf16, 2, 1,
                                    (nk_attention_stage_ue8m0_metal_<nk_e4m3_load_f32_metal_, 32>))
nk_define_attention_baseline_metal_(mxfp8e5m2, metal, ue8m0, f32, nk_attention_query_mxfp8e5m2_metal_,
                                    (nk_attention_load_ue8m0_metal_<nk_e5m2_load_f32_metal_, 32>),
                                    nk_attention_exact_row_mxfp8e5m2_metal_, float, bf16, 2, 1,
                                    (nk_attention_stage_ue8m0_metal_<nk_e5m2_load_f32_metal_, 32>))

kernel void nk_attention_weights_i8_metal_kernel_(constant nk_attention_arguments_metal_t &arguments [[buffer(0)]],
                                                  uint3 group [[threadgroup_position_in_grid]],
                                                  uint3 groups [[threadgroups_per_grid]],
                                                  uint warp [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[1288];
    nk_attention_split_i8_metal_(arguments, group, groups, warp, lane, scratch, nk_attention_values_metal_k);
}

/** Stages a 64-key panel of key or value, rows of @p rows from @p key_first of which @p length
 *  exist, 32 channels from @p depth_first, into @p right, as each plane's stage below does. */
template <typename stage_type_>
using nk_attention_stage_metal_t = void(device uchar const *rows, ulong length,
                                        constant nk_attention_arguments_metal_t &a, uint key_first, uint depth_first,
                                        threadgroup stage_type_ *right, uint thread_index);

inline void nk_attention_stage_values_bf16_metal_(device uchar const *rows, ulong length,
                                                  constant nk_attention_arguments_metal_t &a, uint key_first,
                                                  uint depth_first, threadgroup bfloat *right, uint thread_index) {
    ulong const row_bytes = a.head_bytes;
    for (uint cell = thread_index; cell < 64 * 32; cell += 128) {
        uint const position = key_first + cell / 32, channel = depth_first + cell % 32;
        float const value = position < length && channel < a.depth
                                ? nk_bf16_load_f32_metal_(rows + position * row_bytes, channel)
                                : 0;
        right[cell] = bfloat(value);
    }
}

inline void nk_attention_stage_values_f16_metal_(device uchar const *rows, ulong length,
                                                 constant nk_attention_arguments_metal_t &a, uint key_first,
                                                 uint depth_first, threadgroup half *right, uint thread_index) {
    ulong const row_bytes = a.head_bytes;
    for (uint cell = thread_index; cell < 64 * 32; cell += 128) {
        uint const position = key_first + cell / 32, channel = depth_first + cell % 32;
        float const value = position < length && channel < a.depth
                                ? nk_f16_load_f32_metal_(rows + position * row_bytes, channel)
                                : 0;
        right[cell] = half(value);
    }
}

inline void nk_attention_stage_values_e4m3_metal_(device uchar const *rows, ulong length,
                                                  constant nk_attention_arguments_metal_t &a, uint key_first,
                                                  uint depth_first, threadgroup half *right, uint thread_index) {
    ulong const row_bytes = a.head_bytes;
    for (uint cell = thread_index; cell < 64 * 32; cell += 128) {
        uint const position = key_first + cell / 32, channel = depth_first + cell % 32;
        float const value = position < length && channel < a.depth
                                ? nk_e4m3_load_f32_metal_(rows + position * row_bytes, channel)
                                : 0;
        right[cell] = half(value);
    }
}

inline void nk_attention_stage_values_i8_metal_(device uchar const *rows, ulong length,
                                                constant nk_attention_arguments_metal_t &a, uint key_first,
                                                uint depth_first, threadgroup int8_t *right, uint thread_index) {
    ulong const row_bytes = a.head_bytes;
    for (uint cell = thread_index; cell < 64 * 32; cell += 128) {
        uint const position = key_first + cell / 32, channel = depth_first + cell % 32;
        float const value = position < length && channel < a.depth
                                ? float(nk_i8_load_i32_metal_(rows + position * row_bytes, channel))
                                : 0;
        right[cell] = int8_t(value);
    }
}

/** Folds a panel of scores, each row under its multiplier from @p multipliers, into each tile row's
 *  running maximum, recording its correction, over the keys from @p keys_begin to @p keys_end that
 *  the band shows to the thread's row, none for rows past the queries, and returns the new maximum
 *  to the four threads of the row. */
inline float nk_attention_maximum_metal_(threadgroup float const *scores, threadgroup float *maximum,
                                         threadgroup float *corrections, threadgroup float const *multipliers,
                                         uint key_first, uint keys_begin, uint keys_end, uint thread_index) {
    uint const row = thread_index / 4, lane = thread_index % 4;
    float value = -INFINITY;
    for (uint column = lane; column < 64; column += 4)
        if (key_first + column >= keys_begin && key_first + column < keys_end)
            value = max(value, scores[row * 64 + column] * multipliers[row]);
    value = max(value, simd_shuffle_xor(value, 1));
    value = max(value, simd_shuffle_xor(value, 2));
    float const previous = maximum[row], next = max(previous, value);
    // The row's four threads read the old maximum before its first thread overwrites it
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) corrections[row] = previous == next ? 1 : fast::exp2(previous - next), maximum[row] = next;
    return next;
}

/*  Each weight type folds a panel of scores into each tile row's maximum, then turns them into its
 *  weights, and folds the sum of the staged weights into each tile row's running sum, over the keys
 *  from @p keys_begin to @p keys_end that the band shows to the thread's row. The tiles' softmax
 *  takes the hardware @c fast::exp2, measured faster than @c nk_exp2_metal_ and as close. */

inline void nk_attention_weights_bf16_metal_(threadgroup float const *scores, threadgroup bfloat *weights,
                                             threadgroup float *maximum, threadgroup float *corrections,
                                             threadgroup float *sums, threadgroup float const *multipliers,
                                             uint key_first, uint keys_begin, uint keys_end, uint thread_index) {
#pragma clang fp contract(off) reassociate(off)
    uint const row = thread_index / 4, lane = thread_index % 4;
    float const next = nk_attention_maximum_metal_(scores, maximum, corrections, multipliers, key_first, keys_begin,
                                                   keys_end, thread_index);
    float sum = 0;
    for (uint column = lane; column < 64; column += 4) {
        float const probability = key_first + column >= keys_begin && key_first + column < keys_end
                                      ? fast::exp2(scores[row * 64 + column] * multipliers[row] - next)
                                      : 0;
        bfloat const weight = bfloat(probability);
        weights[row * 64 + column] = weight, sum += float(weight);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    if (!lane) sums[row] = sums[row] * corrections[row] + sum;
}

inline void nk_attention_weights_f16_metal_(threadgroup float const *scores, threadgroup half *weights,
                                            threadgroup float *maximum, threadgroup float *corrections,
                                            threadgroup float *sums, threadgroup float const *multipliers,
                                            uint key_first, uint keys_begin, uint keys_end, uint thread_index) {
#pragma clang fp contract(off) reassociate(off)
    uint const row = thread_index / 4, lane = thread_index % 4;
    float const next = nk_attention_maximum_metal_(scores, maximum, corrections, multipliers, key_first, keys_begin,
                                                   keys_end, thread_index);
    float sum = 0;
    for (uint column = lane; column < 64; column += 4) {
        float const probability = key_first + column >= keys_begin && key_first + column < keys_end
                                      ? fast::exp2(scores[row * 64 + column] * multipliers[row] - next)
                                      : 0;
        half const weight = half(probability);
        weights[row * 64 + column] = weight, sum += float(weight);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    if (!lane) sums[row] = sums[row] * corrections[row] + sum;
}

/** U8 weights, round(255 · p), staged offset by −128 as @c int8_t. */
inline void nk_attention_weights_i8_metal_(threadgroup float const *scores, threadgroup int8_t *weights,
                                           threadgroup float *maximum, threadgroup float *corrections,
                                           threadgroup float *sums, threadgroup float const *multipliers,
                                           uint key_first, uint keys_begin, uint keys_end, uint thread_index) {
#pragma clang fp contract(off) reassociate(off)
    uint const row = thread_index / 4, lane = thread_index % 4;
    float const next = nk_attention_maximum_metal_(scores, maximum, corrections, multipliers, key_first, keys_begin,
                                                   keys_end, thread_index);
    float sum = 0;
    for (uint column = lane; column < 64; column += 4) {
        float const probability = key_first + column >= keys_begin && key_first + column < keys_end
                                      ? fast::exp2(scores[row * 64 + column] * multipliers[row] - next)
                                      : 0;
        int const weight = int(floor(probability * 255.0f + 0.5f));
        weights[row * 64 + column] = int8_t(weight - 128), sum += float(weight);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    if (!lane) sums[row] = sums[row] * corrections[row] + sum;
}

/** The row and channel of output slot @p slot of thread @p thread_index, as
 *  @c nk_attention_accumulate_metal_ lays them out. */
inline bool nk_attention_cell_metal_(uint slot, uint thread_index, thread uint &row, thread uint &channel) {
    uint const cell = thread_index + slot % 8 * 128;
    row = cell / 32, channel = slot / 8 * 32 + cell % 32;
    return true;
}

/** Zeroes the window's rows of a tile's outputs, @p outputs holding its first row, for the panels
 *  to accumulate into. */
inline void nk_attention_zero_outputs_metal_(device float *outputs, thread nk_attention_work_metal_t const &work,
                                             uint row_first, uint depth, uint output_stride, uint thread_index) {
    for (uint cell = thread_index; cell < 32 * depth; cell += 128) {
        uint const local = row_first + cell / depth, channel = cell % depth;
        if (local >= work.row_begin && local < work.row_end) outputs[(cell / depth) * output_stride + channel] = 0;
    }
}

/** Where a tile keeps its output rows between panels: in registers up to depth 128, or in the
 *  output rows themselves past it. */
enum nk_attention_accumulation_metal_t {
    nk_attention_accumulate_device_metal_k,
    nk_attention_accumulate_registers_metal_k,
};

/** Finds the panels a tile from @p row_first spans and the keys the band shows the thread's row,
 *  and resets each tile row's maximum, sum, correction, multiplier and base. */
inline void nk_attention_tile_begin_metal_(constant nk_attention_arguments_metal_t &a,
                                           thread nk_attention_work_metal_t const &work, uint row_first,
                                           uint thread_index, threadgroup float *maximum,
                                           threadgroup float *corrections, threadgroup float *sums,
                                           threadgroup float *multipliers, threadgroup int *bases,
                                           thread uint &panel_begin, thread uint &panel_end, thread uint &keys_begin,
                                           thread uint &keys_end) {
    ulong key_begin, key_end, row_keys_begin = 0, row_keys_end = 0;
    nk_attention_tile_keys_metal_(a, work.first_position + long(row_first),
                                  work.first_position + long(min(ulong(row_first) + 32, work.queries) - 1), work.length,
                                  key_begin, key_end);
    panel_end = uint(key_end), panel_begin = key_begin < key_end ? uint(key_begin) & ~63u : panel_end;
    // A thread folds a quarter of a row's columns, whose keys hold across the tile's panels
    uint const row = thread_index / 4;
    if (row_first + row < work.queries)
        nk_attention_row_range_metal_(a, work.first_position + long(row_first + row), work.length, row_keys_begin,
                                      row_keys_end);
    keys_begin = uint(row_keys_begin), keys_end = uint(row_keys_end);
    if (thread_index < 32) {
        maximum[thread_index] = -INFINITY, sums[thread_index] = 0, corrections[thread_index] = 1;
        multipliers[thread_index] = 0, bases[thread_index] = 0;
    }
}

/** Stores the log-sum-exp of each of the window's rows of a tile from @p row_first, whose weights
 *  are each @p unit for a probability of one. */
inline void nk_attention_store_tile_log_sum_exp_metal_(device float *log_sum_exp,
                                                       constant nk_attention_arguments_metal_t &a,
                                                       thread nk_attention_work_metal_t const &work, uint row_first,
                                                       uint head, threadgroup float const *maximum,
                                                       threadgroup float const *sums, float unit, uint thread_index) {
    if (thread_index < 32 && row_first + thread_index >= work.row_begin && row_first + thread_index < work.row_end)
        nk_attention_store_log_sum_exp_metal_(
            log_sum_exp, a, work.query_first + row_first + thread_index, head,
            nk_attention_log_sum_exp_metal_(maximum[thread_index], sums[thread_index], unit));
}

/*  Each scale kind sets to NaN the P · V cells in @p scores, each thread its own as
 *  @c nk_attention_cell_metal_ lays them out, of the rows that see a key whose V block its values
 *  stage weighed as zeros for a NaN scale: NVFP4 values stage such blocks, and MX ones none, as a
 *  NaN scale leaves their plane raw and its rows to the exact path. */

inline void nk_attention_value_nans_plain_metal_(thread nk_attention_work_metal_t const &,
                                                 constant nk_attention_arguments_metal_t &, uint, uint, uint,
                                                 threadgroup float *, uint) {}

inline void nk_attention_value_nans_ue8m0_metal_(thread nk_attention_work_metal_t const &,
                                                 constant nk_attention_arguments_metal_t &, uint, uint, uint,
                                                 threadgroup float *, uint) {}

inline void nk_attention_value_nans_ue4m3_metal_(thread nk_attention_work_metal_t const &work,
                                                 constant nk_attention_arguments_metal_t &a, uint row_first,
                                                 uint key_first, uint depth_first, threadgroup float *scores,
                                                 uint thread_index) {
    uint const lane = thread_index % 32;
    uint nans[2][2];
    for (uint block = 0; block != 2; ++block)
        for (uint word = 0; word != 2; ++word) {
            ulong const position = key_first + word * 32 + lane;
            uint const first_channel = depth_first + block * 16;
            bool const nan = position < work.length && first_channel < a.depth &&
                             (work.values[position * a.head_bytes + first_channel / 16 * 9 + 8] & 0x7F) == 0x7F;
            nans[block][word] = simd_or(nan ? 1u << lane : 0u);
        }
    // A lane's cells all lie in one channel, so in one of the two blocks
    uint const block = lane / 16;
    if (!(nans[block][0] | nans[block][1])) return;
    for (uint index = 0; index != 8; ++index) {
        uint const row = thread_index / 32 + index * 4;
        if (row_first + row >= work.queries) continue;
        ulong begin, end;
        nk_attention_row_range_metal_(a, work.first_position + long(row_first + row), work.length, begin, end);
        for (uint word = 0; word != 2; ++word) {
            ulong const first = key_first + word * 32;
            uint const low = begin > first ? uint(min(begin - first, 32ul)) : 0;
            uint const high = end > first ? uint(min(end - first, 32ul)) : 0;
            uint const visible = low < high ? (0xFFFFFFFFu >> (32 - (high - low))) << low : 0;
            if (visible & nans[block][word]) scores[thread_index + index * 128] = NAN;
        }
    }
}

/**
 *  @brief Stamps the packed attention of one dtype on a tiled capability, the twin of
 *  @c nk_define_attention_packed_simt_: Q · K and P · V of 32-row tiles and 64-key panels on the
 *      capability's matrices, with the online softmax between them, and the kernel over them.
 *
 *  Tiles are cut at multiples of 32 rows within each segment and staged whole, and only the
 *  window's rows are stored. U8 weights take the maximum over every panel first, and decode
 *  segments of up to four queries take the rows kernel. Each row's multiplier and base land in @c
 *  multipliers and @c bases, and rows on the exact path sweep alone after their tile. Tiles keep
 *  their outputs in registers up to depth 128 and in the output rows past it.
 *
 *  @param[in] input_type The dtype the kernel is named after, like @c f16 or @c mxfp4.
 *  @param[in] isa The capability, like @c apple10, whose @c nk_attention_qk_*, values, outputs and
 *      cell steps the tile pastes.
 *  @param[in] stage_kind What operands and weights stage in, @c f16, @c bf16 or @c i8.
 *  @param[in] query_kind How queries read, @c plain, @c ue4m3 or @c ue8m0.
 *  @param[in] weights_kind How softmax weights form, @c f32 or @c u8.
 *  @param[in] values_kind Whose weighted-value steps the tile pastes: @c staged, or @c f16 and
 *      @c bf16 where the capability reads values in place.
 *  @param[in] stage_values Stages a panel of values, like @c nk_attention_stage_values_e4m3_metal_;
 *      rows span the launch's @c head_bytes.
 *  @param[in] score_tile The Q · K of a tile and a panel, the stamped
 *      @c nk_attention_scores_<type>_<isa>_ or a capability's own.
 */
#define nk_define_attention_packed_metal_(input_type, isa, stage_kind, query_kind, weights_kind, values_kind,          \
                                          stage_values, score_tile)                                                    \
    inline void nk_attention_scores_##input_type##_##isa##_(                                                           \
        nk_attention_query_##query_kind##_metal_t queries, thread nk_attention_work_metal_t const &work,               \
        constant nk_attention_arguments_metal_t &a, uint head, uint row_first, uint key_first,                         \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *left,                                                   \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *right, threadgroup float *scores,                       \
        threadgroup int const *bases, uint thread_index, uint warp) {                                                  \
        nk_attention_qk_##stage_kind##_##isa##_t sums = nk_attention_qk_begin_##stage_kind##_##isa##_();               \
        for (uint depth_first = 0; depth_first < a.depth;                                                              \
             depth_first += 64 / sizeof(nk_attention_stage_##stage_kind##_metal_t)) {                                  \
            nk_attention_stage_queries_and_keys_##input_type##_metal_(queries, work, a, head, row_first, key_first,    \
                                                                      depth_first, left, right, bases, thread_index);  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
            nk_attention_qk_step_##stage_kind##_##isa##_(sums, left, right, warp);                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
        nk_attention_qk_end_##stage_kind##_##isa##_(sums, scores, warp);                                               \
    }                                                                                                                  \
    inline void nk_attention_accumulate_##input_type##_##isa##_(                                                       \
        thread float *output, thread nk_attention_work_metal_t const &work,                                            \
        constant nk_attention_arguments_metal_t &a, uint row_first, uint key_first,                                    \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *left,                                                   \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *right, threadgroup float *scores,                       \
        threadgroup float const *corrections, uint thread_index, uint warp) {                                          \
        if (nk_attention_outputs_##values_kind##_##isa##_(output, work, a, key_first, left, corrections)) return;      \
        _Pragma("unroll 4") for (uint depth_chunk = 0; depth_chunk != 4; ++depth_chunk) {                              \
            uint const depth_first = depth_chunk * 32;                                                                 \
            if (depth_first >= a.depth) continue;                                                                      \
            nk_attention_values_##values_kind##_##isa##_<nk_attention_stage_##stage_kind##_metal_t, stage_values>(     \
                work, a, key_first, depth_first, left, right, scores, thread_index, warp);                             \
            nk_attention_value_nans_##query_kind##_metal_(work, a, row_first, key_first, depth_first, scores,          \
                                                          thread_index);                                               \
            _Pragma("unroll 8") for (uint index = 0; index != 8; ++index) {                                            \
                uint const cell = thread_index + index * 128, slot = depth_chunk * 8 + index;                          \
                output[slot] = output[slot] * corrections[cell / 32] + scores[cell];                                   \
            }                                                                                                          \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_accumulate_rows_##input_type##_##isa##_(                                                  \
        device float *outputs, uint output_stride, thread nk_attention_work_metal_t const &work,                       \
        constant nk_attention_arguments_metal_t &a, uint row_first, uint key_first,                                    \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *left,                                                   \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *right, threadgroup float *scores,                       \
        threadgroup float const *corrections, uint thread_index, uint warp) {                                          \
        uint const depth = uint(a.depth);                                                                              \
        for (uint depth_first = 0; depth_first < depth; depth_first += 32) {                                           \
            nk_attention_values_##values_kind##_##isa##_<nk_attention_stage_##stage_kind##_metal_t, stage_values>(     \
                work, a, key_first, depth_first, left, right, scores, thread_index, warp);                             \
            nk_attention_value_nans_##query_kind##_metal_(work, a, row_first, key_first, depth_first, scores,          \
                                                          thread_index);                                               \
            for (uint index = 0; index < 8; ++index) {                                                                 \
                uint const cell = thread_index + index * 128;                                                          \
                uint const local = row_first + cell / 32, channel = depth_first + cell % 32;                           \
                if (local < work.row_begin || local >= work.row_end || channel >= depth) continue;                     \
                device float *destination = outputs + (cell / 32) * output_stride + channel;                           \
                *destination = *destination * corrections[cell / 32] + scores[cell];                                   \
            }                                                                                                          \
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);                                   \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_block_##input_type##_##isa##_(                                                            \
        nk_attention_query_##query_kind##_metal_t queries, device uchar *output, device float *log_sum_exp,            \
        constant nk_attention_arguments_metal_t &a, thread nk_attention_work_metal_t const &work, uint head,           \
        uint row_first, uint thread_index, uint warp, threadgroup nk_attention_stage_##stage_kind##_metal_t *left,     \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *right, threadgroup float *scores,                       \
        threadgroup float *maximum, threadgroup float *corrections, threadgroup float *sums,                           \
        threadgroup float *multipliers, threadgroup int *bases, nk_attention_accumulation_metal_t accumulation) {      \
        bool const resident = accumulation == nk_attention_accumulate_registers_metal_k;                               \
        uint const depth = uint(a.depth);                                                                              \
        uint panel_begin, panel_end, keys_begin, keys_end;                                                             \
        nk_attention_tile_begin_metal_(a, work, row_first, thread_index, maximum, corrections, sums, multipliers,      \
                                       bases, panel_begin, panel_end, keys_begin, keys_end);                           \
        if (thread_index < 32 && row_first + thread_index < work.queries) {                                            \
            nk_attention_query_##query_kind##_metal_t const query = nk_attention_query_row_##input_type##_metal_(      \
                queries, a, work, work.query_first + row_first + thread_index, head);                                  \
            multipliers[thread_index] = nk_attention_multiplier_##query_kind##_metal_(query, a);                       \
            bases[thread_index] = nk_attention_base_##query_kind##_metal_(query);                                      \
        }                                                                                                              \
        nk_attention_query_##query_kind##_metal_t const tile_query = nk_attention_query_row_##input_type##_metal_(     \
            queries, a, work, work.query_first + row_first, head);                                                     \
        float accumulators[32] = {};                                                                                   \
        device float *outputs = (device float *)(output + (work.query_first + row_first) * a.output_stride) +          \
                                ulong(head) * depth;                                                                   \
        uint const output_stride = uint(a.output_stride / sizeof(float));                                              \
        if (!resident) nk_attention_zero_outputs_metal_(outputs, work, row_first, depth, output_stride, thread_index); \
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);                                       \
        for (uint key_first = panel_begin; key_first < nk_attention_maximum_end_##weights_kind##_metal_(               \
                                                           nk_attention_complete_metal_k, panel_begin, panel_end);     \
             key_first += 64) {                                                                                        \
            score_tile(queries, work, a, head, row_first, key_first, left, right, scores, bases, thread_index, warp);  \
            nk_attention_maximum_metal_(scores, maximum, corrections, multipliers, key_first, keys_begin, keys_end,    \
                                        thread_index);                                                                 \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
        nk_attention_tile_maximum_##weights_kind##_metal_(corrections, thread_index);                                  \
        for (uint key_first = panel_begin; key_first < panel_end; key_first += 64) {                                   \
            score_tile(queries, work, a, head, row_first, key_first, left, right, scores, bases, thread_index, warp);  \
            nk_attention_weights_##stage_kind##_metal_(scores, left, maximum, corrections, sums, multipliers,          \
                                                       key_first, keys_begin, keys_end, thread_index);                 \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
            if (resident)                                                                                              \
                nk_attention_accumulate_##input_type##_##isa##_(accumulators, work, a, row_first, key_first, left,     \
                                                                right, scores, corrections, thread_index, warp);       \
            else                                                                                                       \
                nk_attention_accumulate_rows_##input_type##_##isa##_(outputs, output_stride, work, a, row_first,       \
                                                                     key_first, left, right, scores, corrections,      \
                                                                     thread_index, warp);                              \
        }                                                                                                              \
        if (resident) {                                                                                                \
            _Pragma("unroll 32") for (uint slot = 0; slot != 32; ++slot) {                                             \
                uint row, channel;                                                                                     \
                if (!nk_attention_cell_##values_kind##_##isa##_(a, slot, thread_index, row, channel)) continue;        \
                uint const local = row_first + row;                                                                    \
                if (local < work.row_begin || local >= work.row_end || channel >= depth) continue;                     \
                outputs[row * output_stride + channel] = nk_attention_output_##query_kind##_metal_(                    \
                    tile_query,                                                                                        \
                    accumulators[slot] * nk_attention_normalization_##query_kind##_metal_(tile_query, sums[row]));     \
            }                                                                                                          \
        }                                                                                                              \
        else                                                                                                           \
            for (uint cell = thread_index; cell < 32 * depth; cell += 128) {                                           \
                uint const local = row_first + cell / depth, channel = cell % depth;                                   \
                float const sum = sums[cell / depth];                                                                  \
                device float *destination = outputs + (cell / depth) * output_stride + channel;                        \
                if (local >= work.row_begin && local < work.row_end)                                                   \
                    *destination = nk_attention_output_##query_kind##_metal_(                                          \
                        tile_query, *destination * nk_attention_normalization_##query_kind##_metal_(tile_query, sum)); \
            }                                                                                                          \
        nk_attention_store_tile_log_sum_exp_metal_(log_sum_exp, a, work, row_first, head, maximum, sums,               \
                                                   nk_attention_unit_##weights_kind##_metal_k, thread_index);          \
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);                                       \
        for (uint local = row_first + warp; local < row_first + 32 && local < work.row_end; local += 4) {              \
            if (local < work.row_begin) continue;                                                                      \
            nk_attention_exact_##input_type##_metal_(                                                                  \
                nk_attention_query_row_##input_type##_metal_(queries, a, work, work.query_first + local, head), work,  \
                a, local, head, output, log_sum_exp, thread_index % 32);                                               \
        }                                                                                                              \
    }                                                                                                                  \
    inline void nk_attention_tile_##input_type##_##isa##_(                                                             \
        nk_attention_query_##query_kind##_metal_t queries, device uchar const *packed, device uchar *output,           \
        device uint const *query_offsets, device float *log_sum_exp, constant nk_attention_arguments_metal_t &a,       \
        uint2 group, uint2 groups, uint thread_index, uint warp,                                                       \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *left,                                                   \
        threadgroup nk_attention_stage_##stage_kind##_metal_t *right, threadgroup float *scores,                       \
        threadgroup float *maximum, threadgroup float *corrections, threadgroup float *sums,                           \
        threadgroup float *multipliers, threadgroup int *bases, nk_attention_accumulation_metal_t accumulation) {      \
        ulong const segments = nk_attention_segments_metal_(packed, a), row_bytes = a.head_bytes;                      \
        for (ulong pair = group.x; pair < segments * a.heads; pair += groups.x) {                                      \
            uint const head = uint(pair % a.heads);                                                                    \
            nk_attention_work_metal_t work;                                                                            \
            if (!nk_attention_work_metal_(packed, query_offsets, a, segments, pair, row_bytes, work)) continue;        \
            if (work.queries <= 4 && a.depth <= 256) {                                                                 \
                nk_attention_rows_##input_type##_metal_(queries, output, log_sum_exp, work, a, head, group.y,          \
                                                        groups.y, warp, thread_index % 32, scores, 4,                  \
                                                        nk_attention_complete_metal_k, nullptr, 0, 1);                 \
                continue;                                                                                              \
            }                                                                                                          \
            for (uint row_first = (uint(work.row_begin) / 32 + group.y) * 32; row_first < work.row_end;                \
                 row_first += groups.y * 32)                                                                           \
                nk_attention_block_##input_type##_##isa##_(queries, output, log_sum_exp, a, work, head, row_first,     \
                                                           thread_index, warp, left, right, scores, maximum,           \
                                                           corrections, sums, multipliers, bases, accumulation);       \
        }                                                                                                              \
    }                                                                                                                  \
    kernel void nk_attention_packed_##input_type##_##isa##_kernel_(                                                    \
        constant nk_attention_arguments_metal_t &arguments [[buffer(0)]],                                              \
        uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],                          \
        uint thread_index [[thread_index_in_threadgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {             \
        nk_attention_query_##query_kind##_metal_t const queries = nk_attention_queries_##query_kind##_metal_(          \
            arguments);                                                                                                \
        device uchar const *packed = (device uchar const *)arguments.packed;                                           \
        device uchar *output = (device uchar *)arguments.output;                                                       \
        device uint const *query_offsets = (device uint const *)arguments.query_offsets;                               \
        device float *log_sum_exp = (device float *)arguments.log_sum_exp;                                             \
        threadgroup nk_attention_stage_##stage_kind##_metal_t left[32 * 64],                                           \
            right[64 * 64 / sizeof(nk_attention_stage_##stage_kind##_metal_t)];                                        \
        threadgroup float scores[32 * 64], maximum[32], corrections[32], sums[32], multipliers[32];                    \
        threadgroup int bases[32];                                                                                     \
        if (arguments.depth <= 128)                                                                                    \
            nk_attention_tile_##input_type##_##isa##_(queries, packed, output, query_offsets, log_sum_exp, arguments,  \
                                                      group, groups, thread_index, warp, left, right, scores, maximum, \
                                                      corrections, sums, multipliers, bases,                           \
                                                      nk_attention_accumulate_registers_metal_k);                      \
        else                                                                                                           \
            nk_attention_tile_##input_type##_##isa##_(queries, packed, output, query_offsets, log_sum_exp, arguments,  \
                                                      group, groups, thread_index, warp, left, right, scores, maximum, \
                                                      corrections, sums, multipliers, bases,                           \
                                                      nk_attention_accumulate_device_metal_k);                         \
    }

/**
 *  @brief Stamps the gradients of one dtype on a tiled capability, the twin of
 *  @c nk_define_attention_backward_cuda_: per tile of 32 keys, over the folded rows that see it 32
 *      at a time, S = Q · Kᵀ and dP = dO · Vᵀ on the capability's matrices, then dV += Pᵀ · dO and
 *      dK += dSᵀ · Q, and per tile of 32 folded rows, over the keys they see, dQ += dS · K.
 *
 *  Gradients sum 128 columns at a time in registers, deeper heads recomputing S and dP per slice,
 *  and every tile sums its rows in one order. Probabilities, score gradients and output gradients
 *  enter the products in BF16.
 *
 *  @param[in] input_type The dtype the kernels are named after, @c bf16.
 *  @param[in] isa The capability, like @c apple10, whose @c nk_attention_backward_* steps
 *      the gradients paste.
 */
#define nk_define_attention_backward_metal_(input_type, isa)                                                           \
    inline bool nk_attention_backward_keys_slice_##input_type##_##isa##_(                                              \
        device uchar const *queries, device uchar const *output, constant nk_attention_backward_arguments_metal_t &b,  \
        device float const *log_sum_exp, device uchar const *output_gradient, device uchar *key_gradient,              \
        device uchar *value_gradient, thread nk_attention_work_metal_t const &work, ulong key_value_head, ulong tile,  \
        ulong row_begin, ulong row_end, ulong slice, ulong gradient_offset, uint thread_index, uint warp,              \
        threadgroup bfloat *stage, threadgroup float *scores, threadgroup float *weight_gradients,                     \
        threadgroup bfloat *weights, threadgroup bfloat *score_gradients,                                              \
        threadgroup nk_attention_backward_panel_metal_t &panel) {                                                      \
        constant nk_attention_arguments_metal_t &a = b.attention;                                                      \
        ulong const group_size = a.heads / a.kv_heads, gradient_stride = b.key_value_gradient_stride;                  \
        threadgroup float *gradient_tile = (threadgroup float *)stage;                                                 \
        nk_attention_backward_gradient_##isa##_t key_sums, value_sums;                                                 \
        nk_attention_backward_zero_##isa##_(key_sums), nk_attention_backward_zero_##isa##_(value_sums);                \
        bool unseen_non_finite = false;                                                                                \
        for (ulong first = row_begin * group_size; first < row_end * group_size; first += 32) {                        \
            nk_attention_backward_panel_metal_(output, output_gradient, log_sum_exp, work, a, key_value_head, first,   \
                                               panel, thread_index);                                                   \
            nk_attention_backward_scores_##isa##_(queries, output_gradient, work, a, key_value_head, first, tile,      \
                                                  stage, scores, weight_gradients, thread_index, warp);                \
            unseen_non_finite |= nk_attention_backward_weights_metal_(scores, weight_gradients, weights,               \
                                                                      score_gradients, panel, b, tile, thread_index,   \
                                                                      nk_attention_backward_keys_metal_k);             \
            nk_attention_backward_stage_rows_metal_(queries, output_gradient, work, a, key_value_head, first, slice,   \
                                                    128, stage, stage + 4096, thread_index);                           \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
            nk_attention_backward_accumulate_##isa##_(value_sums, weights, stage + 4096, warp);                        \
            nk_attention_backward_accumulate_##isa##_(key_sums, score_gradients, stage, warp);                         \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
        nk_attention_backward_store_##isa##_(value_sums, gradient_tile, warp);                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
        nk_attention_backward_store_keys_metal_(gradient_tile, value_gradient + gradient_offset, gradient_stride,      \
                                                work.length - tile, slice, a.depth, thread_index);                     \
        nk_attention_backward_store_##isa##_(key_sums, gradient_tile, warp);                                           \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
        nk_attention_backward_store_keys_metal_(gradient_tile, key_gradient + gradient_offset, gradient_stride,        \
                                                work.length - tile, slice, a.depth, thread_index);                     \
        return unseen_non_finite;                                                                                      \
    }                                                                                                                  \
    inline void nk_attention_backward_keys_##input_type##_##isa##_(                                                    \
        device uchar const *queries, device uchar const *packed, device uchar const *output,                           \
        device uint const *query_offsets, constant nk_attention_backward_arguments_metal_t &b,                         \
        device float const *log_sum_exp, device uchar const *output_gradient, device uchar *key_gradient,              \
        device uchar *value_gradient, uint2 group, uint2 groups, uint thread_index, uint warp,                         \
        threadgroup bfloat *stage, threadgroup float *scores, threadgroup float *weight_gradients,                     \
        threadgroup bfloat *weights, threadgroup bfloat *score_gradients,                                              \
        threadgroup nk_attention_backward_panel_metal_t &panel) {                                                      \
        constant nk_attention_arguments_metal_t &a = b.attention;                                                      \
        ulong const segments = nk_attention_segments_metal_(packed, a),                                                \
                    tasks_end = min(a.tasks_end, segments * a.kv_heads);                                               \
        ulong const gradient_bytes = b.key_value_gradient_bytes, gradient_stride = b.key_value_gradient_stride;        \
        ulong const gradient_row_bytes = a.kv_heads * a.depth * sizeof(float);                                         \
        device uint const *key_offsets = (device uint const *)(packed + 64 + segments * 8);                            \
        for (ulong task = a.tasks_begin + group.x; task < tasks_end; task += groups.x) {                               \
            nk_attention_work_metal_t work;                                                                            \
            if (!nk_attention_backward_work_metal_(packed, query_offsets, a, segments, task, a.depth * sizeof(bfloat), \
                                                   work))                                                              \
                continue;                                                                                              \
            ulong const key_first = key_offsets[task / a.kv_heads], key_value_head = task % a.kv_heads;                \
            if (!work.length || gradient_row_bytes > gradient_bytes ||                                                 \
                (gradient_stride &&                                                                                    \
                 key_first + work.length - 1 > (gradient_bytes - gradient_row_bytes) / gradient_stride))               \
                continue;                                                                                              \
            for (ulong tile = ulong(group.y) * 32; tile < work.length; tile += ulong(groups.y) * 32) {                 \
                ulong row_begin, row_end;                                                                              \
                nk_attention_panel_rows_metal_(a, work, tile, min(tile + 32, work.length), row_begin, row_end);        \
                ulong const gradient_offset = (key_first + tile) * gradient_stride +                                   \
                                              key_value_head * a.depth * sizeof(float);                                \
                bool unseen_non_finite = false;                                                                        \
                for (ulong slice = 0; slice < a.depth; slice += 128)                                                   \
                    unseen_non_finite |= nk_attention_backward_keys_slice_##input_type##_##isa##_(                     \
                        queries, output, b, log_sum_exp, output_gradient, key_gradient, value_gradient, work,          \
                        key_value_head, tile, row_begin, row_end, slice, gradient_offset, thread_index, warp, stage,   \
                        scores, weight_gradients, weights, score_gradients, panel);                                    \
                /* A non-finite value met an unseen pair's zero weight: redo by pairs. */                              \
                if (!nk_attention_backward_any_metal_(uint(unseen_non_finite), panel, thread_index)) continue;         \
                for (ulong position = tile + warp; position < min(tile + 32, work.length); position += 128 / 32) {     \
                    ulong const offset = (key_first + position) * gradient_stride +                                    \
                                         key_value_head * a.depth * sizeof(float);                                     \
                    nk_attention_backward_key_bf16_metal_(                                                             \
                        queries, output, log_sum_exp, output_gradient, b, work, key_value_head, position,              \
                        (device float *)(key_gradient + offset), (device float *)(value_gradient + offset),            \
                        thread_index % 32);                                                                            \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    inline bool nk_attention_backward_queries_slice_##input_type##_##isa##_(                                           \
        device uchar const *queries, constant nk_attention_backward_arguments_metal_t &b,                              \
        device uchar const *output_gradient, device uchar *query_gradient,                                             \
        thread nk_attention_work_metal_t const &work, ulong key_value_head, ulong tile, ulong key_begin,               \
        ulong key_end, ulong slice, uint thread_index, uint warp, threadgroup bfloat *stage,                           \
        threadgroup float *scores, threadgroup float *weight_gradients, threadgroup bfloat *weights,                   \
        threadgroup bfloat *score_gradients, threadgroup nk_attention_backward_panel_metal_t &panel) {                 \
        constant nk_attention_arguments_metal_t &a = b.attention;                                                      \
        ulong const group_size = a.heads / a.kv_heads, entries = work.queries * group_size;                            \
        threadgroup float *gradient_tile = (threadgroup float *)stage;                                                 \
        nk_attention_backward_gradient_##isa##_t query_sums;                                                           \
        nk_attention_backward_zero_##isa##_(query_sums);                                                               \
        bool unseen_non_finite = false;                                                                                \
        for (ulong first = key_begin; first < key_end; first += 32) {                                                  \
            nk_attention_backward_scores_##isa##_(queries, output_gradient, work, a, key_value_head, tile, first,      \
                                                  stage, scores, weight_gradients, thread_index, warp);                \
            unseen_non_finite |= nk_attention_backward_weights_metal_(scores, weight_gradients, weights,               \
                                                                      score_gradients, panel, b, first, thread_index,  \
                                                                      nk_attention_backward_queries_metal_k);          \
            nk_attention_backward_stage_plane_metal_(work.keys, work, a, first, slice, 128, stage, thread_index);      \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
            nk_attention_backward_accumulate_##isa##_(query_sums, score_gradients, stage, warp);                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                                           \
        }                                                                                                              \
        nk_attention_backward_store_##isa##_(query_sums, gradient_tile, warp);                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
        for (uint cell = thread_index; cell < 32 * 128; cell += 128) {                                                 \
            ulong const entry = tile + cell / 128, channel = slice + cell % 128;                                       \
            if (entry >= entries || channel >= a.depth) continue;                                                      \
            ulong const token = work.query_first + entry / group_size;                                                 \
            ulong const head = key_value_head * group_size + entry % group_size;                                       \
            nk::f32_t::store(query_gradient + token * b.query_gradient_stride + head * a.depth * sizeof(float),        \
                             uint(channel), gradient_tile[cell]);                                                      \
        }                                                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                               \
        return unseen_non_finite;                                                                                      \
    }                                                                                                                  \
    inline void nk_attention_backward_queries_##input_type##_##isa##_(                                                 \
        device uchar const *queries, device uchar const *packed, device uchar const *output,                           \
        device uint const *query_offsets, constant nk_attention_backward_arguments_metal_t &b,                         \
        device float const *log_sum_exp, device uchar const *output_gradient, device uchar *query_gradient,            \
        uint2 group, uint2 groups, uint thread_index, uint warp, threadgroup bfloat *stage, threadgroup float *scores, \
        threadgroup float *weight_gradients, threadgroup bfloat *weights, threadgroup bfloat *score_gradients,         \
        threadgroup nk_attention_backward_panel_metal_t &panel) {                                                      \
        constant nk_attention_arguments_metal_t &a = b.attention;                                                      \
        ulong const segments = nk_attention_segments_metal_(packed, a),                                                \
                    tasks_end = min(a.tasks_end, segments * a.kv_heads);                                               \
        ulong const group_size = a.heads / a.kv_heads;                                                                 \
        for (ulong task = a.tasks_begin + group.x; task < tasks_end; task += groups.x) {                               \
            nk_attention_work_metal_t work;                                                                            \
            if (!nk_attention_backward_work_metal_(packed, query_offsets, a, segments, task, a.depth * sizeof(bfloat), \
                                                   work))                                                              \
                continue;                                                                                              \
            ulong const entries = work.queries * group_size, key_value_head = task % a.kv_heads;                       \
            for (ulong tile = ulong(group.y) * 32; tile < entries; tile += ulong(groups.y) * 32) {                     \
                ulong key_begin, key_end;                                                                              \
                nk_attention_tile_keys_metal_(a, work.first_position + long(tile / group_size),                        \
                                              work.first_position + long((min(tile + 32, entries) - 1) / group_size),  \
                                              work.length, key_begin, key_end);                                        \
                nk_attention_backward_panel_metal_(output, output_gradient, log_sum_exp, work, a, key_value_head,      \
                                                   tile, panel, thread_index);                                         \
                bool unseen_non_finite = false;                                                                        \
                for (ulong slice = 0; slice < a.depth; slice += 128)                                                   \
                    unseen_non_finite |= nk_attention_backward_queries_slice_##input_type##_##isa##_(                  \
                        queries, b, output_gradient, query_gradient, work, key_value_head, tile, key_begin, key_end,   \
                        slice, thread_index, warp, stage, scores, weight_gradients, weights, score_gradients, panel);  \
                /* A non-finite value met an unseen pair's zero weight: redo by rows. */                               \
                if (!nk_attention_backward_any_metal_(uint(unseen_non_finite), panel, thread_index)) continue;         \
                for (ulong entry = tile + warp; entry < min(tile + 32, entries); entry += 128 / 32) {                  \
                    ulong const token = work.query_first + entry / group_size;                                         \
                    ulong const head = key_value_head * group_size + entry % group_size;                               \
                    nk_attention_backward_query_bf16_metal_(                                                           \
                        queries, output, log_sum_exp, output_gradient, b, work, key_value_head, entry,                 \
                        (device float *)(query_gradient + token * b.query_gradient_stride +                            \
                                         head * a.depth * sizeof(float)),                                              \
                        thread_index % 32);                                                                            \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
    kernel void nk_attention_backward_keys_##input_type##_##isa##_kernel_(                                             \
        constant nk_attention_backward_arguments_metal_t &arguments [[buffer(0)]],                                     \
        uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],                          \
        uint thread_index [[thread_index_in_threadgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {             \
        device uchar const *queries = (device uchar const *)arguments.attention.queries;                               \
        device uchar const *packed = (device uchar const *)arguments.attention.packed;                                 \
        device uchar const *output = (device uchar const *)arguments.attention.output;                                 \
        device uint const *query_offsets = (device uint const *)arguments.attention.query_offsets;                     \
        device float const *log_sum_exp = (device float const *)arguments.attention.log_sum_exp;                       \
        device uchar const *output_gradient = (device uchar const *)arguments.output_gradient;                         \
        device uchar *key_gradient = (device uchar *)arguments.key_gradient;                                           \
        device uchar *value_gradient = (device uchar *)arguments.value_gradient;                                       \
        threadgroup float stage[32 * 128], scores[32 * 32], weight_gradients[32 * 32];                                 \
        threadgroup bfloat weights[32 * 32], score_gradients[32 * 32];                                                 \
        threadgroup nk_attention_backward_panel_metal_t panel;                                                         \
        nk_attention_backward_keys_##input_type##_##isa##_(                                                            \
            queries, packed, output, query_offsets, arguments, log_sum_exp, output_gradient, key_gradient,             \
            value_gradient, group, groups, thread_index, warp, (threadgroup bfloat *)stage, scores, weight_gradients,  \
            weights, score_gradients, panel);                                                                          \
    }                                                                                                                  \
    kernel void nk_attention_backward_queries_##input_type##_##isa##_kernel_(                                          \
        constant nk_attention_backward_arguments_metal_t &arguments [[buffer(0)]],                                     \
        uint2 group [[threadgroup_position_in_grid]], uint2 groups [[threadgroups_per_grid]],                          \
        uint thread_index [[thread_index_in_threadgroup]], uint warp [[simdgroup_index_in_threadgroup]]) {             \
        device uchar const *queries = (device uchar const *)arguments.attention.queries;                               \
        device uchar const *packed = (device uchar const *)arguments.attention.packed;                                 \
        device uchar const *output = (device uchar const *)arguments.attention.output;                                 \
        device uint const *query_offsets = (device uint const *)arguments.attention.query_offsets;                     \
        device float const *log_sum_exp = (device float const *)arguments.attention.log_sum_exp;                       \
        device uchar const *output_gradient = (device uchar const *)arguments.output_gradient;                         \
        device uchar *query_gradient = (device uchar *)arguments.query_gradient;                                       \
        threadgroup float stage[32 * 128], scores[32 * 32], weight_gradients[32 * 32];                                 \
        threadgroup bfloat weights[32 * 32], score_gradients[32 * 32];                                                 \
        threadgroup nk_attention_backward_panel_metal_t panel;                                                         \
        nk_attention_backward_queries_##input_type##_##isa##_(                                                         \
            queries, packed, output, query_offsets, arguments, log_sum_exp, output_gradient, query_gradient, group,    \
            groups, thread_index, warp, (threadgroup bfloat *)stage, scores, weight_gradients, weights,                \
            score_gradients, panel);                                                                                   \
    }

/** Fills @p work with every query row of @p task, segment × K and V heads + K and V head, and that
 *  head's planes, @p row_bytes per K or V row, returning false when the queries run past the rows
 *  the call addresses or the planes run past the pack. */
inline bool nk_attention_backward_work_metal_(device uchar const *packed, device uint const *query_offsets,
                                              constant nk_attention_arguments_metal_t &a, ulong segments, ulong task,
                                              ulong row_bytes, thread nk_attention_work_metal_t &work) {
    ulong const segment = task / a.kv_heads;
    ulong const query_first = query_offsets[segment], query_end = query_offsets[segment + 1];
    if (query_first > query_end || query_end > a.query_tokens) return false;
    work.query_first = query_first, work.queries = query_end - query_first;
    return nk_attention_planes_metal_(packed, a, segments, segment, task % a.kv_heads, row_bytes, work);
}

/** Writes the rows of @p work whose band shows a key from @p key_begin to @p key_end: from the
 *  first whose keys end past @p key_begin to the last whose keys begin before @p key_end. */
inline void nk_attention_panel_rows_metal_(constant nk_attention_arguments_metal_t &a,
                                           thread nk_attention_work_metal_t const &work, ulong key_begin, ulong key_end,
                                           thread ulong &row_begin, thread ulong &row_end) {
    // Bands past the segment's keys and queries together show the same keys
    long const reach = long(work.length + work.queries), rows = long(work.queries);
    long const before = long(min(a.keys_before, ulong(reach))), after = long(min(a.keys_after, ulong(reach)));
    row_begin = ulong(min(max(long(key_begin) - after - work.first_position, 0l), rows));
    row_end = ulong(min(max(long(key_end) + before - work.first_position, 0l), rows));
}

/** D = dO · O of the query row and head at @p offset, shared by the 32 lanes of a simdgroup and
 *  returned in each. */
inline float nk_attention_backward_row_dot_metal_(device uchar const *output, device uchar const *output_gradient,
                                                  ulong offset, uint depth, uint lane) {
    device float const *output_row = (device float const *)(output + offset);
    device float const *gradient_row = (device float const *)(output_gradient + offset);
    float sum = 0;
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)
        sum = fma(gradient_row[channel], output_row[channel], sum);
    return simd_sum(sum);
}

/** dS of a row against a key whose dP or D overflowed from finite dO, V and O, as the CPU tiers
 *  rebuild it: dO · (V − O) again, each term a mantissa product under a power of two that the
 *  largest term sets, then P and the scale joining as mantissas and exponents; V halves with O, so
 *  V − O never overflows, and a non-finite operand keeps the IEEE @p score_gradient. */
inline float nk_attention_backward_recenter_metal_(device float const *gradient, device float const *output_row,
                                                   device uchar const *value, float score_gradient, float weight,
                                                   float scale, uint depth, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    int largest = -(1 << 30);
    bool finite = true;
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32) {
        float const output_gradient = gradient[channel];
        float const difference = 0.5f * nk_bf16_load_f32_metal_(value, channel) - 0.5f * output_row[channel];
        finite = finite && isfinite(output_gradient) && isfinite(difference);
        if (output_gradient == 0 || difference == 0) continue;
        int gradient_exponent, difference_exponent;
        frexp(output_gradient, gradient_exponent), frexp(difference, difference_exponent);
        largest = max(largest, gradient_exponent + difference_exponent + 1);
    }
    // GPUs flush subnormals, so the largest term sums at half the exponent range rather than 1
    int const base = simd_max(largest) - FLT_MAX_EXP / 2;
    if (!simd_all(finite) || !isfinite(weight) || !isfinite(scale)) return score_gradient;
    float centered = 0, compensation = 0;
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32) {
        float const output_gradient = gradient[channel];
        float const difference = 0.5f * nk_bf16_load_f32_metal_(value, channel) - 0.5f * output_row[channel];
        if (output_gradient == 0 || difference == 0) continue;
        int gradient_exponent, difference_exponent;
        float const gradient_mantissa = frexp(output_gradient, gradient_exponent);
        float const difference_mantissa = frexp(difference, difference_exponent);
        float const term = ldexp(gradient_mantissa * difference_mantissa,
                                 gradient_exponent + difference_exponent + 1 - base);
        float const running = centered + term, recovered = running - centered;
        compensation += (centered - (running - recovered)) + (term - recovered);
        centered = running;
    }
    // Lanes join by TwoSum too, so a residual outlives cancelling lanes and every lane agrees
    for (ushort offset = 16; offset != 0; offset >>= 1) {
        float const other = simd_shuffle_xor(centered, offset), running = centered + other,
                    recovered = running - centered;
        compensation = (compensation + simd_shuffle_xor(compensation, offset)) +
                       ((centered - (running - recovered)) + (other - recovered));
        centered = running;
    }
    centered += compensation;
    if (centered == 0 || weight == 0 || scale == 0) return centered * weight * scale;
    int centered_exponent, weight_exponent, scale_exponent;
    float const centered_mantissa = frexp(centered, centered_exponent);
    float const weight_mantissa = frexp(weight, weight_exponent), scale_mantissa = frexp(scale, scale_exponent);
    return ldexp(centered_mantissa * weight_mantissa * scale_mantissa,
                 centered_exponent + base + weight_exponent + scale_exponent);
}

/** What the key pass keeps of each of the eight folded query rows it stages: where its Q and dO
 *  lie, its base-2 log-sum-exp and D, and the keys the band shows it. */
struct nk_attention_backward_rows_metal_t {
    ulong query_offset[8], output_offset[8];
    float log_sum_exp2[8], dots[8];
    uint key_begin[8], key_end[8];
};

/** Stages folded row @p first + @p warp for the key pass when it is one of the @p count staged at a
 *  time: its Q and dO rows into @p queries_tile and @p gradients_tile in registers, and where they
 *  lie, its base-2 log-sum-exp, its D and the keys the band shows it into @p rows. */
inline void nk_attention_backward_stage_key_row_metal_(
    device uchar const *queries, device uchar const *output, device float const *log_sum_exp,
    device uchar const *output_gradient, constant nk_attention_arguments_metal_t &a,
    thread nk_attention_work_metal_t const &work, ulong key_value_head, ulong first, uint count,
    nk_attention_accumulation_metal_t accumulation, uint warp, uint lane, threadgroup float *queries_tile,
    threadgroup float *gradients_tile, threadgroup nk_attention_backward_rows_metal_t &rows) {
#pragma clang fp contract(off) reassociate(off)
    if (warp >= count) return;
    ulong const group_size = a.heads / a.kv_heads, row_bytes = a.depth * sizeof(bfloat);
    uint const depth = uint(a.depth);
    ulong const entry = first + warp, row = entry / group_size, token = work.query_first + row;
    ulong const head = key_value_head * group_size + entry % group_size;
    ulong const query_offset = token * a.query_stride + head * row_bytes;
    ulong const output_offset = token * a.output_stride + head * a.depth * sizeof(float);
    device float const *gradient = (device float const *)(output_gradient + output_offset);
    float const dot = nk_attention_backward_row_dot_metal_(output, output_gradient, output_offset, depth, lane);
    if (accumulation == nk_attention_accumulate_registers_metal_k)
        for (uint channel = lane; channel < depth; channel += 32) {
            queries_tile[warp * 256 + channel] = nk_bf16_load_f32_metal_(queries + query_offset, channel);
            gradients_tile[warp * 256 + channel] = gradient[channel];
        }
    if (!lane) {
        ulong begin, end;
        nk_attention_row_range_metal_(a, work.first_position + long(row), work.length, begin, end);
        rows.query_offset[warp] = query_offset, rows.output_offset[warp] = output_offset;
        rows.log_sum_exp2[warp] = log_sum_exp[token * a.heads + head] * M_LOG2E_F;
        rows.dots[warp] = dot, rows.key_begin[warp] = uint(begin), rows.key_end[warp] = uint(end);
    }
}

/** Q · K and dO · V of two staged rows against the two a simdgroup holds in registers, x pairing
 *  @p x_tile with @p x_cached and y @p y_tile with @p y_cached: a query row and its output gradient
 *  against a key and value, or a key and value against a query row and its output gradient. */
inline float2 nk_attention_backward_cached_dots_metal_(threadgroup float const *x_tile, threadgroup float const *y_tile,
                                                       thread float const *x_cached, thread float const *y_cached,
                                                       uint depth, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    float2 dots = 0;
#pragma unroll 8
    for (uint index = 0; index != 8; ++index) {
        uint const channel = lane + index * 32;
        if (channel < depth)
            dots = fma(float2(x_tile[channel], y_tile[channel]), float2(x_cached[index], y_cached[index]), dots);
    }
    return dots;
}

/** Q · K and dO · V of a query row and its output gradient against a key and value
 *  read in place. */
inline float2 nk_attention_backward_dots_metal_(device uchar const *query, device float const *gradient,
                                                device uchar const *key, device uchar const *value, uint depth,
                                                uint lane) {
#pragma clang fp contract(off) reassociate(off)
    float2 dots = 0;
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)
        dots = fma(float2(nk_bf16_load_f32_metal_(query, channel), gradient[channel]),
                   float2(nk_bf16_load_f32_metal_(key, channel), nk_bf16_load_f32_metal_(value, channel)), dots);
    return dots;
}

/** Adds dV += P · dO and dK += dS · Q of a staged row into the sums a simdgroup
 *  holds in registers. */
inline void nk_attention_backward_cached_sums_metal_(float weight, float score_gradient,
                                                     threadgroup float const *query_tile,
                                                     threadgroup float const *gradient_tile, uint depth, uint lane,
                                                     thread float *key_sums, thread float *value_sums) {
#pragma clang fp contract(off) reassociate(off)
#pragma unroll 8
    for (uint index = 0; index != 8; ++index) {
        uint const channel = lane + index * 32;
        if (channel < depth) {
            value_sums[index] = fma(weight, gradient_tile[channel], value_sums[index]);
            key_sums[index] = fma(score_gradient, query_tile[channel], key_sums[index]);
        }
    }
}

/** Adds dQ += dS · K of a staged key into the sums a simdgroup holds in registers. */
inline void nk_attention_backward_cached_query_sums_metal_(float score_gradient, threadgroup float const *key_tile,
                                                           uint depth, uint lane, thread float *query_sums) {
#pragma clang fp contract(off) reassociate(off)
#pragma unroll 8
    for (uint index = 0; index != 8; ++index) {
        uint const channel = lane + index * 32;
        if (channel < depth) query_sums[index] = fma(score_gradient, key_tile[channel], query_sums[index]);
    }
}

/** Adds dV += P · dO and dK += dS · Q of a query row read in place straight into
 *  the gradient rows. */
inline void nk_attention_backward_add_gradients_metal_(float weight, float score_gradient, device uchar const *query,
                                                       device float const *gradient, uint depth, uint lane,
                                                       device float *key_gradient_row,
                                                       device float *value_gradient_row) {
#pragma clang fp contract(off) reassociate(off)
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32) {
        float const query_value = nk_bf16_load_f32_metal_(query, channel);
        value_gradient_row[channel] = fma(weight, gradient[channel], value_gradient_row[channel]);
        key_gradient_row[channel] = fma(score_gradient, query_value, key_gradient_row[channel]);
    }
}

/** Adds the gradients of the key at @p position, its rows @p key and @p value, against each of the
 *  @p count staged rows whose band shows it: P = 2^(score₂ − lse₂) and dS = P · (dO · V − D) ·
 *  scale, then dV += P · dO and dK += dS · Q, kept where @p accumulation says. */
inline void nk_attention_backward_add_key_rows_metal_(
    device uchar const *queries, device uchar const *output, device uchar const *output_gradient,
    constant nk_attention_backward_arguments_metal_t &b, ulong position, device uchar const *key,
    device uchar const *value, uint count, nk_attention_accumulation_metal_t accumulation,
    threadgroup float const *queries_tile, threadgroup float const *gradients_tile,
    threadgroup nk_attention_backward_rows_metal_t const &rows, thread float const *key_cached,
    thread float const *value_cached, thread float *key_sums, thread float *value_sums, device float *key_gradient_row,
    device float *value_gradient_row, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    constant nk_attention_arguments_metal_t &a = b.attention;
    bool const resident = accumulation == nk_attention_accumulate_registers_metal_k;
    uint const depth = uint(a.depth);
    for (uint staged = 0; staged < count; ++staged) {
        if (position < rows.key_begin[staged] || position >= rows.key_end[staged]) continue;
        threadgroup float const *query_tile = queries_tile + staged * 256;
        threadgroup float const *gradient_tile = gradients_tile + staged * 256;
        device uchar const *query = queries + rows.query_offset[staged];
        device float const *gradient = (device float const *)(output_gradient + rows.output_offset[staged]);
        float2 dots = resident ? nk_attention_backward_cached_dots_metal_(query_tile, gradient_tile, key_cached,
                                                                          value_cached, depth, lane)
                               : nk_attention_backward_dots_metal_(query, gradient, key, value, depth, lane);
        dots = simd_sum(dots);
        float const weight = nk_exp2_metal_(dots.x * a.scale2 - rows.log_sum_exp2[staged]);
        float score_gradient = weight * (dots.y - rows.dots[staged]) * b.scale;
        // dP and D of finite operands can each overflow F32 while dO · (V − O) stays finite
        if (!isfinite(score_gradient))
            score_gradient = nk_attention_backward_recenter_metal_(
                gradient, (device float const *)(output + rows.output_offset[staged]), value, score_gradient, weight,
                b.scale, depth, lane);
        if (resident)
            nk_attention_backward_cached_sums_metal_(weight, score_gradient, query_tile, gradient_tile, depth, lane,
                                                     key_sums, value_sums);
        else
            nk_attention_backward_add_gradients_metal_(weight, score_gradient, query, gradient, depth, lane,
                                                       key_gradient_row, value_gradient_row);
    }
}

/**
 *  @brief The key and value gradients of every task of the window: a simdgroup per key and eight
 *      keys per threadgroup along y, each summing over the folded query rows, row × group + head.
 *
 *  The threadgroup stages the folded rows its keys' band shows eight at a time with their
 *  statistics, then each simdgroup takes P = 2^(score₂ − lse₂) and dS = P · (dO · V − D) · scale,
 *  and adds P · dO to dV and dS · Q to dK. Up to depth 256 it stages Q and dO too and sums in
 *  registers, while deeper heads read the rows and sum straight into the gradient rows, as
 *  @p accumulation says.
 */
inline void nk_attention_backward_keys_bf16_metal_(device uchar const *queries, device uchar const *packed,
                                                   device uchar const *output, device uint const *query_offsets,
                                                   constant nk_attention_backward_arguments_metal_t &b,
                                                   device float const *log_sum_exp, device uchar const *output_gradient,
                                                   device uchar *key_gradient, device uchar *value_gradient,
                                                   uint2 group, uint2 groups, uint warp, uint lane,
                                                   threadgroup float *queries_tile, threadgroup float *gradients_tile,
                                                   threadgroup nk_attention_backward_rows_metal_t &rows,
                                                   nk_attention_accumulation_metal_t accumulation) {
#pragma clang fp contract(off) reassociate(off)
    bool const resident = accumulation == nk_attention_accumulate_registers_metal_k;
    constant nk_attention_arguments_metal_t &a = b.attention;
    ulong const segments = nk_attention_segments_metal_(packed, a), tasks_end = min(a.tasks_end, segments * a.kv_heads);
    ulong const group_size = a.heads / a.kv_heads, row_bytes = a.depth * sizeof(bfloat);
    ulong const gradient_bytes = b.key_value_gradient_bytes, gradient_stride = b.key_value_gradient_stride;
    ulong const gradient_row_bytes = a.kv_heads * a.depth * sizeof(float);
    device uint const *key_offsets = (device uint const *)(packed + 64 + segments * 8);
    uint const depth = uint(a.depth);
    for (ulong task = a.tasks_begin + group.x; task < tasks_end; task += groups.x) {
        nk_attention_work_metal_t work;
        if (!nk_attention_backward_work_metal_(packed, query_offsets, a, segments, task, row_bytes, work)) continue;
        ulong const key_first = key_offsets[task / a.kv_heads], key_value_head = task % a.kv_heads;
        if (!work.length || gradient_row_bytes > gradient_bytes ||
            (gradient_stride && key_first + work.length - 1 > (gradient_bytes - gradient_row_bytes) / gradient_stride))
            continue;
        for (ulong block = ulong(group.y) * 8; block < work.length; block += ulong(groups.y) * 8) {
            ulong const position = block + warp;
            ulong const gradient_offset = (key_first + position) * gradient_stride +
                                          key_value_head * a.depth * sizeof(float);
            bool const live = position < work.length;
            device uchar const *key = work.keys + position * row_bytes, *value = work.values + position * row_bytes;
            device float *key_gradient_row = (device float *)(key_gradient + gradient_offset);
            device float *value_gradient_row = (device float *)(value_gradient + gradient_offset);
            float key_cached[8] = {0}, value_cached[8] = {0}, key_sums[8] = {0}, value_sums[8] = {0};
            if (resident) {
#pragma unroll 8
                for (uint index = 0; index != 8; ++index) {
                    uint const channel = lane + index * 32;
                    if (live && channel < depth) {
                        key_cached[index] = nk::bf16_t::load(key, channel);
                        value_cached[index] = nk::bf16_t::load(value, channel);
                    }
                }
            }
            else if (live)
                for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)
                    key_gradient_row[channel] = 0, value_gradient_row[channel] = 0;

            ulong row_begin, row_end;
            nk_attention_panel_rows_metal_(a, work, block, min(block + 8, work.length), row_begin, row_end);
            for (ulong first = row_begin * group_size; first < row_end * group_size; first += 8) {
                uint const count = uint(min(8ul, row_end * group_size - first));
                nk_attention_backward_stage_key_row_metal_(queries, output, log_sum_exp, output_gradient, a, work,
                                                           key_value_head, first, count, accumulation, warp, lane,
                                                           queries_tile, gradients_tile, rows);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                nk_attention_backward_add_key_rows_metal_(queries, output, output_gradient, b, position, key, value,
                                                          live ? count : 0, accumulation, queries_tile, gradients_tile,
                                                          rows, key_cached, value_cached, key_sums, value_sums,
                                                          key_gradient_row, value_gradient_row, lane);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (resident) {
#pragma unroll 8
                for (uint index = 0; index != 8; ++index) {
                    uint const channel = lane + index * 32;
                    if (live && channel < depth) {
                        key_gradient_row[channel] = key_sums[index];
                        value_gradient_row[channel] = value_sums[index];
                    }
                }
            }
        }
    }
}

/** Stages the K and V rows from @p panel_begin to @p panel_end eight at a time and adds each key
 *  from @p begin to @p end against the query row a simdgroup holds in registers: P = 2^(score₂ −
 *  lse₂) and dS = P · (dO · V − D) · scale, then dQ += dS · K into @p query_sums. */
inline void nk_attention_backward_add_query_keys_metal_(
    thread nk_attention_work_metal_t const &work, constant nk_attention_backward_arguments_metal_t &b, ulong row_bytes,
    ulong panel_begin, ulong panel_end, ulong begin, ulong end, float dot, float log_sum_exp2,
    device float const *gradient, device float const *output_row, thread float const *query_cached,
    thread float const *gradient_cached, thread float *query_sums, threadgroup float *keys_tile,
    threadgroup float *values_tile, uint warp, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    uint const depth = uint(b.attention.depth);
    for (ulong panel = panel_begin; panel < panel_end; panel += 8) {
        device uchar const *key = work.keys + (panel + warp) * row_bytes;
        device uchar const *value = work.values + (panel + warp) * row_bytes;
        for (uint channel = lane; panel + warp < panel_end && channel < depth; channel += 32) {
            keys_tile[warp * 256 + channel] = nk::bf16_t::load(key, channel);
            values_tile[warp * 256 + channel] = nk::bf16_t::load(value, channel);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint staged = 0; begin < end && staged < 8; ++staged) {
            if (panel + staged < begin || panel + staged >= end) continue;
            threadgroup float const *key_tile = keys_tile + staged * 256;
            float2 const dots = simd_sum(nk_attention_backward_cached_dots_metal_(
                key_tile, values_tile + staged * 256, query_cached, gradient_cached, depth, lane));
            float const weight = nk_exp2_metal_(dots.x * b.attention.scale2 - log_sum_exp2);
            float score_gradient = weight * (dots.y - dot) * b.scale;
            // dP and D of finite operands can each overflow F32 while dO · (V − O) stays finite
            if (!isfinite(score_gradient))
                score_gradient = nk_attention_backward_recenter_metal_(gradient, output_row,
                                                                       work.values + (panel + staged) * row_bytes,
                                                                       score_gradient, weight, b.scale, depth, lane);
            nk_attention_backward_cached_query_sums_metal_(score_gradient, key_tile, depth, lane, query_sums);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/** The query gradient of folded row @p entry of @p work, a simdgroup summing over the keys its band
 *  shows, in order, straight into @p query_gradient_row: dQ += dS · K. */
inline void nk_attention_backward_query_bf16_metal_(device uchar const *queries, device uchar const *output,
                                                    device float const *log_sum_exp,
                                                    device uchar const *output_gradient,
                                                    constant nk_attention_backward_arguments_metal_t &b,
                                                    thread nk_attention_work_metal_t const &work, ulong key_value_head,
                                                    ulong entry, device float *query_gradient_row, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    constant nk_attention_arguments_metal_t &a = b.attention;
    ulong const group_size = a.heads / a.kv_heads, row_bytes = a.depth * sizeof(bfloat);
    uint const depth = uint(a.depth);
    ulong const row = entry / group_size, token = work.query_first + row;
    ulong const head = key_value_head * group_size + entry % group_size;
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)
        query_gradient_row[channel] = 0;
    ulong begin, end;
    nk_attention_row_range_metal_(a, work.first_position + long(row), work.length, begin, end);
    if (begin == end) return;
    ulong const output_offset = token * a.output_stride + head * a.depth * sizeof(float);
    device uchar const *query = queries + token * a.query_stride + head * row_bytes;
    device float const *gradient = (device float const *)(output_gradient + output_offset);
    float const dot = nk_attention_backward_row_dot_metal_(output, output_gradient, output_offset, depth, lane);
    float const log_sum_exp2 = log_sum_exp[token * a.heads + head] * M_LOG2E_F;
    for (ulong position = begin; position < end; ++position) {
        device uchar const *key = work.keys + position * row_bytes, *value = work.values + position * row_bytes;
        float2 const dots = simd_sum(nk_attention_backward_dots_metal_(query, gradient, key, value, depth, lane));
        float const weight = nk_exp2_metal_(dots.x * a.scale2 - log_sum_exp2);
        float score_gradient = weight * (dots.y - dot) * b.scale;
        // dP and D of finite operands can each overflow F32 while dO · (V − O) stays finite
        if (!isfinite(score_gradient))
            score_gradient = nk_attention_backward_recenter_metal_(gradient,
                                                                   (device float const *)(output + output_offset),
                                                                   value, score_gradient, weight, b.scale, depth, lane);
        for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)
            query_gradient_row[channel] = fma(score_gradient, nk_bf16_load_f32_metal_(key, channel),
                                              query_gradient_row[channel]);
    }
}

/**
 *  @brief The query gradients of every task of the window: a simdgroup per folded query row, eight
 *      per threadgroup along y, each summing dS · K over its keys.
 *
 *  Up to depth 256 the threadgroup stages the K and V rows its rows' band shows eight at a time and
 *  sums in registers, while deeper heads read the rows and sum straight into the gradient row, as
 *  @p accumulation says.
 */
inline void nk_attention_backward_queries_bf16_metal_(device uchar const *queries, device uchar const *packed,
                                                      device uchar const *output, device uint const *query_offsets,
                                                      constant nk_attention_backward_arguments_metal_t &b,
                                                      device float const *log_sum_exp,
                                                      device uchar const *output_gradient, device uchar *query_gradient,
                                                      uint2 group, uint2 groups, uint warp, uint lane,
                                                      threadgroup float *keys_tile, threadgroup float *values_tile,
                                                      nk_attention_accumulation_metal_t accumulation) {
#pragma clang fp contract(off) reassociate(off)
    bool const resident = accumulation == nk_attention_accumulate_registers_metal_k;
    constant nk_attention_arguments_metal_t &a = b.attention;
    ulong const segments = nk_attention_segments_metal_(packed, a), tasks_end = min(a.tasks_end, segments * a.kv_heads);
    ulong const group_size = a.heads / a.kv_heads, row_bytes = a.depth * sizeof(bfloat);
    uint const depth = uint(a.depth);
    for (ulong task = a.tasks_begin + group.x; task < tasks_end; task += groups.x) {
        nk_attention_work_metal_t work;
        if (!nk_attention_backward_work_metal_(packed, query_offsets, a, segments, task, row_bytes, work)) continue;
        ulong const entries = work.queries * group_size, key_value_head = task % a.kv_heads;
        for (ulong block = ulong(group.y) * 8; block < entries; block += ulong(groups.y) * 8) {
            ulong const entry = block + warp, row = entry / group_size, token = work.query_first + row;
            ulong const head = key_value_head * group_size + entry % group_size;
            ulong const output_offset = token * a.output_stride + head * a.depth * sizeof(float);
            bool const live = entry < entries;
            // Groups past the last entry form no row pointers, as their token can lie past the rows
            device uchar const *query = live ? queries + token * a.query_stride + head * row_bytes : nullptr;
            device float const *gradient = live ? (device float const *)(output_gradient + output_offset) : nullptr;
            device float const *output_row = live ? (device float const *)(output + output_offset) : nullptr;
            device float *query_gradient_row =
                live ? (device float *)(query_gradient + token * b.query_gradient_stride) + head * a.depth : nullptr;
            ulong begin = 0, end = 0;
            float dot = 0, log_sum_exp2 = 0;
            if (live && resident) {
                nk_attention_row_range_metal_(a, work.first_position + long(row), work.length, begin, end);
                dot = nk_attention_backward_row_dot_metal_(output, output_gradient, output_offset, depth, lane);
                log_sum_exp2 = log_sum_exp[token * a.heads + head] * M_LOG2E_F;
            }
            if (resident) {
                float query_cached[8] = {0}, gradient_cached[8] = {0}, sums[8] = {0};
#pragma unroll 8
                for (uint index = 0; index != 8; ++index) {
                    uint const channel = lane + index * 32;
                    if (live && channel < depth) {
                        query_cached[index] = nk::bf16_t::load(query, channel);
                        gradient_cached[index] = gradient[channel];
                    }
                }
                ulong panel_begin, panel_end;
                nk_attention_tile_keys_metal_(a, work.first_position + long(block / group_size),
                                              work.first_position + long((min(block + 8, entries) - 1) / group_size),
                                              work.length, panel_begin, panel_end);
                nk_attention_backward_add_query_keys_metal_(work, b, row_bytes, panel_begin, panel_end, begin, end, dot,
                                                            log_sum_exp2, gradient, output_row, query_cached,
                                                            gradient_cached, sums, keys_tile, values_tile, warp, lane);
#pragma unroll 8
                for (uint index = 0; index != 8; ++index) {
                    uint const channel = lane + index * 32;
                    if (live && channel < depth) query_gradient_row[channel] = sums[index];
                }
            }
            else if (live)
                nk_attention_backward_query_bf16_metal_(queries, output, log_sum_exp, output_gradient, b, work,
                                                        key_value_head, entry, query_gradient_row, lane);
        }
    }
}

/** Which gradients a tiled pass sums: those of a tile's keys and values, or of its queries. */
enum nk_attention_backward_pass_metal_t {
    nk_attention_backward_keys_metal_k,
    nk_attention_backward_queries_metal_k,
};

/** What a gradients tile keeps of each of its 32 folded rows: its base-2 log-sum-exp, D = dO · O,
 *  and the keys the band shows it, none for rows past the task's. */
struct nk_attention_backward_panel_metal_t {
    float log_sum_exp2[32], dots[32];
    uint key_begin[32], key_end[32];

    /** One vote per SIMD group, so no two groups store to one word between barriers. */
    uint unseen_non_finite[8];
};

/** Clamps a finite @p value past BF16's largest to it with its sign before it narrows to BF16, so a
 *  finite value never rounds to an infinity; NaN and infinities pass unchanged. */
inline bfloat nk_attention_backward_narrow_bf16_metal_(float value) {
    float const largest = as_type<float>(0x7F7F0000u);
    return bfloat(isfinite(value) && fabs(value) > largest ? copysign(largest, value) : value);
}

/** Whether @p predicate holds on any thread of the threadgroup, through @p panel, after every
 *  thread's device writes so far are visible to the others. */
inline bool nk_attention_backward_any_metal_(uint predicate, threadgroup nk_attention_backward_panel_metal_t &panel,
                                             uint thread_index) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < 8) panel.unseen_non_finite[thread_index] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool const any = simd_any(predicate != 0);
    if (simd_is_first()) panel.unseen_non_finite[thread_index / 32] = uint(any);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint votes = 0;
    for (uint group = 0; group != 8; ++group) votes |= panel.unseen_non_finite[group];
    return votes != 0;
}

/** Fills @p panel for the 32 folded rows of the task from @p first, four threads summing each D. */
inline void nk_attention_backward_panel_metal_(device uchar const *output, device uchar const *output_gradient,
                                               device float const *log_sum_exp,
                                               thread nk_attention_work_metal_t const &work,
                                               constant nk_attention_arguments_metal_t &a, ulong key_value_head,
                                               ulong first, threadgroup nk_attention_backward_panel_metal_t &panel,
                                               uint thread_index) {
#pragma clang fp contract(off) reassociate(off)
    ulong const group_size = a.heads / a.kv_heads;
    uint const slot = thread_index / 4, part = thread_index % 4;
    ulong const entry = first + slot, row = entry / group_size, token = work.query_first + row;
    ulong const head = key_value_head * group_size + entry % group_size;
    bool const live = entry < work.queries * group_size;
    ulong const offset = token * a.output_stride + head * a.depth * sizeof(float);
    float dot = 0;
    // D sums the rounded dO that dP sees, so its rounding cancels in dP − D.
    for (ulong channel = part; live && channel < a.depth; channel += 4)
        dot = fma(
            float(nk_attention_backward_narrow_bf16_metal_(nk::f32_t::load(output_gradient + offset, uint(channel)))),
            nk::f32_t::load(output + offset, uint(channel)), dot);
    dot += simd_shuffle_xor(dot, 1);
    dot += simd_shuffle_xor(dot, 2);
    if (part) return;
    ulong begin = 0, end = 0;
    if (live) nk_attention_row_range_metal_(a, work.first_position + long(row), work.length, begin, end);
    panel.log_sum_exp2[slot] = live ? log_sum_exp[token * a.heads + head] * M_LOG2E_F : 0;
    panel.dots[slot] = dot, panel.key_begin[slot] = uint(begin), panel.key_end[slot] = uint(end);
}

/** Stages @p width channels from @p depth_first of the task's 32 folded rows from @p first into
 *  @p query_tile and @p gradient_tile, output gradients rounded to BF16, zeros past every edge. */
inline void nk_attention_backward_stage_rows_metal_(device uchar const *queries, device uchar const *output_gradient,
                                                    thread nk_attention_work_metal_t const &work,
                                                    constant nk_attention_arguments_metal_t &a, ulong key_value_head,
                                                    ulong first, ulong depth_first, uint width,
                                                    threadgroup bfloat *query_tile, threadgroup bfloat *gradient_tile,
                                                    uint thread_index) {
    ulong const group_size = a.heads / a.kv_heads;
    for (uint cell = thread_index; cell < 32 * width; cell += 128) {
        uint const slot = cell / width, channel = uint(depth_first) + cell % width;
        ulong const entry = first + slot, token = work.query_first + entry / group_size;
        ulong const head = key_value_head * group_size + entry % group_size;
        bool const live = entry < work.queries * group_size && channel < a.depth;
        query_tile[cell] = bfloat(
            live ? nk::bf16_t::load(queries + token * a.query_stride + head * a.depth * sizeof(bfloat), channel) : 0);
        gradient_tile[cell] = nk_attention_backward_narrow_bf16_metal_(
            live ? nk::f32_t::load(output_gradient + token * a.output_stride + head * a.depth * sizeof(float), channel)
                 : 0);
    }
}

/** Stages @p width channels from @p depth_first of 32 rows of @p plane, the task's K or V, from key
 *  @p first into @p tile, zeros past every edge. */
inline void nk_attention_backward_stage_plane_metal_(device uchar const *plane,
                                                     thread nk_attention_work_metal_t const &work,
                                                     constant nk_attention_arguments_metal_t &a, ulong first,
                                                     ulong depth_first, uint width, threadgroup bfloat *tile,
                                                     uint thread_index) {
    ulong const row_bytes = a.depth * sizeof(bfloat);
    for (uint cell = thread_index; cell < 32 * width; cell += 128) {
        ulong const position = first + cell / width;
        uint const channel = uint(depth_first) + cell % width;
        tile[cell] = bfloat(
            position < work.length && channel < a.depth ? nk::bf16_t::load(plane + position * row_bytes, channel) : 0);
    }
}

/** Turns a tile's scores S and weight gradients dP, its 32 folded rows by 32 keys from
 *  @p key_first, into BF16 weights and score gradients, zero outside each row's band and laid out
 *  by keys for the key @p pass: P = 2^(S · scale₂ − lse₂) and dS = P · (dP − D) · scale. Returns
 *  whether a cell outside its row's band met a non-finite S or dP, which the products would turn
 *  into NaN through its zero, or a cell inside it got a non-finite dS. */
inline bool nk_attention_backward_weights_metal_(threadgroup float const *scores,
                                                 threadgroup float const *weight_gradients, threadgroup bfloat *weights,
                                                 threadgroup bfloat *score_gradients,
                                                 threadgroup nk_attention_backward_panel_metal_t const &panel,
                                                 constant nk_attention_backward_arguments_metal_t &b, ulong key_first,
                                                 uint thread_index, nk_attention_backward_pass_metal_t pass) {
#pragma clang fp contract(off) reassociate(off)
    bool unseen_non_finite = false;
    for (uint cell = thread_index; cell < 32 * 32; cell += 128) {
        uint const row = cell / 32, key = cell % 32;
        ulong const position = key_first + key;
        float weight = 0, score_gradient = 0;
        if (position >= panel.key_begin[row] && position < panel.key_end[row]) {
            weight = nk_exp2_metal_(scores[cell] * b.attention.scale2 - panel.log_sum_exp2[row]);
            score_gradient = weight * (weight_gradients[cell] - panel.dots[row]) * b.scale;
            // dP and D of finite operands can each overflow F32; the redo rebuilds dS
            unseen_non_finite |= !isfinite(score_gradient);
        }
        else unseen_non_finite |= !isfinite(scores[cell]) || !isfinite(weight_gradients[cell]);
        uint const slot = pass == nk_attention_backward_keys_metal_k ? key * 32 + row : cell;
        weights[slot] = nk_attention_backward_narrow_bf16_metal_(weight);
        score_gradients[slot] = nk_attention_backward_narrow_bf16_metal_(score_gradient);
    }
    return unseen_non_finite;
}

/** The key and value gradients of the key at @p position of @p work, a simdgroup summing over the
 *  folded rows whose band shows it, in order, straight into @p key_gradient_row and
 *  @p value_gradient_row: P = 2^(score₂ − lse₂) and dS = P · (dO · V − D) · scale. */
inline void nk_attention_backward_key_bf16_metal_(device uchar const *queries, device uchar const *output,
                                                  device float const *log_sum_exp, device uchar const *output_gradient,
                                                  constant nk_attention_backward_arguments_metal_t &b,
                                                  thread nk_attention_work_metal_t const &work, ulong key_value_head,
                                                  ulong position, device float *key_gradient_row,
                                                  device float *value_gradient_row, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    constant nk_attention_arguments_metal_t &a = b.attention;
    ulong const group_size = a.heads / a.kv_heads, row_bytes = a.depth * sizeof(bfloat);
    uint const depth = uint(a.depth);
    device uchar const *key = work.keys + position * row_bytes, *value = work.values + position * row_bytes;
    for (uint channel = lane; channel < depth; channel = depth - channel <= 32 ? depth : channel + 32)
        key_gradient_row[channel] = 0, value_gradient_row[channel] = 0;
    for (ulong entry = 0; entry < work.queries * group_size; ++entry) {
        ulong const row = entry / group_size, token = work.query_first + row;
        ulong const head = key_value_head * group_size + entry % group_size;
        ulong begin, end;
        nk_attention_row_range_metal_(a, work.first_position + long(row), work.length, begin, end);
        if (position < begin || position >= end) continue;
        ulong const output_offset = token * a.output_stride + head * a.depth * sizeof(float);
        device uchar const *query = queries + token * a.query_stride + head * row_bytes;
        device float const *gradient = (device float const *)(output_gradient + output_offset);
        float const dot = nk_attention_backward_row_dot_metal_(output, output_gradient, output_offset, depth, lane);
        float2 const dots = simd_sum(nk_attention_backward_dots_metal_(query, gradient, key, value, depth, lane));
        float const weight = nk_exp2_metal_(dots.x * a.scale2 - log_sum_exp[token * a.heads + head] * M_LOG2E_F);
        float score_gradient = weight * (dots.y - dot) * b.scale;
        // dP and D of finite operands can each overflow F32 while dO · (V − O) stays finite
        if (!isfinite(score_gradient))
            score_gradient = nk_attention_backward_recenter_metal_(gradient,
                                                                   (device float const *)(output + output_offset),
                                                                   value, score_gradient, weight, b.scale, depth, lane);
        nk_attention_backward_add_gradients_metal_(weight, score_gradient, query, gradient, depth, lane,
                                                   key_gradient_row, value_gradient_row);
    }
}

/** Writes the 32 rows of 128 columns from @p slice that @p tile holds to the gradient rows from
 *  @p gradient, @p stride bytes apart, skipping rows from @p rows on and columns past @p depth,
 *  then waits for the threadgroup. */
inline void nk_attention_backward_store_keys_metal_(threadgroup float const *tile, device uchar *gradient, ulong stride,
                                                    ulong rows, ulong slice, ulong depth, uint thread_index) {
    for (uint cell = thread_index; cell < 32 * 128; cell += 128) {
        ulong const position = cell / 128, channel = slice + cell % 128;
        if (position < rows && channel < depth)
            nk::f32_t::store(gradient + position * stride, uint(channel), tile[cell]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void nk_attention_backward_keys_bf16_metal_kernel_(constant nk_attention_backward_arguments_metal_t &arguments
                                                          [[buffer(0)]],
                                                          uint2 group [[threadgroup_position_in_grid]],
                                                          uint2 groups [[threadgroups_per_grid]],
                                                          uint warp [[simdgroup_index_in_threadgroup]],
                                                          uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *queries = (device uchar const *)arguments.attention.queries;
    device uchar const *packed = (device uchar const *)arguments.attention.packed;
    device uchar const *output = (device uchar const *)arguments.attention.output;
    device uint const *query_offsets = (device uint const *)arguments.attention.query_offsets;
    device float const *log_sum_exp = (device float const *)arguments.attention.log_sum_exp;
    device uchar const *output_gradient = (device uchar const *)arguments.output_gradient;
    device uchar *key_gradient = (device uchar *)arguments.key_gradient;
    device uchar *value_gradient = (device uchar *)arguments.value_gradient;
    threadgroup float queries_tile[8 * 256], gradients_tile[8 * 256];
    threadgroup nk_attention_backward_rows_metal_t rows;
    if (arguments.attention.depth <= 256)
        nk_attention_backward_keys_bf16_metal_(queries, packed, output, query_offsets, arguments, log_sum_exp,
                                               output_gradient, key_gradient, value_gradient, group, groups, warp, lane,
                                               queries_tile, gradients_tile, rows,
                                               nk_attention_accumulate_registers_metal_k);
    else
        nk_attention_backward_keys_bf16_metal_(queries, packed, output, query_offsets, arguments, log_sum_exp,
                                               output_gradient, key_gradient, value_gradient, group, groups, warp, lane,
                                               queries_tile, gradients_tile, rows,
                                               nk_attention_accumulate_device_metal_k);
}

kernel void nk_attention_backward_queries_bf16_metal_kernel_(constant nk_attention_backward_arguments_metal_t &arguments
                                                             [[buffer(0)]],
                                                             uint2 group [[threadgroup_position_in_grid]],
                                                             uint2 groups [[threadgroups_per_grid]],
                                                             uint warp [[simdgroup_index_in_threadgroup]],
                                                             uint lane [[thread_index_in_simdgroup]]) {
    device uchar const *queries = (device uchar const *)arguments.attention.queries;
    device uchar const *packed = (device uchar const *)arguments.attention.packed;
    device uchar const *output = (device uchar const *)arguments.attention.output;
    device uint const *query_offsets = (device uint const *)arguments.attention.query_offsets;
    device float const *log_sum_exp = (device float const *)arguments.attention.log_sum_exp;
    device uchar const *output_gradient = (device uchar const *)arguments.output_gradient;
    device uchar *query_gradient = (device uchar *)arguments.query_gradient;
    threadgroup float keys_tile[8 * 256], values_tile[8 * 256];
    if (arguments.attention.depth <= 256)
        nk_attention_backward_queries_bf16_metal_(queries, packed, output, query_offsets, arguments, log_sum_exp,
                                                  output_gradient, query_gradient, group, groups, warp, lane, keys_tile,
                                                  values_tile, nk_attention_accumulate_registers_metal_k);
    else
        nk_attention_backward_queries_bf16_metal_(queries, packed, output, query_offsets, arguments, log_sum_exp,
                                                  output_gradient, query_gradient, group, groups, warp, lane, keys_tile,
                                                  values_tile, nk_attention_accumulate_device_metal_k);
}
