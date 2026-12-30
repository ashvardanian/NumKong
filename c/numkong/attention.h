/**
 *  @file c/numkong/attention.h
 *  @author Ash Vardanian
 *  @date January 11, 2026
 *  @brief SIMD-accelerated ragged Transformer attention.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  Contains the following dispatch points:
 *
 *  - <tt>nk_attention_pack_size_\<dtype\>_best</tt> - bytes of a pack whose segments hold slots of key rows
 *  - <tt>nk_attention_pack_\<dtype\>_best</tt> - K/V packing into backend-opaque, slot-sized planes
 *  - <tt>nk_attention_append_\<dtype\>_best</tt> - new K/V rows written after each segment's keys, in place
 *  - <tt>nk_attention_packed_\<dtype\>_best</tt> - attention over the batch under a band of visible keys
 *  - <tt>nk_attention_packed_gradients_\<dtype\>_best</tt> - the gradients with respect to queries, keys
 *    and values, for training
 *  - <tt>nk_attention_packed_shape_\<dtype\>_best</tt> - a pack's shape, slot boundaries and stored
 *    key counts, with the append flags as statuses
 *
 *  For dtypes:
 *
 *  - 16-bit brain-floating and IEEE half-precision numbers → 32-bit floats
 *  - 8-bit @c e4m3 floating point numbers and 8-bit integers → 32-bit floats
 *  - block-scaled NVFP4, MXFP4, MXFP6 (E2M3, E3M2) and MXFP8 (E4M3, E5M2) → 32-bit floats
 *
 *  For hardware architectures:
 *
 *  - x86: Haswell, Skylake, Ice Lake (I8), Genoa, Sapphire Rapids AMX, Diamond Rapids AMX (E4M3)
 *  - Arm: SME, baseline NEON, and its per-feature capabilities (BFDOT for BF16 and the MX formats,
 *    FHM for F16, E4M3 and NVFP4, SDOT for I8)
 *  - RISC-V vectors and WebAssembly relaxed SIMD
 *  - NVIDIA: the CUDA baseline on every device, Ampere @c mma.sync from compute capability 8.0,
 *    Hopper @c wgmma, @c tcgen05 on datacenter Blackwell and Blackwell Ultra, and native E4M3 and
 *    NVFP4 on Blackwell RTX
 *  - AMD: the ROCm baseline on every device, CDNA3, CDNA4 and CDNA5 matrix cores
 *  - Apple: the Metal baseline on every GPU, SIMD-group matrices from family 9, and the tensor
 *    operations of the family 10 Neural Accelerators
 *  - portable serial fallback
 *
 *  @section attention_usage Usage and Benefits
 *
 *  Transformer inference packs many variable-length segments into one flat token buffer, and this
 *  family computes attention for the whole batch in one call over UForm's @c key_offsets prefix
 *  sums, the cu_seqlens convention, and @c key_lengths. Self-attention, cross-attention, and
 *  single-query pooling share one kernel and differ only in their per-segment query counts.
 *
 *  Each segment owns a slot of key rows, from <tt>key_offsets[s]</tt> to <tt>key_offsets[s + 1]</tt>, and
 *  holds <tt>key_lengths[s]</tt> keys at its start. A pack sizes every plane by the slot and keeps the
 *  rows past the keys zero, so a decoding cache is packed once with spare rows and then grows by
 *  appends, each writing new rows after a segment's keys and advancing its stored length:
 *
 *  @code{.c}
 *  nk_u32_t offsets[] = {0, 1024, 2048}, lengths[] = {100, 530};   // 2 sequences, 1024-row slots
 *  nk_capability_t cpu;
 *  nk_workspace_t workspace;
 *  nk_capabilities_enabled_cpu(&cpu);
 *  nk_attention_pack_size_bf16_best(kv_heads, 128, 2048, 2, &workspace, cpu);    // every slot's rows
 *  void *kv = aligned_alloc(64, workspace.device.fastest_bytes);
 *  nk_attention_pack_bf16_best(kv_heads, 128, offsets, lengths, 2, keys, stride, values, stride, kv, 0,
 *                              NUMKONG_SIZE_MAX, cpu, NULL);
 *  nk_size_t const all = NUMKONG_SIZE_MAX;
 *  nk_u32_t prompts[] = {0, 100, 630};   // prefill: each prompt's rows attend causally to its keys
 *  nk_attention_packed_bf16_best(heads, kv_heads, 128, prompts, 630, scale, all, 0, queries, query_stride, kv,
 *                                out, out_stride, NULL, 0, 630 * heads, NULL, 0, cpu, NULL);
 *  nk_u32_t one_each[] = {1, 1}, steps[] = {0, 1, 2};   // decode: one new token per sequence
 *  nk_attention_append_bf16_best(kv_heads, 128, one_each, 2, new_keys, stride, new_values, stride, kv, 0,
 *                                NUMKONG_SIZE_MAX, cpu, NULL);   // stored lengths become 101 and 531
 *  nk_attention_packed_bf16_best(heads, kv_heads, 128, steps, 2, scale, all, 0, new_queries, query_stride, kv,
 *                                out, out_stride, NULL, 0, 2 * heads, NULL, 0, cpu, NULL);
 *  @endcode
 *
 *  Q, K, V, O use the activations-natural layout of shape @b [tokens,heads,depth] with byte
 *  strides, so a fused QKV projection output of shape @b [tokens,3,hidden] is consumable in place.
 *  Packing and appending take a [tasks_begin, tasks_end) window over the flat
 *  @b [segments,kv_heads] grid, and attention one over the flat @b [query_tokens,heads] grid of
 *  output rows, which @c log_sum_exp shares. Tasks touch disjoint outputs and windows run in any
 *  order, so callers parallelize by cutting each grid into a few windows of equal cost per thread,
 *  one thread per physical core, an attention row costing the keys it sees; append windows hold
 *  whole segments. Outputs are F32: every consumer in a transformer block, such as normalization
 *  and residual epilogues, wants the accumulator precision anyway.
 *
 *  Unlike cuDNN's fused attention, limited to head dimensions ≤ 256 and a multiple of 8 for 16-bit
 *  dtypes, any <tt>depth ≥ 1</tt> is supported: SIMD backends cover 1…256 with internal zero-padding, and
 *  larger head dimensions fall back to the width-agnostic serial kernel. The fallback rule is a
 *  pure function of the arguments, so packing and attention always agree on the buffer format.
 *
 *  Attention @c packed is the twin of @c nk_dots_packed: queries meet packed keys and values as A
 *  meets packed B. A family gets a new verb when its operands or outputs differ, and a parameter
 *  when only the visible region does: @c nk_dots_symmetric is a verb, as it reads one operand and
 *  fills the upper triangle, the @c nk_diagonal_band_t (0, NUMKONG_SIZE_MAX), that A × Aᵀ mirrors.
 *  Masking keeps the operands and outputs of @c packed, so it is the @c keys_before and
 *  @c keys_after band of every attention verb.
 *
 *  @section attention_research Open Research Directions
 *
 *  Score-function replacements. On AMX, tile registers support only load/store/zero and
 *  matrix-multiply — no elementwise ops — so any per-pair scoring function — softmax, sigmoid,
 *  ReLU² — forces the O(n²) score matrix through one memory → vector → memory round trip per panel.
 *  Measured on one Sapphire Rapids core at q = kv = 1024, d = 128: softmax ≈ 0.82 TFLOPS, ReLU² ≈
 *  1.1 TFLOPS, sigmoid ≈ softmax — the division costs what the max/sum bookkeeping saves — and the
 *  tile ops alone ≈ 3.1 TFLOPS. ReLU²-scored attention is the cheapest per-pair option, but has no
 *  known production deployments and requires training-time adoption with QK-norm, LayerScale, and
 *  1/n scaling; validation loss does not predict its downstream failures, so retrieval-style probes
 *  are the gate. No zero-shot, quantization-style, softmax → ReLU² conversion exists; the nearest
 *  published path is a short annealing phase at the end of pretraining.
 *
 *  @see ReLU/n scoring at softmax parity in ViTs: https://arxiv.org/abs/2309.08586
 *  @see Sigmoid attention theory, with ReLU² baselines and the QK-norm plus LayerScale stack: https://arxiv.org/abs/2409.04431
 *  @see 1-3B replication of 20 modifications, showing the hidden sigmoid retrieval collapse: https://arxiv.org/abs/2605.20798
 *  @see Polynomial softmax substitutes as Frobenius-norm regularization of attention: https://arxiv.org/abs/2410.18613
 *
 *  Linearized attention, also called kernelized, computes O = φ(Q) · (φ(K)ᵀ V), moving the
 *  nonlinearity from per-pair to per-token: the O(n · d) feature maps run on vector units while
 *  both contractions stay in the matrix unit, meeting at a d × d intermediate — the only attention
 *  class with no O(n²) tile ↔ vector crossover at all, and O(n · d²) complexity — ≈128× less
 *  arithmetic at 16K tokens, d = 128. Bottlenecks: quality at contrastive encoder scale is
 *  unproven; production encoder adoption is near zero; converting pretrained softmax checkpoints
 *  needs distillation — 0.005-2% of pretraining tokens — never a gradient-free swap; and the d × d
 *  state must requantize to BF16 between the two matrix multiplications.
 *
 *  @see EfficientViT-SAM, a shipped ReLU-kernel linear attention encoder at SAM-ViT-H quality: https://arxiv.org/abs/2402.05008
 *  @see LoLCATs low-rank linearization of Llamas: https://arxiv.org/abs/2410.10254
 *  @see RADLADS conversion at <0.005% of pretraining: https://arxiv.org/abs/2505.03005
 *  @see Hedgehog, why zero-shot kernel swaps collapse: https://arxiv.org/abs/2402.04347
 *
 *  @section attention_masks Causal, Sliding-Window and Bidirectional Masks
 *
 *  Each segment's queries align to the end of its keys: row @c r of a segment with @c q queries and
 *  @c k keys sits at the signed position <tt>p = r + k − q</tt>, and key <tt>j < k</tt> is visible when
 *  <tt>p − keys_before ≤ j ≤ p + keys_after</tt>, with saturating arithmetic and @c NUMKONG_SIZE_MAX
 *  unbounded on either side. Causal attention is (NUMKONG_SIZE_MAX, 0), a sliding window of @c w
 *  keys is (w − 1, 0), and bidirectional attention is (NUMKONG_SIZE_MAX, NUMKONG_SIZE_MAX).
 *  Prefill, decode and ragged chunked prefill against a longer cache need no offset, as every
 *  segment's <tt>k − q</tt> places its rows, and the segment directory already provides block-diagonal
 *  document masking for packed batches. Rows that see no key, such as <tt>p < 0</tt> under a causal mask,
 *  produce zeros and a log-sum-exp of −∞, as do segments with no keys.
 *
 *  Masking clips each row's key range instead of writing −∞ scores, because the clamped @c exp2,
 *  SME rounding, and I8 score differences all misbehave on sentinels. Tiles of a query block and a
 *  KV panel outside the band are skipped outright, so causality is ≈2× fewer FLOPs at equal
 *  context, tiles inside it run unmasked, and a row that sees no key of a panel keeps its running
 *  maximum. Deliberately out of scope: ALiBi, logit soft-capping, and paged KV caches.
 *
 *  @see FlashAttention-2 causal tiling and work skipping: https://arxiv.org/abs/2307.08691
 *  @see Mistral 7B, sliding-window attention in production: https://arxiv.org/abs/2310.06825
 *
 *  @section attention_references References
 *
 *  @see FlashAttention-2 tiling and the online softmax: https://arxiv.org/abs/2307.08691
 *  @see cuDNN attention shape constraints for comparison: https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html
 *  @see x86 intrinsics: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
 *  @see Arm intrinsics: https://developer.arm.com/architectures/instruction-sets/intrinsics/
 */
#ifndef NUMKONG_ATTENTION_H
#define NUMKONG_ATTENTION_H

#include "numkong/types.h"        // `nk_workspace_t`
#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/**
 *  @brief Returns bytes enough to pack a ragged batch of segments however its tokens split.
 *  @param[in] key_value_head_count Number of K/V heads, a nonzero divisor of the query head count;
 *      attention must take it and @p depth as packed, and only debug builds assert these rules.
 *  @param[in] depth Head dimension; any value ≥ 1.
 *  @param[in] token_count Key rows across all segments' slots, <tt>key_offsets[S] − key_offsets[0]</tt>,
 *      which every pack reserves.
 *  @param[in] segment_count Number of segments packed together.
 *  @param[out] workspace The packed buffer's size, as its device block.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *
 *  @note The packed layout is backend-specific and must be produced by the matching pack function.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities);

/**
 *  @brief Reads a packed KV cache's shape from its header, locates its slots and key counts, and
 *      reports the flags appends set.
 *  @param[in] key_value_packed A buffer produced by the matching @c nk_attention_pack_bf16_best.
 *  @param[out] key_value_head_count Receives the K/V head count.
 *  @param[out] depth Receives the head dimension.
 *  @param[out] segments Receives the segment count.
 *  @param[out] key_offsets Points at the pack's @p segments + 1 slot boundaries.
 *  @param[out] key_lengths Points at the pack's @p segments stored key counts.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  Any CPU capability can read a CPU pack's directory. The locators point into the pack, in host or
 *  device memory, whichever holds it. Reading a GPU header waits on @p stream.
 *
 *  Both flags stay set from the append that raised them until the next pack, so a check after many
 *  appends sees every one of them.
 *
 *  @par Statuses:
 *  - @c nk_unexpected_dimensions_k Once any append since the pack clipped rows at a full slot, or
 *    left out NVFP4 rows under other tensor scales; every output is written.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_device_code_mismatch_k A GPU stream capturing a graph, which reading the header
 *    back would void.
 */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_best(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                            nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_best(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                           nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_best(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                            nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_best(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_best(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                             nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_best(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                             nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Packs a ragged batch of K and V segments into a backend-opaque layout.
 *  @param[in] key_value_head_count K/V heads, at most the query head count.
 *  @param[in] depth Head dimension.
 *  @param[in] key_offsets The @p segment_count + 1 slot boundaries: segment @c s keeps its keys in
 *      rows <tt>key_offsets[s]</tt> onward, and may leave spare capacity before <tt>key_offsets[s + 1]</tt>.
 *      Must not decrease.
 *  @param[in] key_lengths Keys each segment holds, at most its slot's width; zeros mark padding
 *      slots. Null means every slot is full: the difference of consecutive @p key_offsets.
 *  @param[in] segment_count Number of segments in the batch.
 *  @param[in] keys Token-major matrix, one row of @p key_value_head_count × @p depth
 *      contiguous elements per token, with strided rows. Packing fuses no transposition, so
 *      depth-major K is transposed in a separate pass first.
 *  @param[in] key_stride Row (token) stride of @p keys in bytes.
 *  @param[in] values Token-major matrix shaped like @p keys. Depth-major V is likewise
 *      transposed in a separate pass first.
 *  @param[in] value_stride Row (token) stride of @p values in bytes.
 *  @param[out] key_value_packed 64-byte-aligned buffer of @c nk_attention_pack_size_* bytes.
 *  @param[in] tasks_begin First task of a window over the segments × K/V heads grid.
 *  @param[in] tasks_end End of that half-open window, clipped to the grid.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  Every plane spans its segment's slot: rows past the segment's keys are zero, and
 *  @c nk_attention_append_bf16_best fills them later.
 *  GPU packs read the arrays on the device, so only their counts are checked.
 *  Windows let callers pack in parallel and in any order: tasks write disjoint ranges, the window
 *  starting at task 0 also writes the header and directory, and no window reads them.
 *
 *  @par Statuses:
 *  - @c nk_unexpected_dimensions_k A count over @c UINT32_MAX, slots that decrease or overflow, or
 *    a block-scaled @p depth that splits a block.
 *  - @c nk_misaligned_k A misaligned operand or stride on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_attention_pack_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capabilities, nk_stream_t stream);

/** Packs block-scaled K and V as @c nk_attention_pack_bf16_best does, from references to their
 *  codes, block scales and NVFP4 tensor scale; @p depth is a whole number of blocks, and the
 *  strides count bytes of codes. */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Appends new K and V rows to the segments of a pack, each after the keys it holds and
 *      within its slot, in the layout of the capability that packed it, then advances the lengths
 *      stored in the pack, so decoding grows a cache without repacking it.
 *  @param[in] key_value_head_count K/V heads, as packed.
 *  @param[in] depth Head dimension, as packed.
 *  @param[in] append_counts New rows per segment, 0 for a segment that takes none.
 *  @param[in] segment_count Number of segments, as packed.
 *  @param[in] keys Token-major new key rows, segment after segment, laid out as the pack's keys.
 *  @param[in] key_stride Row (token) stride of @p keys in bytes.
 *  @param[in] values Token-major new value rows, shaped like @p keys.
 *  @param[in] value_stride Row (token) stride of @p values in bytes.
 *  @param[in,out] key_value_packed A pack from the same capability; it reads the stored lengths
 *      and advances them.
 *  @param[in] tasks_begin First task of a window over the segments × K/V heads grid.
 *  @param[in] tasks_end End of that half-open window, clipped to the grid.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  GPU appends read the arrays on the device, so only their counts are checked.
 *  Windows hold whole segments: a segment's length advances with its last K/V head, after its
 *  other heads wrote at the old length, so concurrent windows never race on a length.
 *  Rows past a full slot are dropped, and the header's @c overflowed flag is set.
 *  An MX plane whose block scales the new rows move re-encodes from the source rows the pack
 *  keeps, so the pack equals a fresh one of the grown segments.
 *  NVFP4 rows share the pack's tensor scales: rows under others are left out and flag the pack
 *  until the next pack, as the shape verb reports; a GPU append flags it without waiting.
 *
 *  @par Statuses:
 *  - @c nk_unexpected_dimensions_k No K/V heads, a shape other than the pack's, a count over
 *    @c UINT32_MAX, a window splitting a segment's K/V heads, or, on the CPU and Metal, NVFP4 rows
 *    under other tensor scales.
 *  - @c nk_misaligned_k A misaligned operand or stride on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_attention_append_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capabilities,
                                                      nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capabilities,
                                                      nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_capability_t capabilities,
                                                       nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_capability_t capabilities,
                                                       nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream);

/**
 *  @brief Ragged scaled-dot-product attention under a band of visible keys.
 *
 *  Computes O[s] = softmax(Q[s] × K[s]ᵀ × scale) × V[s] for every segment s over the keys each
 *  query row sees, as @ref attention_masks defines. Covers self-attention, where @p query_offsets
 *  equal the pack-time @c key_offsets, cross-attention, and pooling, where
 *  <tt>query_offsets = {0, 1, 2, …}</tt> holds one query per segment, plus GQA/MQA via
 *  @p key_value_head_count < @p head_count. Pack @p key_value_packed with the same
 *  @p capabilities: a pack from another capability is undefined behavior that no kernel detects.
 *
 *  @param[in] head_count Query heads.
 *  @param[in] key_value_head_count K/V heads, at most @p head_count.
 *  @param[in] depth Head dimension.
 *  @param[in] query_offsets First query row of each segment, as segment count + 1 prefix sums.
 *  @param[in] query_token_count Query rows the call addresses, <tt>query_offsets[segments]</tt>; GPU
 *      kernels size tensor maps and workspaces from it without reading the offsets.
 *  @param[in] scale Score multiplier, typically 1 / √depth.
 *  @param[in] keys_before Keys visible before each query's position: @c NUMKONG_SIZE_MAX for causal
 *      and bidirectional attention, <tt>w − 1</tt> for a sliding window of @c w keys.
 *  @param[in] keys_after Keys visible after each query's position: @c 0 for causal attention,
 *      @c NUMKONG_SIZE_MAX for bidirectional.
 *  @param[in] queries Token-major matrix, one row of @p head_count × @p depth elements per query
 *      token, with @p query_stride bytes between rows.
 *  @param[in] query_stride Row (token) stride of @p queries in bytes.
 *  @param[in] key_value_packed Buffer produced by the matching @c nk_attention_pack_* backend.
 *  @param[out] output Token-major F32 matrix, one row of @p head_count × @p depth elements per
 *      query token, with @p output_stride bytes between rows.
 *  @param[in] output_stride Row (token) stride of @p output in bytes.
 *  @param[out] log_sum_exp Optional natural log of Σ exp(score multiplier × q · k) over each row's
 *      keys, one per query token and head, @b [query_tokens,heads] with no padding, −∞ for a row
 *      without keys: what the backward pass recomputes the weights from. Null skips it.
 *  @param[in] tasks_begin First task of a window over the query tokens × heads grid, task
 *      t × @p head_count + h being head @c h of query token @c t, as in @p log_sum_exp.
 *  @param[in] tasks_end End of that half-open window, clipped to the grid's live rows from
 *      @p query_offsets[0] × @p head_count. A window partitions the rows of @p output and
 *      @p log_sum_exp the call writes, per query token × head, so callers parallelize freely; a
 *      window may split a segment or a head group.
 *  @param[in] workspace Scratch memory on @c nk_default_alignment_k, on the device of @p stream,
 *      used in its order, so the caller frees it only once the stream passes the call.
 *  @param[in] workspace_bytes A size the @c nk_attention_packed_workspace_bf16_best record
 *      accepts; any other returns @c nk_unexpected_dimensions_k.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned @p workspace, or any misaligned operand or stride on a GPU.
 *  - @c nk_unexpected_dimensions_k Invalid workspace size or head grouping, or on a CPU,
 *    pack dimensions or query offsets inconsistent with the supplied counts.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_attention_packed_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Reports the scratch @c nk_attention_packed_bf16_best accepts for these shapes.
 *
 *  Only the Metal capabilities take one, for decoding at most four query rows against long keys,
 *  so every other capability reports all zero. The sizes hold whenever the shapes allow the fast
 *  path, which may still decline it for the call's pointers or key count.
 *
 *  @param[in] head_count Query heads.
 *  @param[in] key_value_head_count K/V heads, at most @p head_count.
 *  @param[in] depth Head dimension.
 *  @param[in] query_token_count Query rows the call addresses.
 *  @param[in] keys_before Keys visible before each query's position.
 *  @param[in] keys_after Keys visible after each query's position.
 *  @param[out] workspace The scratch the call accepts, all zero when it never takes any.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of the call, whose device sets the sizes.
 *
 *  Every other parameter follows @c nk_attention_packed_bf16_best.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_capability_t capabilities,
                                                               nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace,
                                                                 nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace,
                                                                 nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Gradients of ragged attention with respect to its queries, keys and values.
 *
 *  Recomputes every attention weight from @p log_sum_exp, so nothing of the forward but its output
 *  and that per-row statistic is kept. The gradients are F32 and overwritten: @p query_gradient
 *  holds one row of @p head_count × @p depth elements per query token, while @p key_gradient and
 *  @p value_gradient hold one row of @p key_value_head_count × @p depth elements per key token,
 *  token @c t of segment @c s at row <tt>key_offsets[s] + t</tt>, with the offsets the pack stored. Rows
 *  past a segment's key count, the gaps and tails before the next segment's first key, are never
 *  written, so callers zero them when they matter. Tasks cover the segments × key-value heads grid,
 *  each owning one KV head of one segment together with the query heads sharing it, so tasks write
 *  disjoint gradients and each sums in a fixed order. The Blackwell kernels run a single pass for
 *  BF16 heads of 64 or 128 dimensions with 16-byte aligned rows, given a workspace of
 *  @p query_token_count × @p head_count × (2 × @p depth + 4) bytes, as
 *  @c nk_attention_packed_gradients_workspace_bf16_best reports, and add the @p query_gradient
 *  partials of different key blocks in F32 in any order.
 *  Other GPU calls, and GPU calls without a workspace, take the two-pass path.
 *  SIMD CPU tiers stage one panel of keys and one block of query rows in the workspace, sized by
 *  @p depth and the vector length, and refuse a smaller one with @c nk_unexpected_dimensions_k;
 *  serial needs none.
 *
 *  @param[in] head_count Query heads.
 *  @param[in] key_value_head_count K/V heads, at most @p head_count.
 *  @param[in] depth Head dimension.
 *  @param[in] query_offsets First query row of each segment, as in the forward pass.
 *  @param[in] query_token_count Query rows the call addresses, as in the forward pass.
 *  @param[in] scale Score multiplier of the forward pass.
 *  @param[in] keys_before Keys before each query that it saw in the forward pass.
 *  @param[in] keys_after Keys after each query that it saw in the forward pass.
 *  @param[in] queries The forward's queries, with @p query_stride bytes between token rows.
 *  @param[in] query_stride Row (token) stride of @p queries in bytes.
 *  @param[in] key_value_packed The pack the forward pass read.
 *  @param[in] output The forward's output for these queries and pack.
 *  @param[in] output_gradient Gradient of the loss with respect to @p output, laid out like it.
 *  @param[in] output_stride Row (token) stride of @p output and @p output_gradient in bytes.
 *  @param[in] log_sum_exp The forward's natural log of Σ exp(scale × score) over each row's keys,
 *      one per query token and head, @b [query_tokens,heads] with no padding.
 *  @param[out] query_gradient Gradient with respect to @p queries.
 *  @param[in] query_gradient_stride Bytes between the @p query_gradient rows of consecutive tokens.
 *  @param[out] key_gradient Gradient with respect to the packed keys.
 *  @param[out] value_gradient Gradient with respect to the packed values.
 *  @param[in] key_value_gradient_stride Bytes between the gradient rows of consecutive key tokens.
 *  @param[in] tasks_begin First task of a window over the segments × key-value heads grid.
 *  @param[in] tasks_end End of that half-open window, clipped to the grid. A window partitions the
 *      outputs the call writes: segments × K/V heads own their @p key_gradient and
 *      @p value_gradient rows and the @p query_gradient rows of their query heads.
 *  @param[in] workspace Scratch memory on @c nk_default_alignment_k, on the device of @p stream.
 *  @param[in] workspace_bytes A size the @c nk_attention_packed_gradients_workspace_bf16_best
 *      record accepts; any other returns @c nk_unexpected_dimensions_k.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  Every other parameter and status follows @c nk_attention_packed_bf16_best, and a CPU workspace
 *  off F32 alignment returns @c nk_misaligned_k.
 */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Reports the scratch @c nk_attention_packed_gradients_bf16_best accepts for these shapes,
 *      as @c nk_attention_packed_workspace_bf16_best does for attention: one panel of keys and one
 *      block of query rows on SIMD CPU tiers, sized by the depth and the vector length, none on
 *      serial, and the Blackwell single pass for BF16 on the GPU.
 *  @param[in] head_count Query heads.
 *  @param[in] key_value_head_count K/V heads, at most @p head_count.
 *  @param[in] depth Head dimension.
 *  @param[in] query_token_count Query rows the call addresses.
 *  @param[in] keys_before Keys before each query that it saw in the forward pass.
 *  @param[in] keys_after Keys after each query that it saw in the forward pass.
 *  @param[out] workspace The scratch the call accepts, all zero when it never takes any.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of the call, whose device sets the sizes.
 */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream);

/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief NeoX split-half rotary position embedding (RoPE): rotates channel pairs
 *      by per-token angles.
 *
 *  Rotates the channel pair i and i + h of every head in every row, h being half the @p depth:
 *
 *  @verbatim
 *  y[i]     = x[i] · cos - x[i + h] · sin
 *  y[i + h] = x[i] · sin + x[i + h] · cos
 *  @endverbatim
 *
 *  The rotation is linear, so FP8 codes rotate at their own scale and need none passed.
 *
 *  @param[in] x Input token matrix of shape @p rows by @p head_count × @p depth.
 *  @param[in] cos Per-token cosine angle grid of shape @p rows by @p depth / 2, shared by heads.
 *  @param[in] sin Per-token sine angle grid of shape @p rows by @p depth / 2, shared across heads.
 *  @param[out] y Output matrix, same shape and dtype as @p x; may alias @p x for in-place rotation.
 *  @param[in] rows The number of token rows.
 *  @param[in] head_count The number of heads per token.
 *  @param[in] depth The even number of channels per head.
 *  @param[in] x_stride Row stride of @p x in bytes.
 *  @param[in] y_stride Row stride of @p y in bytes.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_unexpected_dimensions_k An odd @p depth on a GPU.
 *  - @c nk_misaligned_k A misaligned operand or stride on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_attention_rope_f32_best(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_capability_t capabilities,
                                                   nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_best(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride,
                                                    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_best(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride,
                                                    nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_serial(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_f16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_serial(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_serial(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_serial(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_serial(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_serial(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_bf16_t const *keys,
                                                      nk_size_t key_stride, nk_bf16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_f16_t const *keys,
                                                     nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_e4m3_t const *keys,
                                                      nk_size_t key_stride, nk_e4m3_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                    nk_i8_t const *values, nk_size_t value_stride,
                                                    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                       nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                       nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_serial(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_serial(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_serial(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_serial(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_bf16_t const *keys, nk_size_t key_stride,
                                                        nk_bf16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_f16_t const *keys, nk_size_t key_stride,
                                                       nk_f16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_e4m3_t const *keys, nk_size_t key_stride,
                                                        nk_e4m3_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_i8_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_serial(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                     nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                     nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_serial(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                      nk_bf16_t *y, nk_size_t rows, nk_size_t head_count,
                                                      nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                      nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_serial(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                      nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count,
                                                      nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                      nk_stream_t stream);

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_haswell(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_haswell(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_bf16_t const *keys,
                                                       nk_size_t key_stride, nk_bf16_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_bf16_t const *keys, nk_size_t key_stride,
                                                         nk_bf16_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_e4m3_t const *keys,
                                                       nk_size_t key_stride, nk_e4m3_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_haswell(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                     nk_i8_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_haswell(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                      nk_f32_t *y, nk_size_t rows, nk_size_t head_count,
                                                      nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                      nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_haswell(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                       nk_bf16_t *y, nk_size_t rows, nk_size_t head_count,
                                                       nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_haswell(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                       nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count,
                                                       nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_haswell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_haswell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_haswell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_skylake(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_skylake(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_bf16_t const *keys,
                                                       nk_size_t key_stride, nk_bf16_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_bf16_t const *keys, nk_size_t key_stride,
                                                         nk_bf16_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_e4m3_t const *keys,
                                                       nk_size_t key_stride, nk_e4m3_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_skylake(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                      nk_f32_t *y, nk_size_t rows, nk_size_t head_count,
                                                      nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                      nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_skylake(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                       nk_bf16_t *y, nk_size_t rows, nk_size_t head_count,
                                                       nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_skylake(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                       nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count,
                                                       nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_skylake(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_skylake(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_ICELAKE
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_icelake(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_icelake(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_icelake(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                     nk_i8_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_icelake(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_icelake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_icelake(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_genoa(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_genoa(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_bf16_t const *keys,
                                                     nk_size_t key_stride, nk_bf16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_e4m3_t const *keys,
                                                     nk_size_t key_stride, nk_e4m3_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_e4m3_t const *keys, nk_size_t key_stride,
                                                       nk_e4m3_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_genoa(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_genoa(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_SAPPHIREAMX
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_sapphireamx(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_sapphireamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_bf16_t const *keys, nk_size_t key_stride,
                                                             nk_bf16_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_sapphireamx(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_sapphireamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_e4m3_t const *keys, nk_size_t key_stride,
                                                             nk_e4m3_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_sapphireamx(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_sapphireamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_i8_t const *keys, nk_size_t key_stride,
                                                           nk_i8_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_sapphireamx(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_sapphireamx(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_sapphireamx(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_SAPPHIREAMX

/*  Diamond Rapids AMX provides only the E4M3 attention variant: its native FP8 tiles, driven by
 *  @c _tile_dphf8ps, are its differentiator, while its I8/BF16 paths would merely clone the
 *  Sapphire AMX backend. */
#if NUMKONG_TARGET_DIAMONDAMX
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_diamondamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_diamondamx(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_diamondamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_diamondamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_e4m3_t const *keys, nk_size_t key_stride,
                                                            nk_e4m3_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_diamondamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_diamondamx(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_DIAMONDAMX

#if NUMKONG_TARGET_SME
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_sme(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride,
                                                   nk_bf16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_bf16_t const *keys, nk_size_t key_stride,
                                                     nk_bf16_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_bf16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_sme(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride,
                                                   nk_e4m3_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_e4m3_t const *keys, nk_size_t key_stride,
                                                     nk_e4m3_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_e4m3_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_f16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_sme(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                  nk_f16_t const *values, nk_size_t value_stride,
                                                  void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_f16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                    nk_size_t depth, nk_u32_t const *query_offsets,
                                                    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                    nk_size_t keys_after, nk_f16_t const *queries,
                                                    nk_size_t query_stride, void const *key_value_packed,
                                                    nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_sme(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                    nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_nvfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                      nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_sme(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                    nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                      nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys,
                                                        nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys,
                                                        nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys,
                                                        nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys,
                                                        nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_size_t token_count, nk_size_t segment_count,
                                                      nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_sme(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                         nk_size_t *depth, nk_size_t *segments,
                                                         nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                         nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                 nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                 nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                 nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                 nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *append_counts, nk_size_t segment_count,
                                                   nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                   nk_size_t depth, nk_u32_t const *query_offsets,
                                                   nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                   nk_size_t keys_after, nk_i8_t const *queries, nk_size_t query_stride,
                                                   void const *key_value_packed, nk_f32_t *output,
                                                   nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_sme(nk_size_t head_count,
                                                                         nk_size_t key_value_head_count,
                                                                         nk_size_t depth, nk_size_t query_token_count,
                                                                         nk_size_t keys_before, nk_size_t keys_after,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                             nk_size_t depth, nk_size_t query_token_count,
                                                             nk_size_t keys_before, nk_size_t keys_after,
                                                             nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_SME

#if NUMKONG_TARGET_NEON
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_neon(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_f16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_neon(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_f16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_neon(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_neon(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                    nk_size_t depth, nk_u32_t const *query_offsets,
                                                    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                    nk_size_t keys_after, nk_i8_t const *queries,
                                                    nk_size_t query_stride, void const *key_value_packed,
                                                    nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_neon(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_neon(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_neon(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_neon(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_neon(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONBFDOT
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_neonbfdot(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_bf16_t const *keys, nk_size_t key_stride,
                                                           nk_bf16_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_neonbfdot(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp4_cref_t const *keys, nk_size_t key_stride, nk_mxfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp4_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_neonbfdot(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_neonbfdot(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONBFDOT

#if NUMKONG_TARGET_NEONFHM
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_neonfhm(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_e4m3_t const *keys,
                                                       nk_size_t key_stride, nk_e4m3_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_f16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_neonfhm(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_f16_t const *keys,
                                                      nk_size_t key_stride, nk_f16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_f16_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_f16_t const *keys, nk_size_t key_stride,
                                                        nk_f16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_neonfhm(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                        nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_nvfp4_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                          nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_neonfhm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_neonfhm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_neonfhm(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_NEONSDOT
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_neonsdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_neonsdot(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_neonsdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_i8_t const *keys,
                                                      nk_size_t key_stride, nk_i8_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_neonsdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_i8_t const *keys, nk_size_t key_stride,
                                                        nk_i8_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_neonsdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_neonsdot(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_RVV
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_rvv(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_rvv(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_size_t token_count, nk_size_t segment_count,
                                                      nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_rvv(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                         nk_size_t *depth, nk_size_t *segments,
                                                         nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                         nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride,
                                                   nk_bf16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_bf16_t const *keys, nk_size_t key_stride,
                                                     nk_bf16_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride,
                                                   nk_e4m3_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_e4m3_t const *keys, nk_size_t key_stride,
                                                     nk_e4m3_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                 nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                 nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                 nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                 nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_rvv(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *append_counts, nk_size_t segment_count,
                                                   nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_bf16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_e4m3_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                   nk_size_t depth, nk_u32_t const *query_offsets,
                                                   nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                   nk_size_t keys_after, nk_i8_t const *queries, nk_size_t query_stride,
                                                   void const *key_value_packed, nk_f32_t *output,
                                                   nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_rvv(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_rvv(nk_size_t head_count,
                                                                         nk_size_t key_value_head_count,
                                                                         nk_size_t depth, nk_size_t query_token_count,
                                                                         nk_size_t keys_before, nk_size_t keys_after,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_rvv(nk_size_t head_count, nk_size_t key_value_head_count,
                                                             nk_size_t depth, nk_size_t query_token_count,
                                                             nk_size_t keys_before, nk_size_t keys_after,
                                                             nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_V128RELAXED
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_v128relaxed(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_v128relaxed(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_v128relaxed(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_v128relaxed(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_bf16_t const *keys, nk_size_t key_stride,
                                                             nk_bf16_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_v128relaxed(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_e4m3_t const *keys, nk_size_t key_stride,
                                                             nk_e4m3_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_v128relaxed(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_i8_t const *keys, nk_size_t key_stride,
                                                           nk_i8_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_v128relaxed(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_v128relaxed(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_v128relaxed(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_V128RELAXED

/*  GPU kernels take their CPU counterparts' arguments and return without waiting on the device.
 *  No entry reads an array on the host, so the key offsets and lengths must be device or managed
 *  memory, like every other pointer.
 *
 *  CUDA on every NVIDIA device: 32 lanes per query row, two sweeps over its keys as the serial
 *  backend makes, and the pack routine every GPU capability shares. */
#if NUMKONG_TARGET_CUDA
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_cuda(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
/** @copydoc nk_attention_append_f16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_f16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_cuda(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_cuda(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_cuda(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                    nk_size_t depth, nk_u32_t const *query_offsets,
                                                    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                    nk_size_t keys_after, nk_i8_t const *queries,
                                                    nk_size_t query_stride, void const *key_value_packed,
                                                    nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_cuda(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_cuda(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_cuda(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_cuda(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_cuda(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp4_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_cuda(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_cuda(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_cuda(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_cuda(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_cuda(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_cuda(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_cuda(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_cuda(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_cuda(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_cuda(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_cuda(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_cuda(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_cuda(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_cuda(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_cuda(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_CUDA

/*  NVIDIA backends from Ampere on: FlashAttention-2 on warp-level `mma.sync` up to depth 256, the
 *  CUDA baseline past it. */
#if NUMKONG_TARGET_AMPERE
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_ampere(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_f16_t const *keys,
                                                     nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_f16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_f16_t const *keys, nk_size_t key_stride,
                                                       nk_f16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_ampere(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_bf16_t const *keys,
                                                      nk_size_t key_stride, nk_bf16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_bf16_t const *keys, nk_size_t key_stride,
                                                        nk_bf16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_ampere(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_e4m3_t const *keys,
                                                      nk_size_t key_stride, nk_e4m3_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_e4m3_t const *keys, nk_size_t key_stride,
                                                        nk_e4m3_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_ampere(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                    nk_i8_t const *values, nk_size_t value_stride,
                                                    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_ampere(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_ampere(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_ampere(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_ampere(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_ampere(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                       nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_ampere(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_ampere(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_ampere(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_AMPERE

/*  NVIDIA Hopper backends, compute capability 9.0, through warpgroup @c wgmma over shared-memory
 *  descriptors. */
#if NUMKONG_TARGET_HOPPER
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_hopper(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_bf16_t const *keys,
                                                      nk_size_t key_stride, nk_bf16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_bf16_t const *keys, nk_size_t key_stride,
                                                        nk_bf16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_hopper(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_hopper(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_hopper(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_e4m3_t const *keys,
                                                      nk_size_t key_stride, nk_e4m3_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_e4m3_t const *keys, nk_size_t key_stride,
                                                        nk_e4m3_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_hopper(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_hopper(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                    nk_i8_t const *values, nk_size_t value_stride,
                                                    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_hopper(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_hopper(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_hopper(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_hopper(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_hopper(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_hopper(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                       nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_hopper(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_hopper(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_hopper(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_HOPPER

/*  NVIDIA datacenter Blackwell backends, the compute capability 10.x family, through single-thread
 *  @c tcgen05 MMAs into tensor memory. */
#if NUMKONG_TARGET_BLACKWELL
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_blackwell(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_f16_t const *keys,
                                                        nk_size_t key_stride, nk_f16_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_f16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_f16_t const *keys, nk_size_t key_stride,
                                                          nk_f16_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_blackwell(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_blackwell(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_bf16_t const *keys, nk_size_t key_stride,
                                                           nk_bf16_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_blackwell(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_i8_t const *keys,
                                                       nk_size_t key_stride, nk_i8_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_i8_t const *keys, nk_size_t key_stride,
                                                         nk_i8_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_blackwell(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_blackwell(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_e4m3_t const *keys, nk_size_t key_stride,
                                                           nk_e4m3_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_blackwell(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_blackwell(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_blackwell(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_blackwell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_blackwell(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_blackwell(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_nvfp4_cref_t const *keys, nk_size_t key_stride, nk_nvfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_blackwell(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                            nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_blackwell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_blackwell(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_BLACKWELL

/*  NVIDIA backends for the compute capability 12.x family, with E4M3 and NVFP4 on the tensor cores
 *  natively. BF16 and I8 there use the Ampere kernels, which already run at the native rate. */
#if NUMKONG_TARGET_BLACKWELLRTX
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_blackwellrtx(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_blackwellrtx(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_blackwellrtx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_blackwellrtx(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_e4m3_t const *keys, nk_size_t key_stride,
                                                              nk_e4m3_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_blackwellrtx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_blackwellrtx(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_blackwellrtx(nk_size_t key_value_head_count, nk_size_t depth,
                                                                  nk_size_t token_count, nk_size_t segment_count,
                                                                  nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_blackwellrtx(void const *key_value_packed,
                                                                     nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                     nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                     nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_blackwellrtx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_nvfp4_cref_t const *keys, nk_size_t key_stride, nk_nvfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_blackwellrtx(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_u32_t const *append_counts, nk_size_t segment_count,
                                                               nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                               nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                               void *key_value_packed, nk_size_t tasks_begin,
                                                               nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_blackwellrtx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_blackwellrtx(nk_size_t head_count,
                                                                         nk_size_t key_value_head_count,
                                                                         nk_size_t depth, nk_size_t query_token_count,
                                                                         nk_size_t keys_before, nk_size_t keys_after,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_BLACKWELLRTX

/*  NVIDIA Blackwell Ultra backends, the compute capability 10.3 parts: the Blackwell kernels with
 *  each row's maximum found by @c tcgen05.ld.red as it loads the scores. */
#if NUMKONG_TARGET_BLACKWELLULTRA
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_blackwellultra(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_blackwellultra(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_u32_t const *append_counts, nk_size_t segment_count,
                                                                nk_bf16_t const *keys, nk_size_t key_stride,
                                                                nk_bf16_t const *values, nk_size_t value_stride,
                                                                void *key_value_packed, nk_size_t tasks_begin,
                                                                nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                  nk_size_t token_count, nk_size_t segment_count,
                                                                  nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_blackwellultra(void const *key_value_packed,
                                                                     nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                     nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                     nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_blackwellultra(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_f16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_u32_t const *append_counts, nk_size_t segment_count,
                                                               nk_f16_t const *keys, nk_size_t key_stride,
                                                               nk_f16_t const *values, nk_size_t value_stride,
                                                               void *key_value_packed, nk_size_t tasks_begin,
                                                               nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_blackwellultra(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_blackwellultra(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_u32_t const *append_counts, nk_size_t segment_count,
                                                                nk_e4m3_t const *keys, nk_size_t key_stride,
                                                                nk_e4m3_t const *values, nk_size_t value_stride,
                                                                void *key_value_packed, nk_size_t tasks_begin,
                                                                nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_blackwellultra(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_blackwellultra(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_i8_t const *keys, nk_size_t key_stride,
                                                              nk_i8_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_blackwellultra(nk_size_t head_count,
                                                                         nk_size_t key_value_head_count,
                                                                         nk_size_t depth, nk_size_t query_token_count,
                                                                         nk_size_t keys_before, nk_size_t keys_after,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_blackwellultra(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t token_count, nk_size_t segment_count,
                                                                    nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_blackwellultra(
    void const *key_value_packed, nk_size_t *key_value_head_count, nk_size_t *depth, nk_size_t *segments,
    nk_u32_t const **key_offsets, nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_blackwellultra(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_nvfp4_cref_t const *keys, nk_size_t key_stride, nk_nvfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_blackwellultra(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_u32_t const *append_counts, nk_size_t segment_count,
                                                                 nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                                 nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                                 void *key_value_packed, nk_size_t tasks_begin,
                                                                 nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_blackwellultra(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_BLACKWELLULTRA

/*  ROCm on every AMD device: the CUDA baseline's source, compiled by HIP. */
#if NUMKONG_TARGET_ROCM
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_rocm(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_rocm(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
/** @copydoc nk_attention_append_f16_best */
NUMKONG_API nk_status_t nk_attention_append_f16_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_f16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_rocm(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_rocm(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                    nk_size_t depth, nk_u32_t const *query_offsets,
                                                    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                    nk_size_t keys_after, nk_i8_t const *queries,
                                                    nk_size_t query_stride, void const *key_value_packed,
                                                    nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_rocm(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_rocm(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_rocm(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_rocm(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_rocm(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp4_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_rocm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_rocm(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_rocm(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_rocm(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_rocm(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_rocm(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_rocm(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_rocm(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_rocm(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_rocm(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
/** @copydoc nk_attention_pack_size_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_rocm(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_rocm(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_rocm(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_rocm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_rocm(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_ROCM

/*  AMD Instinct MI300 backends, gfx942, through its matrix cores. */
#if NUMKONG_TARGET_CDNA3
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_cdna3(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_bf16_t const *keys,
                                                     nk_size_t key_stride, nk_bf16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_cdna3(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_cdna3(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_cdna3(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                   nk_i8_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_cdna3(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_i8_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_cdna3(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_cdna3(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_cdna3(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_cdna3(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_cdna3(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_cdna3(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_cdna3(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_CDNA3

/*  AMD Instinct MI350 backends, gfx950, through its matrix cores. */
#if NUMKONG_TARGET_CDNA4
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_cdna4(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_bf16_t const *keys,
                                                     nk_size_t key_stride, nk_bf16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_cdna4(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_cdna4(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_cdna4(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_e4m3_t const *keys,
                                                     nk_size_t key_stride, nk_e4m3_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_e4m3_t const *keys, nk_size_t key_stride,
                                                       nk_e4m3_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_cdna4(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_cdna4(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                   nk_i8_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_cdna4(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_i8_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_cdna4(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_cdna4(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_cdna4(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_cdna4(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_cdna4(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_cdna4(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_cdna4(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_cdna4(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_CDNA4

/*  AMD Instinct MI400 backends, through its matrix cores. */
#if NUMKONG_TARGET_CDNA5
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_cdna5(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_bf16_t const *keys,
                                                     nk_size_t key_stride, nk_bf16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_bf16_best */
NUMKONG_API nk_status_t nk_attention_append_bf16_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_cdna5(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_cdna5(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_cdna5(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_e4m3_t const *keys,
                                                     nk_size_t key_stride, nk_e4m3_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_e4m3_best */
NUMKONG_API nk_status_t nk_attention_append_e4m3_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_e4m3_t const *keys, nk_size_t key_stride,
                                                       nk_e4m3_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_cdna5(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_cdna5(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                   nk_i8_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
/** @copydoc nk_attention_append_i8_best */
NUMKONG_API nk_status_t nk_attention_append_i8_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_cdna5(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_i8_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_cdna5(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_cdna5(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_cdna5(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_cdna5(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_cdna5(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_append_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_append_nvfp4_cdna5(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_cdna5(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_cdna5(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_CDNA5

/*  Metal baseline on every Apple GPU: a simdgroup per query row, four sharing each row of a decode
 *  segment, the serial two sweeps past depth 256, and the pack routine every Apple GPU shares. */
#if NUMKONG_TARGET_METAL
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_metal(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_bf16_t const *keys,
                                                     nk_size_t key_stride, nk_bf16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_metal(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                    nk_f16_t const *values, nk_size_t value_stride,
                                                    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_f16_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_f16_t const *keys, nk_size_t key_stride,
                                                      nk_f16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_metal(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_e4m3_t const *keys,
                                                     nk_size_t key_stride, nk_e4m3_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_e4m3_t const *keys, nk_size_t key_stride,
                                                       nk_e4m3_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_metal(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                   nk_i8_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_i8_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_metal(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_nvfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_metal(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                      nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp4_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                        nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_metal(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_metal(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_metal(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_f32_metal(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_bf16_metal(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                     nk_bf16_t *y, nk_size_t rows, nk_size_t head_count,
                                                     nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                     nk_stream_t stream);
/** @copydoc nk_attention_rope_f32_best */
NUMKONG_API nk_status_t nk_attention_rope_e4m3_metal(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                     nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count,
                                                     nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                     nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_metal(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_metal(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
                                                                      nk_size_t keys_before, nk_size_t keys_after,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_metal(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_METAL

/*  Apple family 9 GPUs: Q · K and P · V of 32-row tiles on SIMD-group matrices, operands staged in
 *  @c half or @c bfloat, and the Metal baseline's decode path. */
#if NUMKONG_TARGET_APPLE9
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_apple9(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_bf16_t const *keys,
                                                      nk_size_t key_stride, nk_bf16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_bf16_t const *keys, nk_size_t key_stride,
                                                        nk_bf16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_apple9(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_f16_t const *keys,
                                                     nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_f16_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_f16_t const *keys, nk_size_t key_stride,
                                                       nk_f16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_apple9(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_e4m3_t const *keys,
                                                      nk_size_t key_stride, nk_e4m3_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_e4m3_t const *keys, nk_size_t key_stride,
                                                        nk_e4m3_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_apple9(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                       nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_nvfp4_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_apple9(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                       nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp4_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_apple9(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_apple9(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_apple9(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_apple9(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_apple9(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_apple9(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_apple9(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_apple9(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_apple9(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_apple9(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_apple9(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_apple9(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_apple9(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_apple9(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_apple9(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_apple9(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_apple9(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_apple9(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_apple9(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_APPLE9

/*  Apple family 10 GPUs: Q · K and P · V of 32-row tiles on the tensor operations of the Neural
 *  Accelerators, I8 summed exactly in integers, and the Metal baseline's decode path. */
#if NUMKONG_TARGET_APPLE10
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_bf16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_apple10(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_bf16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_bf16_t const *keys,
                                                       nk_size_t key_stride, nk_bf16_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_bf16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_bf16_t const *keys, nk_size_t key_stride,
                                                         nk_bf16_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_bf16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_f16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_f16_apple10(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_f16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_f16_t const *keys,
                                                      nk_size_t key_stride, nk_f16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_f16_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_f16_t const *keys, nk_size_t key_stride,
                                                        nk_f16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_f16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_apple10(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_e4m3_best */
NUMKONG_API nk_status_t nk_attention_pack_e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_e4m3_t const *keys,
                                                       nk_size_t key_stride, nk_e4m3_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_e4m3_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_size_i8_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_i8_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_i8_apple10(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_i8_best */
NUMKONG_API nk_status_t nk_attention_pack_i8_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                     nk_i8_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_i8_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_i8_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_apple10(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_nvfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                        nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_nvfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                          nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_nvfp4_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp4_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_apple10(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                        nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp4_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp4_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e2m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp6e3m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e4m3_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_pack_size_bf16_best */
NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                                 nk_size_t token_count, nk_size_t segment_count,
                                                                 nk_workspace_t *workspace);
/** @copydoc nk_attention_packed_shape_mxfp8e5m2_best */
NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_apple10(void const *key_value_packed,
                                                                    nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                    nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                    nk_u32_t const **key_lengths, nk_stream_t stream);
/** @copydoc nk_attention_pack_nvfp4_best */
NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_apple10(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream);
NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_apple10(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_u32_t const *append_counts, nk_size_t segment_count,
                                                              nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                              nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                              void *key_value_packed, nk_size_t tasks_begin,
                                                              nk_size_t tasks_end, nk_stream_t stream);
/** @copydoc nk_attention_packed_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_apple10(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_apple10(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_apple10(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_apple10(nk_size_t head_count,
                                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                                        nk_size_t query_token_count,
                                                                        nk_size_t keys_before, nk_size_t keys_after,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_attention_packed_gradients_workspace_bf16_best */
NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_apple10(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_APPLE10

/** Returns the output dtype for attention: accumulator-precision F32 for all inputs. */
NUMKONG_INLINE nk_dtype_t nk_attention_output_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_bf16_k: return nk_f32_k;
    case nk_f16_k: return nk_f32_k;
    case nk_e4m3_k: return nk_f32_k;
    case nk_i8_k: return nk_f32_k; // quantized-weight softmax, F32 outputs
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the error bound of attention scores over their @p depth products after block and tensor
 *  scales, per @c nk_accumulation_error_bound of F32: a plain sum of rounded products relative to
 *  Σ|qᵢ · kᵢ|, and the softmax scale's rounding relative to the score. */
NUMKONG_INLINE nk_error_bound_t nk_attention_score_error_bound(nk_dtype_t dtype, nk_size_t depth) {
    nk_unused_(dtype);
    nk_f64_t const unit = nk_accumulation_error_bound(nk_f32_k);
    nk_error_bound_t const bound = {unit, nk_error_gamma_(depth + 1.0, unit), 0};
    return bound;
}

/** Returns the error of each softmax weight as the weighted values read it: every kernel rounds
 *  the weights once to the type its score multiply ran in, F16 for F16, E4M3 and NVFP4 inputs
 *  and BF16 for BF16 and MX inputs, so each errs by 2⁻¹¹ or 2⁻⁸ relative, and F16 weights under
 *  2⁻¹⁴ by 2⁻²⁵ absolute. A mean of values then moves by at most twice the sum of both terms
 *  over its keys, times max|value|. Tiers whose scores run on FP8 units, as Diamond Rapids AMX
 *  and Blackwell RTX, round to E4M3 and state that coarser rounding in their tests; I8 weights
 *  keep their own quantization. */
NUMKONG_INLINE nk_error_bound_t nk_attention_weights_error_bound(nk_dtype_t dtype) {
    nk_error_bound_t const f16 = {nk_rounding_error_bound(nk_f16_k), 0,
                                  nk_rounding_error_bound(nk_f16_k) * NUMKONG_F16_SMALLEST_NORMAL},
                           bf16 = {nk_rounding_error_bound(nk_bf16_k), 0,
                                   nk_rounding_error_bound(nk_bf16_k) * NUMKONG_BF16_SMALLEST_NORMAL},
                           none = {0, 0, 0};
    switch (dtype) {
    case nk_f16_k: return f16;
    case nk_e4m3_k: return f16;
    case nk_nvfp4_k: return f16;
    case nk_bf16_k: return bf16;
    case nk_mxfp4_k: return bf16;
    case nk_mxfp6e2m3_k: return bf16;
    case nk_mxfp6e3m2_k: return bf16;
    case nk_mxfp8e4m3_k: return bf16;
    case nk_mxfp8e5m2_k: return bf16;
    default: return none;
    }
}

/** Returns the error bound of RoPE outputs before they round into their type, in F32, which every
 *  input type rotates in: the descale and the product round each of the two products an output
 *  sums, and the sum rounds once. */
NUMKONG_INLINE nk_error_bound_t nk_attention_rope_error_bound(nk_dtype_t dtype) {
    nk_unused_(dtype);
    nk_f64_t const unit = nk_accumulation_error_bound(nk_f32_k);
    nk_error_bound_t const bound = {unit, 2 * unit, 0};
    return bound;
}

/**
 *  @brief Finds the attention kernel of @p kind for @p dtype, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] dtype The input type the kernel reads.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k
 *  - @c nk_missing_library_k Header-only.
 */
NUMKONG_API nk_status_t nk_attention_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                                 nk_kernel_punned_t *kernel, nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/attention/serial.h"           // `nk_attention_pack_size_bf16_serial`
#include "numkong/attention/haswell.h"          // `nk_attention_pack_size_bf16_haswell`
#include "numkong/attention/skylake.h"          // `nk_attention_pack_size_bf16_skylake`
#include "numkong/attention/icelake.h"          // `nk_attention_pack_size_i8_icelake`
#include "numkong/attention/genoa.h"            // `nk_attention_pack_size_bf16_genoa`
#include "numkong/attention/sapphireamx.h"      // `nk_attention_pack_size_bf16_sapphireamx`
#include "numkong/attention/diamondamx.h"       // `nk_attention_pack_size_e4m3_diamondamx`
#include "numkong/attention/sme.h"              // `nk_attention_pack_size_bf16_sme`
#include "numkong/attention/neon.h"             // `nk_attention_pack_size_bf16_neon`
#include "numkong/attention/neonbfdot.h"        // `nk_attention_pack_size_bf16_neonbfdot`
#include "numkong/attention/neonfhm.h"          // `nk_attention_pack_size_f16_neonfhm`
#include "numkong/attention/neonsdot.h"         // `nk_attention_pack_size_i8_neonsdot`
#include "numkong/attention/rvv.h"              // `nk_attention_pack_size_bf16_rvv`
#include "numkong/attention/v128.h"             // `nk_attention_load_bf16x4_v128_`
#include "numkong/attention/v128relaxed.h"      // `nk_attention_pack_size_bf16_v128relaxed`
#include "numkong/attention/cuda.cuh"           // `nk_define_attention_baseline_entries_simt_`
#include "numkong/attention/rocm.cuh"           // `nk_define_attention_baseline_entries_simt_`
#include "numkong/attention/ampere.cuh"         // `nk_define_attention_packed_entries_simt_`
#include "numkong/attention/hopper.cuh"         // `nk_define_attention_packed_entries_simt_`
#include "numkong/attention/blackwell.cuh"      // `nk_attention_pack_size_i8_blackwell`
#include "numkong/attention/blackwellrtx.cuh"   // `nk_define_attention_packed_entries_simt_`
#include "numkong/attention/blackwellultra.cuh" // `nk_attention_pack_size_i8_blackwellultra`
#include "numkong/attention/cdna3.cuh"          // `nk_define_attention_packed_entries_simt_`
#include "numkong/attention/cdna4.cuh"          // `nk_define_attention_packed_entries_simt_`
#include "numkong/attention/cdna5.cuh"          // `nk_define_attention_packed_entries_simt_`
#include "numkong/attention/metal.h"            // `nk_attention_pack_size_bf16_metal`
#include "numkong/attention/apple9.h"           // `nk_attention_pack_size_bf16_apple9`
#include "numkong/attention/apple10.h"          // `nk_attention_pack_size_bf16_apple10`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_best(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_best(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_best(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                            nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_best(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_best(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_best(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_capability_t capabilities,
                                                             nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_size_t bytes = 0;
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(token_count), nk_unused_(segment_count),
        nk_unused_(capabilities), nk_unused_(workspace);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_missing_library_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_best(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_packed), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(segments),
        nk_unused_(key_offsets), nk_unused_(key_lengths), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys,
                                                         nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
                                                         nk_size_t value_stride, void *key_value_packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(key_offsets), nk_unused_(key_lengths),
        nk_unused_(segment_count), nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values),
        nk_unused_(value_stride), nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(tasks_begin), nk_unused_(tasks_end),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_offsets),
        nk_unused_(query_token_count), nk_unused_(scale), nk_unused_(keys_before), nk_unused_(keys_after),
        nk_unused_(queries), nk_unused_(query_stride), nk_unused_(key_value_packed), nk_unused_(output),
        nk_unused_(output_gradient), nk_unused_(output_stride), nk_unused_(log_sum_exp), nk_unused_(query_gradient),
        nk_unused_(query_gradient_stride), nk_unused_(key_gradient), nk_unused_(value_gradient),
        nk_unused_(key_value_gradient_stride), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(workspace),
        nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_rope_f32_best(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_capability_t capabilities,
                                                   nk_stream_t stream) {
    nk_unused_(x), nk_unused_(cos), nk_unused_(sin), nk_unused_(y), nk_unused_(rows), nk_unused_(head_count),
        nk_unused_(depth), nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_rope_bf16_best(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(cos), nk_unused_(sin), nk_unused_(y), nk_unused_(rows), nk_unused_(head_count),
        nk_unused_(depth), nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_rope_e4m3_best(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(x), nk_unused_(cos), nk_unused_(sin), nk_unused_(y), nk_unused_(rows), nk_unused_(head_count),
        nk_unused_(depth), nk_unused_(x_stride), nk_unused_(y_stride), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_capability_t capabilities,
                                                               nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_capability_t capabilities,
                                                                nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_best(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace,
                                                                 nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_best(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_best(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_capability_t capabilities,
    nk_stream_t stream) {
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(capabilities), nk_unused_(workspace),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_f16_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_capability_t capabilities,
                                                       nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_best(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_capability_t capabilities,
                                                           nk_stream_t stream) {
    nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(append_counts), nk_unused_(segment_count),
        nk_unused_(keys), nk_unused_(key_stride), nk_unused_(values), nk_unused_(value_stride),
        nk_unused_(key_value_packed), nk_unused_(tasks_begin), nk_unused_(tasks_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_attention_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                                 nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif // NUMKONG_ATTENTION_H
