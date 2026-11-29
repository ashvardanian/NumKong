/**
 *  @file include/numkong/attention/apple9.metal
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Tiled ragged attention on the SIMD-group matrices of Apple family 9 GPUs.
 *
 *  @sa include/numkong/attention/apple9.h, which embeds this source after <tt>metal.metal</tt>
 *
 *  Each of four simdgroups owns eight rows of a 32-row tile: Q · K multiplies them into eight 8 × 8
 *  score blocks per 64-key panel, and P · V four 8 × 8 blocks per 32 channels of the values, on
 *  operands staged in @c half, or @c bfloat for BF16 and MX, with @c float accumulators. The BF16
 *  gradients split their 32-row tiles alike, each simdgroup summing its rows of a 128-column
 *  gradient slice in sixteen 8 × 8 blocks.
 */

/** The Q · K sums of a tile against a panel: each of four simdgroups holds its eight rows' eight 8
 *  × 8 score blocks. */
struct nk_attention_qk_apple9_t {
    simdgroup_matrix<float, 8, 8> sums[8];
};

using nk_attention_qk_f16_apple9_t = nk_attention_qk_apple9_t;
using nk_attention_qk_bf16_apple9_t = nk_attention_qk_apple9_t;

/*  The Q · K steps of tiles staged in each stage type: zeroing the sums, multiplying a 32-channel
 *  slab into them, and storing them to the panel's scores. */

inline nk_attention_qk_apple9_t nk_attention_qk_begin_f16_apple9_() {
    nk_attention_qk_apple9_t qk;
    for (uint column = 0; column < 8; ++column) qk.sums[column] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    return qk;
}

inline void nk_attention_qk_step_f16_apple9_(thread nk_attention_qk_apple9_t &qk, threadgroup half *left,
                                             threadgroup half *right, uint warp) {
    for (uint depth = 0; depth < 32; depth += 8) {
        simdgroup_matrix<half, 8, 8> query;
        simdgroup_load(query, left + warp * 8 * 32 + depth, 32);
        for (uint column = 0; column < 8; ++column) {
            simdgroup_matrix<half, 8, 8> key;
            simdgroup_load(key, right + column * 8 * 32 + depth, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(qk.sums[column], query, key, qk.sums[column]);
        }
    }
}

inline void nk_attention_qk_end_f16_apple9_(thread nk_attention_qk_apple9_t &qk, threadgroup float *scores, uint warp) {
    for (uint column = 0; column < 8; ++column)
        simdgroup_store(qk.sums[column], scores + warp * 8 * 64 + column * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V of the staged weights against a panel of values staged in @c half, 32 channels, into
 *  @p scores: each simdgroup's eight rows in four 8 × 8 blocks. */
inline void nk_attention_pv_f16_apple9_(threadgroup half *left, threadgroup half *right, threadgroup float *scores,
                                        uint warp) {
    for (uint column = 0; column < 4; ++column) {
        simdgroup_matrix<float, 8, 8> sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint key = 0; key < 64; key += 8) {
            simdgroup_matrix<half, 8, 8> weights, values;
            simdgroup_load(weights, left + warp * 8 * 64 + key, 64);
            simdgroup_load(values, right + key * 32 + column * 8, 32);
            simdgroup_multiply_accumulate(sum, weights, values, sum);
        }
        simdgroup_store(sum, scores + warp * 8 * 32 + column * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline nk_attention_qk_apple9_t nk_attention_qk_begin_bf16_apple9_() {
    nk_attention_qk_apple9_t qk;
    for (uint column = 0; column < 8; ++column) qk.sums[column] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    return qk;
}

inline void nk_attention_qk_step_bf16_apple9_(thread nk_attention_qk_apple9_t &qk, threadgroup bfloat *left,
                                              threadgroup bfloat *right, uint warp) {
    for (uint depth = 0; depth < 32; depth += 8) {
        simdgroup_matrix<bfloat, 8, 8> query;
        simdgroup_load(query, left + warp * 8 * 32 + depth, 32);
        for (uint column = 0; column < 8; ++column) {
            simdgroup_matrix<bfloat, 8, 8> key;
            simdgroup_load(key, right + column * 8 * 32 + depth, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(qk.sums[column], query, key, qk.sums[column]);
        }
    }
}

inline void nk_attention_qk_end_bf16_apple9_(thread nk_attention_qk_apple9_t &qk, threadgroup float *scores,
                                             uint warp) {
    for (uint column = 0; column < 8; ++column)
        simdgroup_store(qk.sums[column], scores + warp * 8 * 64 + column * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** P · V of the staged weights against a panel of values staged in @c bfloat, 32 channels, into
 *  @p scores: each simdgroup's eight rows in four 8 × 8 blocks. */
inline void nk_attention_pv_bf16_apple9_(threadgroup bfloat *left, threadgroup bfloat *right, threadgroup float *scores,
                                         uint warp) {
    for (uint column = 0; column < 4; ++column) {
        simdgroup_matrix<float, 8, 8> sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint key = 0; key < 64; key += 8) {
            simdgroup_matrix<bfloat, 8, 8> weights, values;
            simdgroup_load(weights, left + warp * 8 * 64 + key, 64);
            simdgroup_load(values, right + key * 32 + column * 8, 32);
            simdgroup_multiply_accumulate(sum, weights, values, sum);
        }
        simdgroup_store(sum, scores + warp * 8 * 32 + column * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/*  Each plane's P · V of a panel's values 32 channels from @p depth_first, staged as the plane
 *  stages them. Tiles here never read their rows in place, so their outputs never skip the stage,
 *  and each output slot lies where @c nk_attention_cell_metal_ lays it out. */

inline void nk_attention_values_bf16_apple9_(thread nk_attention_work_metal_t const &work,
                                             constant nk_attention_arguments_metal_t &a, uint key_first,
                                             uint depth_first, threadgroup bfloat *left, threadgroup bfloat *right,
                                             threadgroup float *scores, uint thread_index, uint warp) {
    nk_attention_stage_v_bf16_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_attention_pv_bf16_apple9_(left, right, scores, warp);
}

inline bool nk_attention_outputs_bf16_apple9_(thread float *, thread nk_attention_work_metal_t const &,
                                              constant nk_attention_arguments_metal_t &, uint, threadgroup bfloat *,
                                              threadgroup float const *) {
    return false;
}

inline bool nk_attention_cell_bf16_apple9_(constant nk_attention_arguments_metal_t &, uint slot, uint thread_index,
                                           thread uint &row, thread uint &channel) {
    return nk_attention_cell_metal_(slot, thread_index, row, channel);
}

inline void nk_attention_values_f16_apple9_(thread nk_attention_work_metal_t const &work,
                                            constant nk_attention_arguments_metal_t &a, uint key_first,
                                            uint depth_first, threadgroup half *left, threadgroup half *right,
                                            threadgroup float *scores, uint thread_index, uint warp) {
    nk_attention_stage_v_f16_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_attention_pv_f16_apple9_(left, right, scores, warp);
}

inline bool nk_attention_outputs_f16_apple9_(thread float *, thread nk_attention_work_metal_t const &,
                                             constant nk_attention_arguments_metal_t &, uint, threadgroup half *,
                                             threadgroup float const *) {
    return false;
}

inline bool nk_attention_cell_f16_apple9_(constant nk_attention_arguments_metal_t &, uint slot, uint thread_index,
                                          thread uint &row, thread uint &channel) {
    return nk_attention_cell_metal_(slot, thread_index, row, channel);
}

inline void nk_attention_values_e4m3_apple9_(thread nk_attention_work_metal_t const &work,
                                             constant nk_attention_arguments_metal_t &a, uint key_first,
                                             uint depth_first, threadgroup half *left, threadgroup half *right,
                                             threadgroup float *scores, uint thread_index, uint warp) {
    nk_attention_stage_v_e4m3_metal_(work, a, key_first, depth_first, right, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nk_attention_pv_f16_apple9_(left, right, scores, warp);
}

inline bool nk_attention_outputs_e4m3_apple9_(thread float *, thread nk_attention_work_metal_t const &,
                                              constant nk_attention_arguments_metal_t &, uint, threadgroup half *,
                                              threadgroup float const *) {
    return false;
}

inline bool nk_attention_cell_e4m3_apple9_(constant nk_attention_arguments_metal_t &, uint slot, uint thread_index,
                                           thread uint &row, thread uint &channel) {
    return nk_attention_cell_metal_(slot, thread_index, row, channel);
}

nk_define_attention_packed_metal_(bf16, apple9, bf16, plain, f32, bf16, 2, nk_attention_scores_bf16_apple9_)
nk_define_attention_packed_metal_(f16, apple9, f16, plain, f32, f16, 2, nk_attention_scores_f16_apple9_)
nk_define_attention_packed_metal_(e4m3, apple9, f16, plain, f32, e4m3, 1, nk_attention_scores_e4m3_apple9_)
nk_define_attention_packed_metal_(nvfp4, apple9, f16, ue4m3, f32, f16, 2, nk_attention_scores_nvfp4_apple9_)
nk_define_attention_packed_metal_(mxfp4, apple9, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp4_apple9_)
nk_define_attention_packed_metal_(mxfp6e2m3, apple9, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp6e2m3_apple9_)
nk_define_attention_packed_metal_(mxfp6e3m2, apple9, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp6e3m2_apple9_)
nk_define_attention_packed_metal_(mxfp8e4m3, apple9, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp8e4m3_apple9_)
nk_define_attention_packed_metal_(mxfp8e5m2, apple9, bf16, ue8m0, f32, bf16, 2, nk_attention_scores_mxfp8e5m2_apple9_)

/** A simdgroup's eight rows by 128 gradient columns, each of four simdgroups owning eight of a
 *  tile's 32 rows. */
struct nk_attention_backward_gradient_apple9_t {
    simdgroup_matrix<float, 8, 8> blocks[16];
};

inline void nk_attention_backward_zero_apple9_(thread nk_attention_backward_gradient_apple9_t &gradient) {
    for (uint column = 0; column < 16; ++column) gradient.blocks[column] = make_filled_simdgroup_matrix<float, 8, 8>(0);
}

/** S = Q · Kᵀ and dP = dO · Vᵀ of the 32 folded rows from @p first against the 32
 *  keys from @p key_first, staged 32 channels at a time into @p stage, into @p scores
 *  and @p weight_gradients. */
inline void nk_attention_backward_scores_apple9_(device uchar const *queries, device uchar const *output_gradient,
                                                 thread nk_attention_work_metal_t const &work,
                                                 constant nk_attention_arguments_metal_t &a, ulong key_value_head,
                                                 ulong first, ulong key_first, threadgroup bfloat *stage,
                                                 threadgroup float *scores, threadgroup float *weight_gradients,
                                                 uint thread_index, uint warp) {
    simdgroup_matrix<float, 8, 8> score_sums[4], gradient_sums[4];
    for (uint column = 0; column < 4; ++column)
        score_sums[column] = make_filled_simdgroup_matrix<float, 8, 8>(0),
        gradient_sums[column] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (ulong depth_first = 0; depth_first < a.depth; depth_first += 32) {
        nk_attention_backward_stage_rows_metal_(queries, output_gradient, work, a, key_value_head, first, depth_first,
                                                32, stage, stage + 1024, thread_index);
        nk_attention_backward_stage_plane_metal_(work.keys, work, a, key_first, depth_first, 32, stage + 2048,
                                                 thread_index);
        nk_attention_backward_stage_plane_metal_(work.values, work, a, key_first, depth_first, 32, stage + 3072,
                                                 thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint depth = 0; depth < 32; depth += 8) {
            simdgroup_matrix<bfloat, 8, 8> query, gradient;
            simdgroup_load(query, stage + warp * 8 * 32 + depth, 32);
            simdgroup_load(gradient, stage + 1024 + warp * 8 * 32 + depth, 32);
            for (uint column = 0; column < 4; ++column) {
                simdgroup_matrix<bfloat, 8, 8> key, value;
                simdgroup_load(key, stage + 2048 + column * 8 * 32 + depth, 32, ulong2(0), true);
                simdgroup_load(value, stage + 3072 + column * 8 * 32 + depth, 32, ulong2(0), true);
                simdgroup_multiply_accumulate(score_sums[column], query, key, score_sums[column]);
                simdgroup_multiply_accumulate(gradient_sums[column], gradient, value, gradient_sums[column]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint column = 0; column < 4; ++column) {
        simdgroup_store(score_sums[column], scores + warp * 8 * 32 + column * 8, 32);
        simdgroup_store(gradient_sums[column], weight_gradients + warp * 8 * 32 + column * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Adds the 32 rows of @p weights times the 32 rows of 128 columns of @p values
 *  into @p gradient. */
inline void nk_attention_backward_accumulate_apple9_(thread nk_attention_backward_gradient_apple9_t &gradient,
                                                     threadgroup bfloat *weights, threadgroup bfloat *values,
                                                     uint warp) {
    for (uint depth = 0; depth < 32; depth += 8) {
        simdgroup_matrix<bfloat, 8, 8> weight;
        simdgroup_load(weight, weights + warp * 8 * 32 + depth, 32);
        for (uint column = 0; column < 16; ++column) {
            simdgroup_matrix<bfloat, 8, 8> value;
            simdgroup_load(value, values + depth * 128 + column * 8, 128);
            simdgroup_multiply_accumulate(gradient.blocks[column], weight, value, gradient.blocks[column]);
        }
    }
}

/** Stores @p gradient into its simdgroup's eight rows of the 32 by 128 @p tile. */
inline void nk_attention_backward_store_apple9_(thread nk_attention_backward_gradient_apple9_t &gradient,
                                                threadgroup float *tile, uint warp) {
    for (uint column = 0; column < 16; ++column)
        simdgroup_store(gradient.blocks[column], tile + warp * 8 * 128 + column * 8, 128);
}

nk_define_attention_backward_metal_(bf16, apple9)
