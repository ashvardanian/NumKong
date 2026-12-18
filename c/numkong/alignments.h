/**
 *  @file c/numkong/alignments.h
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief SIMD-accelerated alignments, dynamic time warping and superpositions of ordered chains.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  Ordered chains, such as protein backbones, curves or poses, are compared through a
 *  correspondence of their points, which these kernels find and fit:
 *
 *  - alignment: the semiglobal alignment of a rows × columns similarity matrix with affine gaps,
 *    whose leading and trailing gaps are free, and its matched pairs
 *  - warping: the anchored dynamic time warping of a cost matrix, from the first cell to the last
 *  - superposition: the proper rotation and translation taking matched points of one chain onto
 *    another, by Kabsch's method over NumKong's Jacobi 3 × 3 SVD
 *
 *  Every call is one-to-one, takes the caller's workspace, and the stream last. Strides are in
 *  bytes. Bands, when given, are @c rows long, with band_begins[i] ≤ band_ends[i] ≤ columns, and
 *  row i visits columns [band_begins[i], band_ends[i]); null bands visit every column. Paths list
 *  (row, column) pairs first pair first, and take @c path_capacity ≥ rows + columns.
 *
 *  Once its arguments pass the status checks, every kernel returns NaN for a NaN in its inputs
 *  before any empty side, unreachable last cell or short chain of pairs.
 *  The reductions run in rebased units: inputs scale by the power of two that brings their
 *  largest magnitude into [1, 2), and the result scales back. @c f32 inputs reduce in plain
 *  @c f64, and @c f64 inputs in compensated @c f64.
 *
 *  On CUDA, ROCm and Metal devices one warp or simdgroup runs each call, Metal's in @c f32 for
 *  @c f32 inputs alone, as Apple GPUs have no @c f64 , and NaN stands in for a band or pair index
 *  the device finds invalid, as the host cannot read them to refuse them.
 *
 *  @par Statuses:
 *  - @c nk_device_memory_mismatch_k A GPU capability's device cannot reach an input or output.
 *  - @c nk_unexpected_dimensions_k Sizes of 2³² or more, a short path, a band past the columns,
 *    a pair index at or past its count, or a workspace short of its record.
 *  - @c nk_misaligned_k A workspace off the @c nk_default_alignment_k boundary.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_missing_library_k Header-only.
 */
#ifndef NUMKONG_ALIGNMENTS_H
#define NUMKONG_ALIGNMENTS_H

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/**
 *  @brief Reports the workspace @c nk_alignment_f64_best takes for a @p rows × @p columns matrix.
 *  @param[in] rows The number of rows.
 *  @param[in] columns The number of columns.
 *  @param[out] workspace The workspace record, the same for alignment and warping.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device.
 */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Semiglobal alignment of a similarity matrix with affine gaps, by Gotoh's three states.
 *
 *  E[i][j] = max(H[i][j−1] − open, E[i][j−1] − extend);
 *  F[i][j] = max(H[i−1][j] − open, F[i−1][j] − extend);
 *  H[i][j] = max(H[i−1][j−1] + S[i][j], E[i][j], F[i][j]).
 *
 *  H[i][−1] and H[−1][j] are zero, so leading gaps are free, E and F start at −∞, and cells outside
 *  the bands are unreachable. Equal @p gap_open and @p gap_extend make it a linear gap. The result
 *  is the best H of the last row or column, as trailing gaps are free too, or zero when none beats
 *  ending before every pair. Ties prefer the diagonal, then E, then F, and a gap opening over
 *  extending. The path lists the matched pairs of the three-state traceback from that cell.
 *
 *  @param[in] similarities The @b [rows,columns] scores.
 *  @param[in] rows The rows, under 2³².
 *  @param[in] columns The columns, under 2³².
 *  @param[in] similarities_stride The bytes between consecutive rows.
 *  @param[in] band_begins Null, or each row's first visited column.
 *  @param[in] band_ends Null, or each row's end of visited columns.
 *  @param[in] gap_open The cost of a gap's first step.
 *  @param[in] gap_extend The cost of each further step of a gap.
 *  @param[out] path_rows The rows of the matched pairs.
 *  @param[out] path_columns The columns of the matched pairs.
 *  @param[in] path_capacity The room in both path arrays, at least @p rows + @p columns.
 *  @param[out] path_count The number of matched pairs, 0 for an empty side.
 *  @param[out] result The alignment score, 0 for an empty side.
 *  @param[in] workspace Scratch of at least the record's bytes.
 *  @param[in] workspace_bytes The bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device.
 */
NUMKONG_API nk_status_t nk_alignment_f64_best(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_capability_t capabilities,
                                              nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_best(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_capability_t capabilities,
                                              nk_stream_t stream);

/**
 *  @brief Anchored dynamic time warping of a cost matrix.
 *
 *  D[i][j] = C[i][j] + min(D[i−1][j−1], D[i][j−1], D[i−1][j]), from the first cell to the last,
 *  ties preferring the diagonal, then left, then up. An empty side gives +∞, and a band leaving
 *  the last cell unreachable gives +∞ with no path, both succeeding. The path lists every cell
 *  of the warping. Other parameters match @c nk_alignment_f64_best .
 */
NUMKONG_API nk_status_t nk_warping_f64_best(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities,
                                            nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_best(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities,
                                            nk_stream_t stream);

/**
 *  @brief The proper rigid fit taking the paired points of @p a_points onto those of @p b_points .
 *
 *  H = Σ (a′ − ā′)(b′ − b̄′)ᵀ over the pairs, each chain rebased by its own power of two;
 *  U S Vᵀ = svd(H) and R = V diag(1, 1, det(V Uᵀ)) Uᵀ, so b ≈ R a + t with t = b̄ − R ā.
 *  Fewer than 3 pairs keep the identity rotation, and no pairs also a zero translation and RMSD. A
 *  NaN or infinity in either matched set makes every output NaN.
 *
 *  @param[in] a_points The @b [a_count,3] moving points.
 *  @param[in] a_count The number of moving points, under 2³².
 *  @param[in] b_points The @b [b_count,3] target points.
 *  @param[in] b_count The number of target points, under 2³².
 *  @param[in] pairs_a The moving point of each pair.
 *  @param[in] pairs_b The target point of each pair.
 *  @param[in] pairs The number of pairs.
 *  @param[out] rotation The row-major 3 × 3 rotation.
 *  @param[out] translation The 3 translation coordinates.
 *  @param[out] rmsd The root mean squared distance of the fitted pairs.
 *  @param[in] capabilities One device's capabilities.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device.
 */
NUMKONG_API nk_status_t nk_superposition_f64_best(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_best(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_serial(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_serial(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_serial(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_serial(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                              nk_size_t costs_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                              nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                              void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_serial(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                              nk_size_t costs_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                              nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                              void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_serial(nk_f64_t const *a_points, nk_size_t a_count,
                                                    nk_f64_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_serial(nk_f32_t const *a_points, nk_size_t a_count,
                                                    nk_f32_t const *b_points, nk_size_t b_count,
                                                    nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                    nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                    nk_stream_t stream);

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_haswell(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                           nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_haswell(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_haswell(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                 nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                 nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                 nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_haswell(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                               nk_size_t costs_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                               nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                               void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_haswell(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                           nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_haswell(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_haswell(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                 nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                 nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                 nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_haswell(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                               nk_size_t costs_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                               nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                               void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_haswell(nk_f64_t const *a_points, nk_size_t a_count,
                                                     nk_f64_t const *b_points, nk_size_t b_count,
                                                     nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                     nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_haswell(nk_f32_t const *a_points, nk_size_t a_count,
                                                     nk_f32_t const *b_points, nk_size_t b_count,
                                                     nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                           nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_skylake(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                 nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                 nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                 nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_skylake(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                               nk_size_t costs_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                               nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                               void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                           nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_skylake(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_skylake(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                 nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                 nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                 nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                 nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_skylake(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                               nk_size_t costs_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                               nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                               void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_skylake(nk_f64_t const *a_points, nk_size_t a_count,
                                                     nk_f64_t const *b_points, nk_size_t b_count,
                                                     nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                     nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_skylake(nk_f32_t const *a_points, nk_size_t a_count,
                                                     nk_f32_t const *b_points, nk_size_t b_count,
                                                     nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                     nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                     nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_NEON
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_neon(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_neon(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_neon(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_neon(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_neon(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_neon(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_neon(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_neon(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_neon(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_neon(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_RVV
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                       nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                     nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_rvv(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                             nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                             nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                             nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                             nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_rvv(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                           nk_size_t costs_stride, nk_u32_t const *band_begins,
                                           nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                           nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                           void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                       nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_rvv(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                     nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_rvv(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                             nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                             nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                             nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                             nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_rvv(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                           nk_size_t costs_stride, nk_u32_t const *band_begins,
                                           nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                           nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                           void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_rvv(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                 nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                 nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                 nk_f64_t *rmsd, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_rvv(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                 nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                 nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                 nk_f64_t *rmsd, nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_POWERVSX
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_powervsx(nk_size_t rows, nk_size_t columns,
                                                            nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_powervsx(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_powervsx(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                  nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                  nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                  nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                  nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_powervsx(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                                nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_powervsx(nk_size_t rows, nk_size_t columns,
                                                            nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_powervsx(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                          nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_powervsx(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                  nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                  nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                  nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                                  nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                  nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_powervsx(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                                nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_powervsx(nk_f64_t const *a_points, nk_size_t a_count,
                                                      nk_f64_t const *b_points, nk_size_t b_count,
                                                      nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                      nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                      nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_powervsx(nk_f32_t const *a_points, nk_size_t a_count,
                                                      nk_f32_t const *b_points, nk_size_t b_count,
                                                      nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, nk_size_t pairs,
                                                      nk_f64_t *rotation, nk_f64_t *translation, nk_f64_t *rmsd,
                                                      nk_stream_t stream);
#endif // NUMKONG_TARGET_POWERVSX

#if NUMKONG_TARGET_V128RELAXED
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                             nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_v128relaxed(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                     nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                     nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                     nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                     nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                     void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_v128relaxed(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                                   nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                   nk_u32_t const *band_ends, nk_u32_t *path_rows,
                                                   nk_u32_t *path_columns, nk_size_t path_capacity,
                                                   nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_v128relaxed(nk_size_t rows, nk_size_t columns,
                                                             nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_v128relaxed(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                                     nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                                     nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                                     nk_u32_t *path_rows, nk_u32_t *path_columns,
                                                     nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                                     void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_v128relaxed(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                                   nk_size_t costs_stride, nk_u32_t const *band_begins,
                                                   nk_u32_t const *band_ends, nk_u32_t *path_rows,
                                                   nk_u32_t *path_columns, nk_size_t path_capacity,
                                                   nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_v128relaxed(nk_f64_t const *a_points, nk_size_t a_count,
                                                         nk_f64_t const *b_points, nk_size_t b_count,
                                                         nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                         nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                         nk_f64_t *rmsd, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_v128relaxed(nk_f32_t const *a_points, nk_size_t a_count,
                                                         nk_f32_t const *b_points, nk_size_t b_count,
                                                         nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                         nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                         nk_f64_t *rmsd, nk_stream_t stream);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_CUDA
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_cuda(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_cuda(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_cuda(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_cuda(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_cuda(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_cuda(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_cuda(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream);
#endif // NUMKONG_TARGET_CUDA

#if NUMKONG_TARGET_ROCM
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f64_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f64_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f64_rocm(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f64_rocm(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f64_rocm(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_rocm(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_rocm(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_rocm(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_rocm(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_stream_t stream);
#endif // NUMKONG_TARGET_ROCM

#if NUMKONG_TARGET_METAL
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_alignment_workspace_f32_metal(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                         nk_stream_t stream);
/** @copydoc nk_alignment_workspace_f64_best */
NUMKONG_API nk_status_t nk_warping_workspace_f32_metal(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                       nk_stream_t stream);
/** @copydoc nk_alignment_f64_best */
NUMKONG_API nk_status_t nk_alignment_f32_metal(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                               nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                               nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                               nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                               nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                               nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warping_f64_best */
NUMKONG_API nk_status_t nk_warping_f32_metal(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                             nk_size_t costs_stride, nk_u32_t const *band_begins,
                                             nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                             nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                             void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_superposition_f64_best */
NUMKONG_API nk_status_t nk_superposition_f32_metal(nk_f32_t const *a_points, nk_size_t a_count,
                                                   nk_f32_t const *b_points, nk_size_t b_count, nk_u32_t const *pairs_a,
                                                   nk_u32_t const *pairs_b, nk_size_t pairs, nk_f64_t *rotation,
                                                   nk_f64_t *translation, nk_f64_t *rmsd, nk_stream_t stream);
#endif // NUMKONG_TARGET_METAL

/** Returns the result dtype of the alignment kinds: @c f64 for @c f64 and @c f32 inputs. */
NUMKONG_INLINE nk_dtype_t nk_alignments_output_dtype(nk_dtype_t dtype) {
    return dtype == nk_f64_k || dtype == nk_f32_k ? nk_f64_k : nk_dtype_unknown_k;
}

/** Returns the error bound of an alignment or warping result over @p rows × @p columns , whose path
 *  sums at most @p rows + @p columns terms: γ² of them for compensated @c f64 inputs and γ for
 *  @c f32 ones, relative to Σ|terms| on the path, and one rounding of the result. */
NUMKONG_INLINE nk_error_bound_t nk_alignments_error_bound(nk_dtype_t dtype, nk_size_t rows, nk_size_t columns) {
    nk_f64_t const unit = nk_accumulation_error_bound(nk_f64_k);
    nk_f64_t const gamma = nk_error_gamma_((nk_f64_t)(rows + columns), unit);
    nk_error_bound_t const bound = {unit, dtype == nk_f64_k ? gamma * gamma : gamma, 0};
    return bound;
}

/** Returns the error bound of each rotation entry, whose magnitude is at most 1, and of the RMSD
 *  relative to the spread of the paired points: 4096 roundings for the Jacobi SVD, as the shape
 *  transports allow, plus the sums over @p pairs , compensated for @c f64 inputs. */
NUMKONG_INLINE nk_error_bound_t nk_superposition_error_bound(nk_dtype_t dtype, nk_size_t pairs) {
    nk_f64_t const unit = nk_accumulation_error_bound(nk_f64_k);
    nk_error_bound_t const bound = {0, (dtype == nk_f64_k ? 4096 : (nk_f64_t)pairs + 4096) * unit, 0};
    return bound;
}

/**
 *  @brief Finds the alignment kernel of @p kind for @p dtype, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] dtype The input type the kernel reads.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when no capability in @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k
 *  - @c nk_missing_library_k Header-only.
 */
NUMKONG_API nk_status_t nk_alignments_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                                  nk_kernel_punned_t *kernel, nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/alignments/serial.h"      // `nk_alignment_workspace_f64_serial`
#include "numkong/alignments/neon.h"        // `nk_superposition_f64_neon`
#include "numkong/alignments/haswell.h"     // `nk_superposition_f64_haswell`
#include "numkong/alignments/skylake.h"     // `nk_superposition_f64_skylake`
#include "numkong/alignments/rvv.h"         // `nk_superposition_f64_rvv`
#include "numkong/alignments/v128relaxed.h" // `nk_superposition_f64_v128relaxed`
#include "numkong/alignments/powervsx.h"    // `nk_superposition_f64_powervsx`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API nk_status_t nk_alignment_workspace_f64_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(workspace), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_alignment_workspace_f32_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                        nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(workspace), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warping_workspace_f64_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(workspace), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warping_workspace_f32_best(nk_size_t rows, nk_size_t columns, nk_workspace_t *workspace,
                                                      nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(rows), nk_unused_(columns), nk_unused_(workspace), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_alignment_f64_best(nk_f64_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_unused_(similarities), nk_unused_(rows), nk_unused_(columns), nk_unused_(similarities_stride),
        nk_unused_(band_begins), nk_unused_(band_ends), nk_unused_(gap_open), nk_unused_(gap_extend),
        nk_unused_(path_rows), nk_unused_(path_columns), nk_unused_(path_capacity), nk_unused_(path_count),
        nk_unused_(result), nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_alignment_f32_best(nk_f32_t const *similarities, nk_size_t rows, nk_size_t columns,
                                              nk_size_t similarities_stride, nk_u32_t const *band_begins,
                                              nk_u32_t const *band_ends, nk_f64_t gap_open, nk_f64_t gap_extend,
                                              nk_u32_t *path_rows, nk_u32_t *path_columns, nk_size_t path_capacity,
                                              nk_size_t *path_count, nk_f64_t *result, void *workspace,
                                              nk_size_t workspace_bytes, nk_capability_t capabilities,
                                              nk_stream_t stream) {
    nk_unused_(similarities), nk_unused_(rows), nk_unused_(columns), nk_unused_(similarities_stride),
        nk_unused_(band_begins), nk_unused_(band_ends), nk_unused_(gap_open), nk_unused_(gap_extend),
        nk_unused_(path_rows), nk_unused_(path_columns), nk_unused_(path_capacity), nk_unused_(path_count),
        nk_unused_(result), nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warping_f64_best(nk_f64_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities,
                                            nk_stream_t stream) {
    nk_unused_(costs), nk_unused_(rows), nk_unused_(columns), nk_unused_(costs_stride), nk_unused_(band_begins),
        nk_unused_(band_ends), nk_unused_(path_rows), nk_unused_(path_columns), nk_unused_(path_capacity),
        nk_unused_(path_count), nk_unused_(result), nk_unused_(workspace), nk_unused_(workspace_bytes),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warping_f32_best(nk_f32_t const *costs, nk_size_t rows, nk_size_t columns,
                                            nk_size_t costs_stride, nk_u32_t const *band_begins,
                                            nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                                            nk_size_t path_capacity, nk_size_t *path_count, nk_f64_t *result,
                                            void *workspace, nk_size_t workspace_bytes, nk_capability_t capabilities,
                                            nk_stream_t stream) {
    nk_unused_(costs), nk_unused_(rows), nk_unused_(columns), nk_unused_(costs_stride), nk_unused_(band_begins),
        nk_unused_(band_ends), nk_unused_(path_rows), nk_unused_(path_columns), nk_unused_(path_capacity),
        nk_unused_(path_count), nk_unused_(result), nk_unused_(workspace), nk_unused_(workspace_bytes),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_superposition_f64_best(nk_f64_t const *a_points, nk_size_t a_count, nk_f64_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_points), nk_unused_(a_count), nk_unused_(b_points), nk_unused_(b_count), nk_unused_(pairs_a),
        nk_unused_(pairs_b), nk_unused_(pairs), nk_unused_(rotation), nk_unused_(translation), nk_unused_(rmsd),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_superposition_f32_best(nk_f32_t const *a_points, nk_size_t a_count, nk_f32_t const *b_points,
                                                  nk_size_t b_count, nk_u32_t const *pairs_a, nk_u32_t const *pairs_b,
                                                  nk_size_t pairs, nk_f64_t *rotation, nk_f64_t *translation,
                                                  nk_f64_t *rmsd, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_points), nk_unused_(a_count), nk_unused_(b_points), nk_unused_(b_count), nk_unused_(pairs_a),
        nk_unused_(pairs_b), nk_unused_(pairs), nk_unused_(rotation), nk_unused_(translation), nk_unused_(rmsd),
        nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_alignments_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                                  nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = (nk_kernel_punned_t)NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif // NUMKONG_ALIGNMENTS_H
