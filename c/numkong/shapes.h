/**
 *  @file c/numkong/shapes.h
 *  @author Ash Vardanian
 *  @date June 19, 2024
 *  @brief Many-to-many shape distances between 3D point clouds of any size.
 *
 *  Signatures are BLAS-minimal by design: each independent dimension appears exactly once, and
 *  no argument repeats a size that another argument carries.
 *
 *  Contains:
 *
 *  - RMSD: the root mean square deviation of matched frames after the best rotation
 *  - Hausdorff: the worst distance from any point to its nearest partner, either way
 *  - Chamfer: the mean distance from every point to its nearest partner, both ways, halved
 *  - Wasserstein-Procrustes: the transport distance after a rotation or reflection fit to the plan
 *  - Gromov-Wasserstein: the transport distance between the two clouds' own distance matrices
 *  - Warping-Procrustes: the residual along the best warping path of two ordered chains after the
 *    best proper rigid fit
 *
 *  None of the four unordered kinds needs a correspondence between points, and the two sides may
 *  differ in size: a 20-atom molecule scores against a 60-atom one without padding or resampling.
 *  Warping-Procrustes finds the correspondence of two ordered chains itself, so they may differ in
 *  size too. Every kind is invariant to rotation and translation, the unordered kinds to reflection
 *  as well, so mirror images score as equals and the returned rotation's determinant tells them
 *  apart, and between normalized packs every kind is invariant to scale.
 *
 *  @section shapes_packing Packing
 *
 *  Each cloud is packed once, on its own, by @c nk_shapes_pack_*: centered on its centroid and
 *  rotated onto its principal axes, the eigenvectors of its covariance in descending eigenvalue
 *  order. @c nk_shapes_pack_normalized_* also divides it by its RMS distance from the centroid, the
 *  root of its covariance's trace, and keeps that as the pack's @c scale, or 1 for a cloud without
 *  spread. Plain packs keep 1 too, unless their rotated points would overflow the input type, or
 *  pass 2¹⁰⁰ in @c f64, where sums of squares would: then they divide by the least power of two
 *  that keeps them in range, kept as @c scale, on every backend that packs. A pack is opaque and
 *  starts on an @c nk_default_alignment_k boundary, like every NumKong buffer.
 *  @c nk_shapes_packed_poses_* reads its points and constants, and @c nk_shapes_unpack_* restores
 *  each input point from its packed x′, rounded once into the input type, as
 *
 *      x = scale × 𝑄ᵀ × x′ + centroid
 *
 *  Every capability reads every pack, since the layout is shared, while each packs in its own
 *  arithmetic and rounds its own way. The many-to-many kernels take both blocks of a pack on each
 *  side, the host block naming its clouds, their largest, which the workspace query takes, and
 *  every cloud's pose, which a GPU pack queues back behind its kernel. Every kind compares the
 *  packed coordinates, a plain pack's times its power-of-two @c scale, so mixing plain and
 *  normalized packs in one call is the caller's choice.
 *
 *  A NaN or infinite coordinate leaves the pack's largest radius NaN, and every kind reports NaN
 *  for a pair holding such a pack, with a NaN rotation.
 *
 *  The spreads and largest radius that @c nk_shapes_packed_poses_* reads, a plain pack's stored
 *  ones times its power-of-two @c scale , work like the norms of dense vectors: they bound the
 *  distances for free.
 *
 *  - Hausdorff ≥ |max_radius_a − max_radius_b| over the largest radii
 *  - Wasserstein-Procrustes ≥ √Σₖ (√λa,ₖ − √λb,ₖ)² over the descending spreads
 *
 *  @section shapes_rmsds Superposed RMSD
 *
 *  RMSD is the one kind that needs a correspondence: every frame holds the same points in the same
 *  order, like the frames of one molecular dynamics trajectory. It reads the packs of
 *  @c nk_shapes_pack_*, which keep the point order, as no proper rotation of either frame changes
 *  it. Between frames a and b, with G = Σ‖xᵢ′‖² and M = Σ aᵢ × bᵢᵀ over the packed points,
 *
 *      RMSD² = min_R Σ‖aᵢ − R × bᵢ‖² / n = (Ga + Gb − 2λ) / n
 *
 *  over proper rotations R, where λ is the largest eigenvalue of Theobald's 4 × 4 quaternion key
 *  matrix of M, or σ₁ + σ₂ ± σ₃ over its singular values. Like the spreads, the norms bound it:
 *
 *  - RMSD ≥ |√(Ga / n) − √(Gb / n)|
 *
 *  Packs of different sizes cannot pair, and the kernels refuse them. Between normalized packs the
 *  RMSD is scale-free.
 *
 *  @section shapes_kinds Kinds
 *
 *  Hausdorff and Chamfer compare the two packed clouds under all 8 sign flips of the principal
 *  axes, 4 rotations and 4 reflections, and keep the best. Each flip costs a pass over n × m pairs.
 *
 *  Wasserstein-Procrustes alternates an exact optimal transport plan P between uniform weights with
 *  the rotation or reflection R that best superposes it. From each of the 8 flips it descends to a
 *  local optimum of the cost below, where the cost stops falling, and reports the best of the 8.
 *  On equal sizes the least cost over all P and R is at most the Kabsch RMSD of a known
 *  correspondence, and equals it when that correspondence is an optimal plan.
 *
 *      cost(P, R) = √( Σᵢⱼ Pᵢⱼ × ‖aᵢ − R × bⱼ‖² )
 *
 *  Gromov-Wasserstein starts from the best proper and the best mirrored Wasserstein-Procrustes
 *  plans and from the product plan, then takes a fixed budget of Frank-Wolfe steps, each with an
 *  exact transport plan of its own, and reports the least loss they reach.
 *
 *      loss(P) = ½ × √( Σᵢⱼₖₗ (‖aᵢ − aₖ‖ − ‖bⱼ − bₗ‖)² × Pᵢⱼ × Pₖₗ )
 *
 *  Both transport kinds solve each pair in a canonical order, so swapping the sides solves the
 *  same problem, returning its distance within its error bound and the transposed rotation.
 *
 *  @section shapes_outputs Outputs
 *
 *  Distances land in a @b [rows,columns] matrix with a byte stride between rows. The optional
 *  rotations land in a contiguous @b [rows,columns,3,3] tensor of row-major matrices, each taking a
 *  column cloud onto a row cloud, with s a normalized pack's scale and 1 for a plain pack:
 *
 *      aᵢ ≈ (s_a / s_b) × R × (bⱼ − b̄) + ā
 *
 *  Each call fills the rows of both from its row range on, against every column, so calls over
 *  disjoint row ranges of one output may run at once.
 *
 *  @section shapes_precision Precision
 *
 *  - @c f64 inputs pack with @c f64 constants, compute in @c f64 with the moments, Chamfer's roots,
 *    each plan's cost and every Gromov-Wasserstein reduction summed by TwoProd and TwoSum, and
 *    return @c f64 distances
 *  - @c f32 inputs pack with @c f64 constants, compute in @c f64, return @c f64 distances
 *  - @c f16 inputs pack with @c f32 constants, compute in @c f32, return @c f32 distances
 *  - Rotations are @c f32 for every input type
 *
 *  RMSD follows rules of its own:
 *
 *  - @c f64 packs sum M and the residuals with TwoProd and TwoSum, or otherwise follow @c f32 ones
 *  - @c f32 packs sum M in @c f64, fit the Kabsch rotation in @c f64, then sum ‖aᵢ − R × bᵢ‖²
 *    directly in a second pass of plain @c f64, as folding it into Ga + Gb − 2λ cancels to √ε once
 *    the frames align, and return @c f64
 *  - @c f16 packs sum M and G in @c f32 and return @c f32, folding into Ga + Gb − 2λ clamped at
 *    zero, as the √ε of @c f32 stays below the rounding of their points
 *  - packing rounds each rotated point once into the input type, which moves an RMSD by at most
 *    √3 × u × (r_a + r_b), with u the unit roundoff and r the largest radius of each pack
 *
 *  @section shapes_workspace Workspace
 *
 *  A transport plan depends on both clouds, so it cannot live in either pack, Chamfer keeps the
 *  shorter cloud's running minima, and Warping-Procrustes keeps a warping grid. These kinds take a
 *  caller's workspace on an @c nk_default_alignment_k boundary, of a size the @c nk_workspace_t
 *  record of their @c *_packed_workspace_* query accepts for each side's largest cloud: Θ(min(n,m))
 *  bytes for Chamfer, zero on GPUs, Θ(n+m) for Wasserstein-Procrustes, Θ(n²+m²+nm) for
 *  Gromov-Wasserstein and Θ(max(n,m)²) for Warping-Procrustes. The CPU capabilities take one fixed
 *  size and refuse less. Metal takes from one pair's slots up to 1,024 pairs', in steps of one
 *  pair. CUDA and ROCm take from one pair slot up, in steps of one slot. A workspace shorter than
 *  the packs' largest clouds take is refused. Hausdorff, RMSD and GPU Chamfer take none. Every
 *  capability scores a grid of empty clouds as zeros.
 *
 *  Every backend of a kind takes the same parameters:
 *
 *  - RMSD takes none of them
 *  - Hausdorff takes a limit and rotations
 *  - Chamfer takes a limit, a workspace and rotations
 *  - the transport kinds and Warping-Procrustes take a workspace and rotations
 */
#ifndef NUMKONG_SHAPES_H
#define NUMKONG_SHAPES_H

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_status_t`

#if defined(__cplusplus)
extern "C" {
#endif

/**
 *  @brief Returns the bytes of both blocks of a pack of the @p clouds that @p offsets bound.
 *  @param[in] offsets The first point of each cloud, @p clouds + 1 nondecreasing values from 0.
 *  @param[in] clouds The number of clouds.
 *  @param[out] workspace The size of the host block as its host part, and of the device block as
 *      its device part, each fixed.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k Decreasing @p offsets, an @c f16 cloud of more points than 32
 *    bits hold, or blocks of more bytes than @c nk_size_t holds.
 */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace, nk_capability_t capabilities);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace, nk_capability_t capabilities);

/**
 *  @brief Packs every cloud: centers it, rotates it onto its principal axes, keeps its constants.
 *  @param[in] points Every cloud back to back, @p offsets [ @p clouds ] × 3 interleaved
 *      [x0,y0,z0, x1,y1,z1, ...], in memory the device reaches.
 *  @param[in] offsets The first point of each cloud and the total, @p clouds + 1 nondecreasing
 *      values from 0 in host memory.
 *  @param[in] clouds The number of clouds.
 *  @param[out] packed_host The host block, as many bytes as @c nk_shapes_pack_size_f64_best
 *      reports, on an @c nk_default_alignment_k boundary: any host memory on the CPU, and pinned
 *      or unified memory the device writes on a GPU.
 *  @param[out] packed_device The device block, as many bytes as @c nk_shapes_pack_size_f64_best
 *      reports, on an @c nk_default_alignment_k boundary, in device or unified memory on a GPU.
 *  @param[in] clouds_begin First cloud to pack, so threads split the work by clouds.
 *  @param[in] clouds_end Cloud after the last to pack, clamped to @p clouds.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  Each call writes the parts of both blocks that its clouds own, so calls over disjoint ranges of
 *  one pack may run at once on the CPU. On a GPU, every call checks that the device reaches
 *  @p points and both whole blocks before writing either, writes the whole head of the host block,
 *  queues one host-to-device copy of that head into the device block, runs the kernel over its
 *  clouds, and queues one device-to-host copy of their poses back into the host block; wait for
 *  that stream work to finish before another call writes the same host block or reads its poses.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k Decreasing @p offsets, an @c f16 cloud of more points than 32
 *    bits hold, or blocks of more bytes than @c nk_size_t holds.
 *  - @c nk_device_memory_mismatch_k A GPU device cannot reach @p points or either block.
 */
NUMKONG_API nk_status_t nk_shapes_pack_f64_best(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_best(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_best(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Packs every cloud like @c nk_shapes_pack_f64_best, also dividing each by its RMS distance
 *      from the centroid, kept as the pack's @c scale, or by 1 when the cloud has no spread.
 *
 *  Every kind then compares shapes regardless of size, and a rotation between two normalized packs
 *  takes the column cloud onto the row cloud as aᵢ ≈ (scale_a / scale_b) × R × (bⱼ − b̄) + ā.
 *  An RMS that is an exact power of two past 1 is kept one step higher, as the kinds read such a
 *  scale as a plain pack's unit, which moves a distance by at most one rounding. An RMS past the
 *  range of the type still divides the points and is kept as an infinite scale, while unpacking
 *  restores the points through a quarter of it.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k Decreasing @p offsets, an @c f16 cloud of more points than 32
 *    bits hold, or blocks of more bytes than @c nk_size_t holds.
 */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_best(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_best(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_best(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Reads the points and constants of clouds @p clouds_begin up to @p clouds_end from the
 *      host block alone, one row each from the first, skipping every null output.
 *
 *  A plain pack's spreads and largest radius come out times the square of its power-of-two scale
 *  and times that scale, so they bound the distances in input units. After a GPU pack, the poses
 *  are there once its stream is done.
 *
 *  @param[in] packed_host The host block of a pack of @c f64 points, plain or normalized.
 *  @param[out] points Null, or the number of 3D points of each cloud.
 *  @param[out] centroids Null, or the @b [clouds,3] mean input points.
 *  @param[out] frames Null, or the @b [clouds,4] unit quaternions (x, y, z, w) of 𝑄, rotating
 *      centered inputs onto the principal axes.
 *  @param[out] scales Null, or what the rotated inputs were divided by: their RMS distance from the
 *      centroid, or 1.
 *  @param[out] spreads Null, or the @b [clouds,3] descending eigenvalues of the second moments of
 *      each cloud's packed points.
 *  @param[out] max_radii Null, or the largest packed point norms.
 *  @param[in] clouds_begin First cloud to read.
 *  @param[in] clouds_end Cloud after the last to read, clamped to the clouds.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k The build left out the shapes of this type.
 */
NUMKONG_API nk_status_t nk_shapes_packed_poses_f64_best(void const *packed_host, nk_size_t *points, nk_f64_t *centroids,
                                                        nk_f64_t *frames, nk_f64_t *scales, nk_f64_t *spreads,
                                                        nk_f64_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end);
/** @copydoc nk_shapes_packed_poses_f64_best */
NUMKONG_API nk_status_t nk_shapes_packed_poses_f32_best(void const *packed_host, nk_size_t *points, nk_f64_t *centroids,
                                                        nk_f64_t *frames, nk_f64_t *scales, nk_f64_t *spreads,
                                                        nk_f64_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end);
/** @copydoc nk_shapes_packed_poses_f64_best */
NUMKONG_API nk_status_t nk_shapes_packed_poses_f16_best(void const *packed_host, nk_size_t *points, nk_f32_t *centroids,
                                                        nk_f32_t *frames, nk_f32_t *scales, nk_f32_t *spreads,
                                                        nk_f32_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end);

/**
 *  @brief Restores a pack's cloud as x = scale × 𝑄ᵀ × x′ + centroid, computed in the math type and
 *      rounded once into the input type.
 *
 *  Unpacking an absolute pack returns its inputs within one storage rounding, and a normalized pack
 *  its cloud at the original scale.
 *
 *  @param[in] packed_host The host block of a pack of @c f64 points, plain or normalized.
 *  @param[in] packed_device Its device block, in memory the host reads, a GPU pack's once its
 *      stream is done.
 *  @param[in] index The cloud, less than the clouds @c nk_shapes_packed_shape reports.
 *  @param[out] points The cloud, its points × 3 interleaved [x0,y0,z0, x1,y1,z1, ...].
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null, as unpacking runs on the CPU.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k An @p index past the clouds.
 *  - @c nk_device_memory_mismatch_k A non-null @p stream.
 */
NUMKONG_API nk_status_t nk_shapes_unpack_f64_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f64_t *points, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_shapes_unpack_f64_best */
NUMKONG_API nk_status_t nk_shapes_unpack_f32_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f32_t *points, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_shapes_unpack_f64_best */
NUMKONG_API nk_status_t nk_shapes_unpack_f16_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f16_t *points, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Restores the points of an @c f16 pack in @c f32 , rounded once from the pack's @c f32
 *      arithmetic, so points past the @c f16 range come back finite.
 *  @param[in] packed_host The host block of an @c f16 pack.
 *  @param[in] packed_device Its device block.
 *  @param[in] index The cloud to restore.
 *  @param[out] points The @b [points,3] restored points.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_shapes_unpack_f16_to_f32_best(void const *packed_host, void const *packed_device,
                                                         nk_size_t index, nk_f32_t *points,
                                                         nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Reads the clouds of a pack from its host block alone, never waiting on a device.
 *  @param[in] packed_host The host block of a pack.
 *  @param[out] clouds Null, or the number of clouds.
 *  @param[out] largest_points Null, or the most points in any of them, which sizes workspaces.
 *  @param[out] points Null, or the points of all of them together.
 */
NUMKONG_API void nk_shapes_packed_shape(void const *packed_host, nk_size_t *clouds, nk_size_t *largest_points,
                                        nk_size_t *points);

/**
 *  @brief Superposed RMSD between every row and every column frame, matched point by point.
 *
 *  Each is √(min_R Σ‖aᵢ − R × bᵢ‖² / n) over proper rotations R, and zero between empty frames.
 *
 *  @param[in] a_host The row clouds' host block, from @c nk_shapes_pack_f64_best.
 *  @param[in] a_device The row clouds' device block.
 *  @param[in] b_host The column clouds' host block.
 *  @param[in] b_device The column clouds' device block.
 *  @param[out] results The @b [rows,columns] distances.
 *  @param[in] results_stride The bytes between consecutive rows of @p results.
 *  @param[in] rows_begin First row cloud to score.
 *  @param[in] rows_end Row cloud after the last to score, clamped to the row clouds.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_unexpected_dimensions_k The clouds differ in size on the CPU. A GPU scores such
 *    pairs NaN instead.
 *  - @c nk_misaligned_k A misaligned output or stride on a GPU.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_device_memory_mismatch_k A GPU capability's device cannot reach the device blocks or
 *    outputs, which the runtime answers per call.
 */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream);

/**
 *  @brief Hausdorff distances between every row and every column cloud, the best of 8 axis flips.
 *
 *  Each is max(maxᵢ minⱼ ‖aᵢ − S × bⱼ‖, maxⱼ minᵢ ‖aᵢ − S × bⱼ‖), zero between two empty clouds and
 *  infinite between an empty and a non-empty one.
 *
 *  @param[in] a_host The row clouds' host block, from @c nk_shapes_pack_f64_best.
 *  @param[in] a_device The row clouds' device block.
 *  @param[in] b_host The column clouds' host block.
 *  @param[in] b_device The column clouds' device block.
 *  @param[out] results The @b [rows,columns] distances.
 *  @param[in] results_stride The bytes between consecutive rows of @p results.
 *  @param[in] rows_begin First row cloud to score.
 *  @param[in] rows_end Row cloud after the last to score, clamped to the row clouds.
 *  @param[out] rotations Null, or the @b [rows,columns,3,3] rotations taking each column cloud onto
 *      each row cloud.
 *  @param[in] limit Distances up to it are exact; past it, a pair may stop early and report a lower
 *      bound that also lies past it, with that bound's flip in @p rotations. Infinity scores all.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_misaligned_k A misaligned output or stride on a GPU.
 *  - @c nk_device_memory_mismatch_k A GPU capability's device cannot reach the device blocks or
 *    outputs, which the runtime answers per call.
 */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream);

/**
 *  @brief Chamfer distances between every row and every column cloud, the best of 8 axis flips.
 *
 *  Each is ½ × (meanᵢ minⱼ ‖aᵢ − S × bⱼ‖ + meanⱼ minᵢ ‖aᵢ − S × bⱼ‖), with the same empty-cloud
 *  convention as @c nk_hausdorffs_packed_f64_best.
 *
 *  @param[in] a_host The row clouds' host block, from @c nk_shapes_pack_f64_best.
 *  @param[in] a_device The row clouds' device block.
 *  @param[in] b_host The column clouds' host block.
 *  @param[in] b_device The column clouds' device block.
 *  @param[out] results The @b [rows,columns] distances.
 *  @param[in] results_stride The bytes between consecutive rows of @p results.
 *  @param[in] rows_begin First row cloud to score.
 *  @param[in] rows_end Row cloud after the last to score, clamped to the row clouds.
 *  @param[out] rotations Null, or the @b [rows,columns,3,3] rotations taking each column cloud onto
 *      each row cloud.
 *  @param[in] limit Distances up to it are exact; past it, a pair may stop early and report a lower
 *      bound that also lies past it, with that bound's flip in @p rotations. Infinity scores all.
 *  @param[in,out] workspace Scratch of @p workspace_bytes on an @c nk_default_alignment_k boundary,
 *      a size the record of @c nk_chamfers_packed_workspace_f64_best accepts for the largest clouds
 *      of both sides, as @c nk_shapes_packed_shape reports them.
 *  @param[in] workspace_bytes The bytes of @p workspace.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k A capability that needs @p workspace found it too short.
 *  - @c nk_misaligned_k A capability that needs @p workspace found it off its boundary.
 *  - @c nk_device_memory_mismatch_k A GPU capability's device cannot reach the device blocks,
 *    outputs or @p workspace, which the runtime answers per call.
 */
NUMKONG_API nk_status_t nk_chamfers_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Reports the scratch @c nk_chamfers_packed_f64_best accepts between clouds of up to
 *      @p row_points and @p column_points points.
 *  @param[in] row_points The most points in any row cloud.
 *  @param[in] column_points The most points in any column cloud.
 *  @param[out] workspace The scratch the call accepts, all zero when it never takes any.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of the call, whose device sets the sizes.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream);

/**
 *  @brief Reports the scratch the transport kinds accept between clouds of up to @p row_points and
 *      @p column_points points.
 *  @param[in] row_points The largest row cloud.
 *  @param[in] column_points The largest column cloud.
 *  @param[out] workspace The scratch the call accepts.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of the call, whose device sets the sizes.
 *
 *  @par Statuses:
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_unexpected_dimensions_k A capability cannot address clouds this large.
 */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f64_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream);

/**
 *  @brief Wasserstein-Procrustes distances between every row cloud and every column cloud.
 *
 *  Each is the root mean squared distance of an exact optimal transport plan between uniform
 *  weights under a rotation or reflection, the best of the local optima that alternating the two
 *  reaches from the 8 axis flips, zero between two empty clouds and infinite between an empty and a
 *  non-empty one. Other parameters match the Chamfer kernel's.
 *
 *  @param[in] a_host The row clouds' host block, from @c nk_shapes_pack_f64_best.
 *  @param[in] a_device The row clouds' device block.
 *  @param[in] b_host The column clouds' host block.
 *  @param[in] b_device The column clouds' device block.
 *  @param[out] results The @b [rows,columns] distances.
 *  @param[in] results_stride The bytes between consecutive rows of @p results.
 *  @param[in] rows_begin First row cloud to score.
 *  @param[in] rows_end Row cloud after the last to score, clamped to the row clouds.
 *  @param[out] rotations Null, or the @b [rows,columns,3,3] rotations taking each column cloud onto
 *      each row cloud.
 *  @param[in] workspace The scratch memory, aligned to @c nk_default_alignment_k.
 *  @param[in] workspace_bytes A size the matching workspace query's record accepts for the largest
 *      clouds on each side.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned @p workspace.
 *  - @c nk_unexpected_dimensions_k @p workspace_bytes falls short.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 *  - @c nk_device_memory_mismatch_k A GPU capability's device cannot reach the device blocks,
 *    outputs or @p workspace, which the runtime answers per call.
 */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);

/**
 *  @brief Reports the workspace @c nk_warpingprocrustes_packed_f64_best takes between clouds of
 *      up to @p row_points and @p column_points points.
 *  @param[in] row_points The most points in any row pack.
 *  @param[in] column_points The most points in any column pack.
 *  @param[out] workspace The workspace record.
 *  @param[in] capabilities One device's capabilities, like @c nk_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device.
 */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream);

/**
 *  @brief Warping-Procrustes distances between every row chain and every column chain.
 *
 *  Each pair, taken in its canonical order, by point count, then pack order, so the result is
 *  symmetric, starts from the 4 proper axis flips of the packed frames. Each start runs 3 rounds of
 *  an anchored warping path over squared residuals ‖aᵢ − (R × bⱼ + t)‖² and a proper rigid fit over
 *  that path, and every fit is scored by its path's squared residuals. The distance is the root of
 *  the least score, in the packs' units: zero between two empty chains and infinite between an
 *  empty and a non-empty one. Other parameters match @c nk_wassersteinprocrustes_packed_f64_best .
 *
 *  @param[in] a_host The row clouds' host block, from @c nk_shapes_pack_f64_best.
 *  @param[in] a_device The row clouds' device block.
 *  @param[in] b_host The column clouds' host block.
 *  @param[in] b_device The column clouds' device block.
 *  @param[out] results The @b [rows,columns] distances.
 *  @param[in] results_stride The bytes between consecutive rows of @p results.
 *  @param[in] rows_begin First row cloud to score.
 *  @param[in] rows_end Row cloud after the last to score, clamped to the row clouds.
 *  @param[out] rotations Null, or the @b [rows,columns,3,3] rotations taking each column chain
 *      onto each row chain.
 *  @param[in] workspace The scratch memory, aligned to @c nk_default_alignment_k.
 *  @param[in] workspace_bytes At least the record's bytes for the largest clouds of both sides.
 *  @param[in] capabilities One device's capabilities.
 *  @param[in] stream Null on the CPU, or the GPU stream of that device to queue on.
 *
 *  @par Statuses:
 *  - @c nk_misaligned_k A misaligned @p workspace.
 *  - @c nk_unexpected_dimensions_k @p workspace_bytes falls short, or a cloud holds 2³² points
 *    or more.
 *  - @c nk_missing_kernel_k No capability in @p capabilities has it.
 */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream);

/**
 *  @brief Gromov-Wasserstein distances between every row cloud and every column cloud.
 *
 *  Each compares the two clouds' plain distance matrices under the best transport plan reached from
 *  the Wasserstein-Procrustes plans and the product plan. The rotation is the orthogonal Procrustes
 *  fit of that plan. Parameters and returns match the Wasserstein-Procrustes kernel's, with the
 *  workspace sized by @c nk_gromovwassersteins_packed_workspace_f64_best.
 */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream);

/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_serial(nk_u32_t const *offsets, nk_size_t clouds,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_serial(nk_u32_t const *offsets, nk_size_t clouds,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_serial(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                  void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                  nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_serial(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                  void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                  nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_serial(nk_f16_t const *points, nk_u32_t const *offsets,
                                                             nk_size_t clouds, void *packed_host, void *packed_device,
                                                             nk_size_t clouds_begin, nk_size_t clouds_end,
                                                             nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_serial(nk_f32_t const *points, nk_u32_t const *offsets,
                                                             nk_size_t clouds, void *packed_host, void *packed_device,
                                                             nk_size_t clouds_begin, nk_size_t clouds_end,
                                                             nk_stream_t stream);
/** @copydoc nk_shapes_packed_poses_f64_best */
NUMKONG_API nk_status_t nk_shapes_packed_poses_f16_serial(void const *packed_host, nk_size_t *points,
                                                          nk_f32_t *centroids, nk_f32_t *frames, nk_f32_t *scales,
                                                          nk_f32_t *spreads, nk_f32_t *max_radii,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end);
/** @copydoc nk_shapes_packed_poses_f64_best */
NUMKONG_API nk_status_t nk_shapes_packed_poses_f32_serial(void const *packed_host, nk_size_t *points,
                                                          nk_f64_t *centroids, nk_f64_t *frames, nk_f64_t *scales,
                                                          nk_f64_t *spreads, nk_f64_t *max_radii,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end);
/** @copydoc nk_shapes_unpack_f64_best */
NUMKONG_API nk_status_t nk_shapes_unpack_f16_serial(void const *packed_host, void const *packed_device, nk_size_t index,
                                                    nk_f16_t *points, nk_stream_t stream);
/** @copydoc nk_shapes_unpack_f16_to_f32_best */
NUMKONG_API nk_status_t nk_shapes_unpack_f16_to_f32_serial(void const *packed_host, void const *packed_device,
                                                           nk_size_t index, nk_f32_t *points, nk_stream_t stream);
/** @copydoc nk_shapes_unpack_f64_best */
NUMKONG_API nk_status_t nk_shapes_unpack_f32_serial(void const *packed_host, void const *packed_device, nk_size_t index,
                                                    nk_f32_t *points, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_serial(nk_u32_t const *offsets, nk_size_t clouds,
                                                       nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_serial(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                  void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                  nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_serial(nk_f64_t const *points, nk_u32_t const *offsets,
                                                             nk_size_t clouds, void *packed_host, void *packed_device,
                                                             nk_size_t clouds_begin, nk_size_t clouds_end,
                                                             nk_stream_t stream);
/** @copydoc nk_shapes_packed_poses_f64_best */
NUMKONG_API nk_status_t nk_shapes_packed_poses_f64_serial(void const *packed_host, nk_size_t *points,
                                                          nk_f64_t *centroids, nk_f64_t *frames, nk_f64_t *scales,
                                                          nk_f64_t *spreads, nk_f64_t *max_radii,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end);
/** @copydoc nk_shapes_unpack_f64_best */
NUMKONG_API nk_status_t nk_shapes_unpack_f64_serial(void const *packed_host, void const *packed_device, nk_size_t index,
                                                    nk_f64_t *points, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_serial(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_serial(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_serial(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f64_serial(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                        nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_serial(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f32_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                        nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_serial(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                        nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f64_serial(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                      nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_serial(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                      nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_serial(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                      nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_serial(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_serial(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_serial(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_serial(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f64_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_serial(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f64_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_serial(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f32_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_serial(nk_size_t row_points, nk_size_t column_points,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_serial(nk_size_t row_points, nk_size_t column_points,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f64_serial(nk_size_t row_points, nk_size_t column_points,
                                                                nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f64_serial(nk_size_t row_points,
                                                                             nk_size_t column_points,
                                                                             nk_workspace_t *workspace,
                                                                             nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f64_serial(void const *a_host, void const *a_device,
                                                                   void const *b_host, void const *b_device,
                                                                   nk_f64_t *results, nk_size_t results_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_f32_t *rotations, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_serial(nk_size_t row_points,
                                                                             nk_size_t column_points,
                                                                             nk_workspace_t *workspace,
                                                                             nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_serial(nk_size_t row_points,
                                                                             nk_size_t column_points,
                                                                             nk_workspace_t *workspace,
                                                                             nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_serial(void const *a_host, void const *a_device,
                                                                   void const *b_host, void const *b_device,
                                                                   nk_f32_t *results, nk_size_t results_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_f32_t *rotations, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_serial(void const *a_host, void const *a_device,
                                                                   void const *b_host, void const *b_device,
                                                                   nk_f64_t *results, nk_size_t results_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end,
                                                                   nk_f32_t *rotations, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f64_serial(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f64_serial(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_serial(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_serial(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_serial(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f32_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_serial(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);

#if NUMKONG_TARGET_HASWELL
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_haswell(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_haswell(nk_u32_t const *offsets, nk_size_t clouds,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_haswell(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_haswell(nk_u32_t const *offsets, nk_size_t clouds,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_haswell(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_haswell(nk_u32_t const *offsets, nk_size_t clouds,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_haswell(nk_f16_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_haswell(nk_f32_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_haswell(nk_f64_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f64_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_haswell(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f64_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_haswell(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f32_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_haswell(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_haswell(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_haswell(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_haswell(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_haswell(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_haswell(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_haswell(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_haswell(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_haswell(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_haswell(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f32_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_haswell(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_SKYLAKE
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f64_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f64_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f64_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f64_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f64_skylake(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f64_skylake(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f64_skylake(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f64_skylake(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f64_skylake(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_skylake(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_skylake(nk_u32_t const *offsets, nk_size_t clouds,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_skylake(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_skylake(nk_u32_t const *offsets, nk_size_t clouds,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_skylake(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                   void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                   nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_skylake(nk_u32_t const *offsets, nk_size_t clouds,
                                                        nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_skylake(nk_f16_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_skylake(nk_f32_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_skylake(nk_f64_t const *points, nk_u32_t const *offsets,
                                                              nk_size_t clouds, void *packed_host, void *packed_device,
                                                              nk_size_t clouds_begin, nk_size_t clouds_end,
                                                              nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f64_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_skylake(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_skylake(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f64_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_skylake(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_skylake(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f32_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_skylake(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_skylake(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_skylake(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_skylake(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_skylake(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_skylake(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_skylake(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_skylake(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_skylake(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_skylake(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_skylake(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_skylake(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f32_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_skylake(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
#endif // NUMKONG_TARGET_SKYLAKE

#if NUMKONG_TARGET_V128RELAXED
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_v128relaxed(nk_f16_t const *points, nk_u32_t const *offsets,
                                                       nk_size_t clouds, void *packed_host, void *packed_device,
                                                       nk_size_t clouds_begin, nk_size_t clouds_end,
                                                       nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_v128relaxed(nk_u32_t const *offsets, nk_size_t clouds,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_v128relaxed(nk_f32_t const *points, nk_u32_t const *offsets,
                                                       nk_size_t clouds, void *packed_host, void *packed_device,
                                                       nk_size_t clouds_begin, nk_size_t clouds_end,
                                                       nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_v128relaxed(nk_u32_t const *offsets, nk_size_t clouds,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_v128relaxed(nk_f64_t const *points, nk_u32_t const *offsets,
                                                       nk_size_t clouds, void *packed_host, void *packed_device,
                                                       nk_size_t clouds_begin, nk_size_t clouds_end,
                                                       nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_v128relaxed(nk_u32_t const *offsets, nk_size_t clouds,
                                                            nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_v128relaxed(nk_f16_t const *points, nk_u32_t const *offsets,
                                                                  nk_size_t clouds, void *packed_host,
                                                                  void *packed_device, nk_size_t clouds_begin,
                                                                  nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_v128relaxed(nk_f32_t const *points, nk_u32_t const *offsets,
                                                                  nk_size_t clouds, void *packed_host,
                                                                  void *packed_device, nk_size_t clouds_begin,
                                                                  nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_v128relaxed(nk_f64_t const *points, nk_u32_t const *offsets,
                                                                  nk_size_t clouds, void *packed_host,
                                                                  void *packed_device, nk_size_t clouds_begin,
                                                                  nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f32_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, nk_f32_t const *limit,
                                                             nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, nk_f64_t const *limit,
                                                             nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                           void const *b_device, nk_f32_t *results,
                                                           nk_size_t results_stride, nk_size_t rows_begin,
                                                           nk_size_t rows_end, nk_f32_t *rotations,
                                                           nk_f32_t const *limit, void *workspace,
                                                           nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_v128relaxed(nk_size_t row_points, nk_size_t column_points,
                                                                     nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_v128relaxed(void const *a_host, void const *a_device, void const *b_host,
                                                           void const *b_device, nk_f64_t *results,
                                                           nk_size_t results_stride, nk_size_t rows_begin,
                                                           nk_size_t rows_end, nk_f32_t *rotations,
                                                           nk_f64_t const *limit, void *workspace,
                                                           nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_v128relaxed(nk_size_t row_points, nk_size_t column_points,
                                                                     nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                                        void const *b_host, void const *b_device,
                                                                        nk_f32_t *results, nk_size_t results_stride,
                                                                        nk_size_t rows_begin, nk_size_t rows_end,
                                                                        nk_f32_t *rotations, void *workspace,
                                                                        nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_v128relaxed(nk_size_t row_points,
                                                                                  nk_size_t column_points,
                                                                                  nk_workspace_t *workspace,
                                                                                  nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                                        void const *b_host, void const *b_device,
                                                                        nk_f64_t *results, nk_size_t results_stride,
                                                                        nk_size_t rows_begin, nk_size_t rows_end,
                                                                        nk_f32_t *rotations, void *workspace,
                                                                        nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_v128relaxed(nk_size_t row_points,
                                                                                  nk_size_t column_points,
                                                                                  nk_workspace_t *workspace,
                                                                                  nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                                     void const *b_host, void const *b_device,
                                                                     nk_f32_t *results, nk_size_t results_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_f32_t *rotations, void *workspace,
                                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_v128relaxed(nk_size_t row_points,
                                                                               nk_size_t column_points,
                                                                               nk_workspace_t *workspace,
                                                                               nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                                     void const *b_host, void const *b_device,
                                                                     nk_f64_t *results, nk_size_t results_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_f32_t *rotations, void *workspace,
                                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_v128relaxed(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_v128relaxed(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_v128relaxed(nk_size_t row_points,
                                                                              nk_size_t column_points,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_v128relaxed(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_v128relaxed(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f64_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_v128relaxed(void const *a_host, void const *a_device,
                                                                    void const *b_host, void const *b_device,
                                                                    nk_f32_t *results, nk_size_t results_stride,
                                                                    nk_size_t rows_begin, nk_size_t rows_end,
                                                                    nk_f32_t *rotations, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_v128relaxed(nk_size_t row_points,
                                                                               nk_size_t column_points,
                                                                               nk_workspace_t *workspace,
                                                                               nk_stream_t stream);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_NEON
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_neon(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_neon(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_neon(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_neon(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_neon(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_neon(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_neon(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_neon(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_neon(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_neon(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_neon(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_neon(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_neon(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_neon(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_neon(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_neon(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_neon(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_neon(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_neon(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_neon(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_neon(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_neon(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_neon(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_neon(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_neon(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f64_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_neon(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_neon(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_neon(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_neon(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_neon(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_neon(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_neon(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEON

#if NUMKONG_TARGET_NEONFHM
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_neonfhm(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_neonfhm(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_neonfhm(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_neonfhm(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_NEONFHM

#if NUMKONG_TARGET_RVV
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_rvv(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                               void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                               nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_rvv(nk_u32_t const *offsets, nk_size_t clouds,
                                                    nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_rvv(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                               void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                               nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_rvv(nk_u32_t const *offsets, nk_size_t clouds,
                                                    nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_rvv(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                               void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                               nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_rvv(nk_u32_t const *offsets, nk_size_t clouds,
                                                    nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_rvv(nk_f16_t const *points, nk_u32_t const *offsets,
                                                          nk_size_t clouds, void *packed_host, void *packed_device,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end,
                                                          nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_rvv(nk_f32_t const *points, nk_u32_t const *offsets,
                                                          nk_size_t clouds, void *packed_host, void *packed_device,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end,
                                                          nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_rvv(nk_f64_t const *points, nk_u32_t const *offsets,
                                                          nk_size_t clouds, void *packed_host, void *packed_device,
                                                          nk_size_t clouds_begin, nk_size_t clouds_end,
                                                          nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                     nk_f32_t const *limit, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                     nk_f64_t const *limit, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                   nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                   nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                             nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_rvv(void const *a_host, void const *a_device, void const *b_host,
                                                   void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                   nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                   nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                   nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                             nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_rvv(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f32_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_rvv(void const *a_host, void const *a_device,
                                                                void const *b_host, void const *b_device,
                                                                nk_f64_t *results, nk_size_t results_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end,
                                                                nk_f32_t *rotations, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_rvv(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_rvv(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                      nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_rvv(void const *a_host, void const *a_device,
                                                            void const *b_host, void const *b_device, nk_f64_t *results,
                                                            nk_size_t results_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
                                                            nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_rvv(void const *a_host, void const *a_device,
                                                            void const *b_host, void const *b_device, nk_f64_t *results,
                                                            nk_size_t results_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
                                                            nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_rvv(void const *a_host, void const *a_device,
                                                            void const *b_host, void const *b_device, nk_f32_t *results,
                                                            nk_size_t results_stride, nk_size_t rows_begin,
                                                            nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
                                                            nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_rvv(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
#endif // NUMKONG_TARGET_RVV

#if NUMKONG_TARGET_POWERVSX
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_powervsx(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                    void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                    nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_powervsx(nk_u32_t const *offsets, nk_size_t clouds,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_powervsx(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                    void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                    nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_powervsx(nk_u32_t const *offsets, nk_size_t clouds,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_powervsx(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                    void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                    nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_powervsx(nk_u32_t const *offsets, nk_size_t clouds,
                                                         nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_powervsx(nk_f16_t const *points, nk_u32_t const *offsets,
                                                               nk_size_t clouds, void *packed_host, void *packed_device,
                                                               nk_size_t clouds_begin, nk_size_t clouds_end,
                                                               nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_powervsx(nk_f32_t const *points, nk_u32_t const *offsets,
                                                               nk_size_t clouds, void *packed_host, void *packed_device,
                                                               nk_size_t clouds_begin, nk_size_t clouds_end,
                                                               nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_powervsx(nk_f64_t const *points, nk_u32_t const *offsets,
                                                               nk_size_t clouds, void *packed_host, void *packed_device,
                                                               nk_size_t clouds_begin, nk_size_t clouds_end,
                                                               nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                          void const *b_device, nk_f32_t *results,
                                                          nk_size_t results_stride, nk_size_t rows_begin,
                                                          nk_size_t rows_end, nk_f32_t *rotations,
                                                          nk_f32_t const *limit, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                          void const *b_device, nk_f64_t *results,
                                                          nk_size_t results_stride, nk_size_t rows_begin,
                                                          nk_size_t rows_end, nk_f32_t *rotations,
                                                          nk_f64_t const *limit, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f32_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_powervsx(nk_size_t row_points, nk_size_t column_points,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_powervsx(void const *a_host, void const *a_device, void const *b_host,
                                                        void const *b_device, nk_f64_t *results,
                                                        nk_size_t results_stride, nk_size_t rows_begin,
                                                        nk_size_t rows_end, nk_f32_t *rotations, nk_f64_t const *limit,
                                                        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_powervsx(nk_size_t row_points, nk_size_t column_points,
                                                                  nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_powervsx(void const *a_host, void const *a_device,
                                                                     void const *b_host, void const *b_device,
                                                                     nk_f32_t *results, nk_size_t results_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_f32_t *rotations, void *workspace,
                                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_powervsx(nk_size_t row_points,
                                                                               nk_size_t column_points,
                                                                               nk_workspace_t *workspace,
                                                                               nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_powervsx(void const *a_host, void const *a_device,
                                                                     void const *b_host, void const *b_device,
                                                                     nk_f64_t *results, nk_size_t results_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end,
                                                                     nk_f32_t *rotations, void *workspace,
                                                                     nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_powervsx(nk_size_t row_points,
                                                                               nk_size_t column_points,
                                                                               nk_workspace_t *workspace,
                                                                               nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_powervsx(void const *a_host, void const *a_device,
                                                                  void const *b_host, void const *b_device,
                                                                  nk_f32_t *results, nk_size_t results_stride,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_f32_t *rotations, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_powervsx(nk_size_t row_points,
                                                                            nk_size_t column_points,
                                                                            nk_workspace_t *workspace,
                                                                            nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_powervsx(void const *a_host, void const *a_device,
                                                                  void const *b_host, void const *b_device,
                                                                  nk_f64_t *results, nk_size_t results_stride,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_f32_t *rotations, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_powervsx(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_powervsx(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_powervsx(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_powervsx(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_powervsx(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_powervsx(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);

/** @copydoc nk_gromovwassersteins_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_powervsx(nk_size_t row_points,
                                                                            nk_size_t column_points,
                                                                            nk_workspace_t *workspace,
                                                                            nk_stream_t stream);
#endif // NUMKONG_TARGET_POWERVSX

/*  NVIDIA backends for the compute capability 10.x family, with F16 tensor-core products. */
#if NUMKONG_TARGET_BLACKWELL
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_blackwell(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_blackwell(void const *a_host, void const *a_device, void const *b_host,
                                                           void const *b_device, nk_f32_t *results,
                                                           nk_size_t results_stride, nk_size_t rows_begin,
                                                           nk_size_t rows_end, nk_f32_t *rotations,
                                                           nk_f32_t const *limit, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_blackwell(nk_size_t row_points, nk_size_t column_points,
                                                                   nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_blackwell(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                         void *workspace, nk_size_t workspace_bytes,
                                                         nk_stream_t stream);
#endif // NUMKONG_TARGET_BLACKWELL

/*  Apple GPUs of every Metal family, on the SIMT cores, for @c f16 points alone, as Apple GPUs have
 *  no @c f64 . Packs keep the serial layout, packed on the device in one launch, and the device
 *  blocks, points, outputs and workspace are unified memory. */
#if NUMKONG_TARGET_METAL
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_metal(nk_u32_t const *offsets, nk_size_t clouds,
                                                      nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_metal(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                 void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                 nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_metal(nk_f16_t const *points, nk_u32_t const *offsets,
                                                            nk_size_t clouds, void *packed_host, void *packed_device,
                                                            nk_size_t clouds_begin, nk_size_t clouds_end,
                                                            nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_metal(void const *a_host, void const *a_device, void const *b_host,
                                                  void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                  nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_metal(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                               nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_metal(void const *a_host, void const *a_device, void const *b_host,
                                                     void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                     nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                     nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                     nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_metal(nk_size_t row_points,
                                                                            nk_size_t column_points,
                                                                            nk_workspace_t *workspace,
                                                                            nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_metal(void const *a_host, void const *a_device,
                                                                  void const *b_host, void const *b_device,
                                                                  nk_f32_t *results, nk_size_t results_stride,
                                                                  nk_size_t rows_begin, nk_size_t rows_end,
                                                                  nk_f32_t *rotations, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                                         nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_metal(void const *a_host, void const *a_device,
                                                               void const *b_host, void const *b_device,
                                                               nk_f32_t *results, nk_size_t results_stride,
                                                               nk_size_t rows_begin, nk_size_t rows_end,
                                                               nk_f32_t *rotations, void *workspace,
                                                               nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_metal(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_metal(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
#endif // NUMKONG_TARGET_METAL

/*  Apple GPUs of Metal family 10, with F16 products on the Neural Accelerators, under the memory
 *  contract of the @c metal capability. */
#if NUMKONG_TARGET_APPLE10
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_apple10(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_apple10(void const *a_host, void const *a_device, void const *b_host,
                                                         void const *b_device, nk_f32_t *results,
                                                         nk_size_t results_stride, nk_size_t rows_begin,
                                                         nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                         nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_apple10(nk_size_t row_points, nk_size_t column_points,
                                                                 nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_apple10(void const *a_host, void const *a_device, void const *b_host,
                                                       void const *b_device, nk_f32_t *results,
                                                       nk_size_t results_stride, nk_size_t rows_begin,
                                                       nk_size_t rows_end, nk_f32_t *rotations, nk_f32_t const *limit,
                                                       void *workspace, nk_size_t workspace_bytes, nk_stream_t stream);
#endif // NUMKONG_TARGET_APPLE10

/*  CUDA baseline on every NVIDIA device: exact transport by successive shortest paths between
 *  equal clouds and by network simplex between unequal ones, one warp per flip of each pair, with
 *  the serial math types. Packs keep the serial layout, packed on the device in one launch, and
 *  the device blocks, outputs and workspace are memory the device reaches. */
#if NUMKONG_TARGET_CUDA
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_cuda(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_cuda(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_cuda(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_cuda(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_cuda(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_cuda(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_cuda(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_cuda(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_cuda(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_cuda(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_cuda(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_cuda(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_cuda(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_cuda(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_cuda(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_cuda(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_cuda(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_cuda(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_cuda(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_cuda(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f64_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_cuda(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_cuda(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_cuda(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_cuda(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
#endif // NUMKONG_TARGET_CUDA

/*  ROCm baseline on every AMD device, the twin of the CUDA baseline over the same SIMT walks. Packs
 *  keep the serial layout, packed on the device in one launch, and the device blocks, outputs and
 *  workspace are memory the device reaches. */
#if NUMKONG_TARGET_ROCM
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f64_rocm(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f64_rocm(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_rocm(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f32_rocm(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f32_rocm(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_rocm(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_shapes_pack_size_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_size_f16_rocm(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace);
/** @copydoc nk_shapes_pack_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_f16_rocm(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_stream_t stream);
/** @copydoc nk_shapes_pack_normalized_f64_best */
NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_rocm(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f16_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f32_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_rmsds_packed_f64_best */
NUMKONG_API nk_status_t nk_rmsds_packed_f64_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_stream_t stream);
/** @copydoc nk_hausdorffs_packed_f64_best */
NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_rocm(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_rocm(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f16_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream);
/** @copydoc nk_chamfers_packed_f64_best */
NUMKONG_API nk_status_t nk_chamfers_packed_f32_rocm(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_rocm(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_rocm(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_rocm(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f32_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_rocm(void const *a_host, void const *a_device,
                                                                 void const *b_host, void const *b_device,
                                                                 nk_f64_t *results, nk_size_t results_stride,
                                                                 nk_size_t rows_begin, nk_size_t rows_end,
                                                                 nk_f32_t *rotations, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_wassersteinprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_rocm(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f32_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_gromovwassersteins_packed_f64_best */
NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_rocm(void const *a_host, void const *a_device,
                                                              void const *b_host, void const *b_device,
                                                              nk_f64_t *results, nk_size_t results_stride,
                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                              nk_f32_t *rotations, void *workspace,
                                                              nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_workspace_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_rocm(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_rocm(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f64_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
/** @copydoc nk_warpingprocrustes_packed_f64_best */
NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_rocm(void const *a_host, void const *a_device,
                                                             void const *b_host, void const *b_device,
                                                             nk_f32_t *results, nk_size_t results_stride,
                                                             nk_size_t rows_begin, nk_size_t rows_end,
                                                             nk_f32_t *rotations, void *workspace,
                                                             nk_size_t workspace_bytes, nk_stream_t stream);
#endif // NUMKONG_TARGET_ROCM

/** Returns the distance dtype of the many-to-many shape kernels, as the C++ @c shapes_distance_t
 *  alias in types.hpp names it. */
NUMKONG_INLINE nk_dtype_t nk_shapes_output_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return nk_f64_k;
    case nk_f32_k: return nk_f64_k;
    case nk_f16_k: return nk_f32_k;
    default: return nk_dtype_unknown_k;
    }
}

/** Returns the type the shape kernels reduce in: one tier above the narrower of input and output,
 *  F32 for F16 inputs and F64 otherwise, compensated only for F64 inputs. */
NUMKONG_CONSTEXPR nk_dtype_t nk_shapes_reduction_dtype(nk_dtype_t dtype) {
    return dtype == nk_f16_k ? nk_f32_k : nk_f64_k;
}

/** Returns the error bound each term adds to a shape sum, relative to the terms' magnitudes: none
 *  for F64 inputs, whose sums are compensated, and that of the reduction type for the rest. */
NUMKONG_INLINE nk_error_bound_t nk_shapes_sum_error_bound(nk_dtype_t dtype) {
    nk_f64_t const unit = dtype == nk_f64_k ? 0 : nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype));
    nk_error_bound_t const bound = {0, unit, 0};
    return bound;
}

/** Returns how far packing moves a point, relative to its cloud's radius: one rounding into
 *  @p dtype on each of 3 axes. */
NUMKONG_INLINE nk_error_bound_t nk_shapes_pack_error_bound(nk_dtype_t dtype) {
    nk_error_bound_t const bound = {0, 2 * 1.7320508075688772 * nk_rounding_error_bound(dtype), 0};
    return bound;
}

/** Returns the error bound of Chamfer distances relative to the distance, which equals the sum of
 *  its @p points roots. */
NUMKONG_INLINE nk_error_bound_t nk_chamfers_error_bound(nk_dtype_t dtype, nk_size_t points) {
    nk_error_bound_t const bound = {points * nk_shapes_sum_error_bound(dtype).magnitude +
                                        16 * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype)),
                                    0, 0};
    return bound;
}

/** Returns the error bound of Hausdorff distances relative to the distance: 8 roundings of the one
 *  root it keeps. */
NUMKONG_INLINE nk_error_bound_t nk_hausdorffs_error_bound(nk_dtype_t dtype) {
    nk_error_bound_t const bound = {8 * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype)), 0, 0};
    return bound;
}

/** Returns the error bound of Wasserstein-Procrustes squared distances, its magnitude relative to
 *  (r_a + r_b)²: the cost of a plan over up to @p points arcs of 3-product costs, and its pricing
 *  tolerance on top. */
NUMKONG_INLINE nk_error_bound_t nk_wassersteinprocrustes_error_bound(nk_dtype_t dtype, nk_size_t points) {
    nk_error_bound_t const bound = {0,
                                    points * nk_shapes_sum_error_bound(dtype).magnitude +
                                        40 * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype)) +
                                        nk_shapes_transport_tolerance_(dtype, points),
                                    0};
    return bound;
}

/** Returns the error bound of Warping-Procrustes squared distances relative to (r_a + r_b)², as for
 *  Wasserstein-Procrustes: a path's cost over up to @p points cells of 3-product costs. */
NUMKONG_INLINE nk_error_bound_t nk_warpingprocrustes_error_bound(nk_dtype_t dtype, nk_size_t points) {
    nk_error_bound_t const bound = {0,
                                    points * nk_shapes_sum_error_bound(dtype).magnitude +
                                        40 * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype)),
                                    0};
    return bound;
}

/** Returns the error bound of Gromov-Wasserstein losses, its magnitude relative to (r_a + r_b)²:
 *  distance products up to four times the cost scale, plus the pricing tolerance of each linear
 *  step and the Frank-Wolfe gap it stops at. F16 clouds add their fixed point's: distances within
 *  a cloud round to 𝐵 bits of twice the larger radius, the most that keep squared sums over
 *  @p points² cells under 2⁶², and move each product by 16 × 2⁻ᴮ, and the gradient, cut at each of
 *  up to 32 steps to the bits the simplex sums, moves the loss by 1024 units of its last bit. */
NUMKONG_INLINE nk_error_bound_t nk_gromovwassersteins_error_bound(nk_dtype_t dtype, nk_size_t points) {
    nk_f64_t fixed_point = 0;
    if (dtype == nk_f16_k) {
        int cell_bits = 1;
        nk_u64_t const larger = points < 0x80000000ull ? (nk_u64_t)points : 0x80000000ull;
        nk_u64_t const cells = larger > 1 ? larger * larger - 1 : 1;
        while (cell_bits < 62 && (cells >> cell_bits)) ++cell_bits;
        int const distance_bits = (62 - cell_bits) / 2 < 24 ? (62 - cell_bits) / 2 : 24;
        int const solver_bits = 62 - cell_bits < 42 ? 62 - cell_bits : 42;
        fixed_point = 16.0 / (nk_f64_t)(1ull << distance_bits) + 1024.0 / (nk_f64_t)(1ull << solver_bits);
    }
    nk_error_bound_t const bound = {0,
                                    4 * (points * nk_shapes_sum_error_bound(dtype).magnitude +
                                         72 * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype))) +
                                        6 * nk_shapes_transport_tolerance_(dtype, points) + fixed_point,
                                    0};
    return bound;
}

/** Returns the error bound of superposed squared deviations relative to @p points × spread², before
 *  the root, which the caller takes as its own root or its ratio to the RMSD. */
NUMKONG_INLINE nk_error_bound_t nk_rmsds_error_bound(nk_dtype_t dtype, nk_size_t points) {
    nk_error_bound_t const bound = {0, (points + 16) * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype)),
                                    0};
    return bound;
}

/** Returns the error bound of a rotation entry, whose magnitude is at most 1: its rounding into
 *  F32, plus 32 roundings of the reduction type for the flip kinds, or 4096 for the SVD the
 *  transport kinds solve per pair. */
NUMKONG_INLINE nk_error_bound_t nk_shapes_rotation_error_bound(nk_dtype_t dtype, nk_kernel_kind_t kind) {
    int const flips = kind == nk_kernel_chamfers_packed_k || kind == nk_kernel_hausdorffs_packed_k;
    nk_error_bound_t const bound = {
        0,
        nk_rounding_error_bound(nk_f32_k) +
            (flips ? 32 : 4096) * nk_accumulation_error_bound(nk_shapes_reduction_dtype(dtype)),
        0};
    return bound;
}

/** Returns the distance dtype of the superposed RMSD kernels. */
NUMKONG_INLINE nk_dtype_t nk_rmsds_output_dtype(nk_dtype_t dtype) {
    switch (dtype) {
    case nk_f64_k: return nk_f64_k;
    case nk_f32_k: return nk_f64_k;
    case nk_f16_k: return nk_f32_k;
    default: return nk_dtype_unknown_k;
    }
}

/**
 *  @brief Finds the shape kernel of @p kind for @p dtype, from the best of @p capabilities.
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
NUMKONG_API nk_status_t nk_shapes_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                              nk_kernel_punned_t *kernel, nk_capability_t *capability);

#if defined(__cplusplus)
} // extern "C"
#endif

#if NUMKONG_HEADER_ONLY
#include "numkong/shapes/serial.h"      // `nk_chamfers_packed_f64_serial`
#include "numkong/shapes/neon.h"        // `nk_shapes_pack_f16_neon`
#include "numkong/shapes/neonfhm.h"     // `nk_chamfers_packed_f16_neonfhm`
#include "numkong/shapes/haswell.h"     // `nk_shapes_pack_f16_haswell`
#include "numkong/shapes/skylake.h"     // `nk_shapes_pack_f16_skylake`
#include "numkong/shapes/rvv.h"         // `nk_shapes_pack_f16_rvv`
#include "numkong/shapes/v128relaxed.h" // `nk_shapes_pack_f16_v128relaxed`
#include "numkong/shapes/powervsx.h"    // `nk_shapes_pack_f16_powervsx`

#if defined(__cplusplus)
extern "C" {
#endif

NUMKONG_API nk_status_t nk_shapes_pack_size_f16_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_unused_(offsets), nk_unused_(clouds), nk_unused_(capabilities);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f32_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_unused_(offsets), nk_unused_(clouds), nk_unused_(capabilities);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f16_best(nk_f16_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(points), nk_unused_(offsets), nk_unused_(clouds), nk_unused_(packed_host), nk_unused_(packed_device),
        nk_unused_(clouds_begin), nk_unused_(clouds_end), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f32_best(nk_f32_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(points), nk_unused_(offsets), nk_unused_(clouds), nk_unused_(packed_host), nk_unused_(packed_device),
        nk_unused_(clouds_begin), nk_unused_(clouds_end), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f16_best(nk_f16_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(points), nk_unused_(offsets), nk_unused_(clouds), nk_unused_(packed_host), nk_unused_(packed_device),
        nk_unused_(clouds_begin), nk_unused_(clouds_end), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f32_best(nk_f32_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(points), nk_unused_(offsets), nk_unused_(clouds), nk_unused_(packed_host), nk_unused_(packed_device),
        nk_unused_(clouds_begin), nk_unused_(clouds_end), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_packed_poses_f16_best(void const *packed_host, nk_size_t *points, nk_f32_t *centroids,
                                                        nk_f32_t *frames, nk_f32_t *scales, nk_f32_t *spreads,
                                                        nk_f32_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end) {
    nk_unused_(packed_host), nk_unused_(points), nk_unused_(centroids), nk_unused_(frames), nk_unused_(scales),
        nk_unused_(spreads), nk_unused_(max_radii), nk_unused_(clouds_begin), nk_unused_(clouds_end);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_packed_poses_f32_best(void const *packed_host, nk_size_t *points, nk_f64_t *centroids,
                                                        nk_f64_t *frames, nk_f64_t *scales, nk_f64_t *spreads,
                                                        nk_f64_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end) {
    nk_unused_(packed_host), nk_unused_(points), nk_unused_(centroids), nk_unused_(frames), nk_unused_(scales),
        nk_unused_(spreads), nk_unused_(max_radii), nk_unused_(clouds_begin), nk_unused_(clouds_end);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f16_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f16_t *points, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(packed_host), nk_unused_(packed_device), nk_unused_(index), nk_unused_(points), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f16_to_f32_best(void const *packed_host, void const *packed_device,
                                                         nk_size_t index, nk_f32_t *points,
                                                         nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(packed_host), nk_unused_(packed_device), nk_unused_(index), nk_unused_(points), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f32_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f32_t *points, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(packed_host), nk_unused_(packed_device), nk_unused_(index), nk_unused_(points), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f32_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(limit), nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(limit), nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f32_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(limit), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(limit), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f16_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f32_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_size_f64_best(nk_u32_t const *offsets, nk_size_t clouds,
                                                     nk_workspace_t *workspace, nk_capability_t capabilities) {
    nk_unused_(offsets), nk_unused_(clouds), nk_unused_(capabilities);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_f64_best(nk_f64_t const *points, nk_u32_t const *offsets, nk_size_t clouds,
                                                void *packed_host, void *packed_device, nk_size_t clouds_begin,
                                                nk_size_t clouds_end, nk_capability_t capabilities,
                                                nk_stream_t stream) {
    nk_unused_(points), nk_unused_(offsets), nk_unused_(clouds), nk_unused_(packed_host), nk_unused_(packed_device),
        nk_unused_(clouds_begin), nk_unused_(clouds_end), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_pack_normalized_f64_best(nk_f64_t const *points, nk_u32_t const *offsets,
                                                           nk_size_t clouds, void *packed_host, void *packed_device,
                                                           nk_size_t clouds_begin, nk_size_t clouds_end,
                                                           nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(points), nk_unused_(offsets), nk_unused_(clouds), nk_unused_(packed_host), nk_unused_(packed_device),
        nk_unused_(clouds_begin), nk_unused_(clouds_end), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_packed_poses_f64_best(void const *packed_host, nk_size_t *points, nk_f64_t *centroids,
                                                        nk_f64_t *frames, nk_f64_t *scales, nk_f64_t *spreads,
                                                        nk_f64_t *max_radii, nk_size_t clouds_begin,
                                                        nk_size_t clouds_end) {
    nk_unused_(packed_host), nk_unused_(points), nk_unused_(centroids), nk_unused_(frames), nk_unused_(scales),
        nk_unused_(spreads), nk_unused_(max_radii), nk_unused_(clouds_begin), nk_unused_(clouds_end);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_unpack_f64_best(void const *packed_host, void const *packed_device, nk_size_t index,
                                                  nk_f64_t *points, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(packed_host), nk_unused_(packed_device), nk_unused_(index), nk_unused_(points), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                    void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                    nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                    nk_f64_t const *limit, void *workspace, nk_size_t workspace_bytes,
                                                    nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(limit), nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_hausdorffs_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                      void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                      nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations,
                                                      nk_f64_t const *limit, nk_capability_t capabilities,
                                                      nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(limit), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_chamfers_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                              nk_workspace_t *workspace, nk_capability_t capabilities,
                                                              nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_workspace_f64_best(nk_size_t row_points,
                                                                           nk_size_t column_points,
                                                                           nk_workspace_t *workspace,
                                                                           nk_capability_t capabilities,
                                                                           nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                                        nk_workspace_t *workspace,
                                                                        nk_capability_t capabilities,
                                                                        nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_wassersteinprocrustes_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_gromovwassersteins_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f64_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f32_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f64_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_rmsds_packed_f16_best(void const *a_host, void const *a_device, void const *b_host,
                                                 void const *b_device, nk_f32_t *results, nk_size_t results_stride,
                                                 nk_size_t rows_begin, nk_size_t rows_end, nk_capability_t capabilities,
                                                 nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f64_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f64_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f32_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f32_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f64_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_workspace_f16_best(nk_size_t row_points, nk_size_t column_points,
                                                                       nk_workspace_t *workspace,
                                                                       nk_capability_t capabilities,
                                                                       nk_stream_t stream) {
    nk_unused_(row_points), nk_unused_(column_points), nk_unused_(workspace), nk_unused_(capabilities),
        nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_warpingprocrustes_packed_f16_best(
    void const *a_host, void const *a_device, void const *b_host, void const *b_device, nk_f32_t *results,
    nk_size_t results_stride, nk_size_t rows_begin, nk_size_t rows_end, nk_f32_t *rotations, void *workspace,
    nk_size_t workspace_bytes, nk_capability_t capabilities, nk_stream_t stream) {
    nk_unused_(a_host), nk_unused_(a_device), nk_unused_(b_host), nk_unused_(b_device), nk_unused_(results),
        nk_unused_(results_stride), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(rotations),
        nk_unused_(workspace), nk_unused_(workspace_bytes), nk_unused_(capabilities), nk_unused_(stream);
    return nk_missing_library_k;
}

NUMKONG_API nk_status_t nk_shapes_find_kernel(nk_kernel_kind_t kind, nk_dtype_t dtype, nk_capability_t capabilities,
                                              nk_kernel_punned_t *kernel, nk_capability_t *capability) {
    nk_unused_(kind), nk_unused_(dtype), nk_unused_(capabilities);
    *kernel = (nk_kernel_punned_t)NUMKONG_NULL, *capability = 0;
    return nk_missing_library_k;
}

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // NUMKONG_HEADER_ONLY

#endif // NUMKONG_SHAPES_H
