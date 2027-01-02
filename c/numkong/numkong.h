/**
 *  @file c/numkong/numkong.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SIMD-accelerated Similarity Measures and Distance Functions.
 *
 *  Umbrella header that includes all domain-specific kernel headers and the runtime capability
 *  detection infrastructure. Every function they declare trusts its caller: passing a handle,
 *  pointer or size of the wrong kind, device or lifetime is undefined behavior.
 */

#ifndef NUMKONG_NUMKONG_H
#define NUMKONG_NUMKONG_H

#include "numkong/capabilities.h" // `nk_find_kernel_punned`
#include "numkong/memory.h"       // `nk_allocator_init_unified_best`
#include "numkong/scalar.h"       // `nk_f32_sqrt_best`
#include "numkong/cast.h"         // `nk_cast_best`
#include "numkong/set.h"          // `nk_hamming_u1_best`
#include "numkong/curved.h"       // `nk_bilinear_f64_best`
#include "numkong/dot.h"          // `nk_dot_f32_best`
#include "numkong/dots.h"         // `nk_dots_pack_size_bf16_best`
#include "numkong/each.h"         // `nk_each_scale_f64_best`
#include "numkong/geospatial.h"   // `nk_haversines_packed_f64_best`
#include "numkong/probability.h"  // `nk_kullbackleibler_f16_best`
#include "numkong/reduce.h"       // `nk_reduce_moments_f64_best`
#include "numkong/sets.h"         // `nk_hammings_packed_u1_best`
#include "numkong/shapes.h"       // `nk_hausdorffs_packed_f64_best`
#include "numkong/alignments.h"   // `nk_warping_f64_best`
#include "numkong/sparse.h"       // `nk_sparse_intersect_u16_best`
#include "numkong/spatial.h"      // `nk_euclidean_f64_best`
#include "numkong/spatials.h"     // `nk_angulars_packed_f32_best`
#include "numkong/maxsim.h"       // `nk_maxsim_packed_f32_best`
#include "numkong/attention.h"    // `nk_attention_packed_bf16_best`
#include "numkong/trigonometry.h" // `nk_trig_sin_f64_best`
#include "numkong/random.h"       // `nk_random_seed`

#if defined(__cplusplus)
extern "C" {
#endif

/** The major version of the linked library, for a loader to compare with the one it expects. */
NUMKONG_API int nk_version_major(void);

/** The minor version of the linked library. */
NUMKONG_API int nk_version_minor(void);

/** The patch version of the linked library. */
NUMKONG_API int nk_version_patch(void);

#if NUMKONG_HEADER_ONLY
NUMKONG_API int nk_version_major(void) { return NUMKONG_VERSION_MAJOR; }
NUMKONG_API int nk_version_minor(void) { return NUMKONG_VERSION_MINOR; }
NUMKONG_API int nk_version_patch(void) { return NUMKONG_VERSION_PATCH; }
#endif // NUMKONG_HEADER_ONLY

/** Returns the output dtype for a given metric kind and input dtype. */
NUMKONG_CONSTEXPR nk_dtype_t nk_kernel_output_dtype(nk_kernel_kind_t kind, nk_dtype_t input) {
    switch (kind) {
    case nk_kernel_dot_k:
    case nk_kernel_vdot_k:
    case nk_kernel_dots_packed_k:
    case nk_kernel_dots_symmetric_k: return nk_dot_output_dtype(input);
    case nk_kernel_dots_packed_gradients_k:
        return input == nk_bf16_k || input == nk_f16_k ? nk_f32_k : nk_dtype_unknown_k;
    case nk_kernel_angular_k:
    case nk_kernel_angulars_packed_k:
    case nk_kernel_angulars_symmetric_k: return nk_angular_output_dtype(input);
    case nk_kernel_euclidean_k:
    case nk_kernel_euclideans_packed_k:
    case nk_kernel_euclideans_symmetric_k: return nk_euclidean_output_dtype(input);
    case nk_kernel_sqeuclidean_k: return nk_sqeuclidean_output_dtype(input);
    case nk_kernel_bilinear_k: return nk_bilinear_output_dtype(input);
    case nk_kernel_mahalanobis_k: return nk_mahalanobis_output_dtype(input);
    case nk_kernel_hamming_k:
    case nk_kernel_hammings_packed_k:
    case nk_kernel_hammings_symmetric_k: return nk_hamming_output_dtype(input);
    case nk_kernel_jaccard_k:
    case nk_kernel_jaccards_packed_k:
    case nk_kernel_jaccards_symmetric_k: return nk_jaccard_output_dtype(input);
    case nk_kernel_sqeuclideans3d_k: return nk_sqeuclideans3d_output_dtype(input);
    case nk_kernel_haversines_packed_k:
    case nk_kernel_vincentys_packed_k: return nk_geodesics_output_dtype(input);
    case nk_kernel_terrain_heights_packed_k:
    case nk_kernel_clearances_packed_k: return nk_clearances_output_dtype(input);
    case nk_kernel_kullbackleibler_k:
    case nk_kernel_jensenshannon_k: return nk_probability_output_dtype(input);
    case nk_kernel_sparse_dot_k: return nk_sparse_dot_output_dtype(input);
    case nk_kernel_maxsim_packed_k: return nk_maxsim_output_dtype(input);
    case nk_kernel_chamfers_packed_k:
    case nk_kernel_hausdorffs_packed_k:
    case nk_kernel_wassersteinprocrustes_packed_k:
    case nk_kernel_gromovwassersteins_packed_k: return nk_shapes_output_dtype(input);
    case nk_kernel_rmsds_packed_k: return nk_rmsds_output_dtype(input);
    case nk_kernel_warpingprocrustes_packed_k: return nk_shapes_output_dtype(input);
    case nk_kernel_alignment_k:
    case nk_kernel_warping_k:
    case nk_kernel_superposition_k: return nk_alignments_output_dtype(input);
    case nk_kernel_attention_packed_k:
    case nk_kernel_attention_packed_gradients_k: return nk_attention_output_dtype(input);
    default: return nk_dtype_unknown_k;
    }
}

/** Whether swapping the two inputs of @p kind leaves its result unchanged. */
NUMKONG_CONSTEXPR int nk_kernel_is_commutative(nk_kernel_kind_t kind) {
    switch (kind) {
    case nk_kernel_kullbackleibler_k: return 0;
    case nk_kernel_vdot_k: return 0;
    case nk_kernel_bilinear_k: return 0;
    default: return 1;
    }
}

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_NUMKONG_H
