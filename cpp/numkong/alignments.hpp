/**
 *  @file cpp/numkong/alignments.hpp
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief C++ bindings for alignments, dynamic time warping and superpositions of ordered chains.
 *
 *  Every wrapper dispatches to the best C kernel of the capabilities it is given.
 *
 *  @code{.cpp}
 *  auto [workspace, status] = nk::warping_workspace<nk::f64_t>(rows, columns);
 *  nk::f64_t result;
 *  nk_size_t count = 0;
 *  status = nk::warping(costs, {}, {}, path_rows, path_columns, count, result, scratch);
 *  @endcode
 */
#ifndef NUMKONG_ALIGNMENTS_HPP
#define NUMKONG_ALIGNMENTS_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`

#include "numkong/alignments.h" // `nk_alignment_workspace_f64_best`
#include "numkong/tensor.hpp"   // `size`
#include "numkong/types.hpp"   // `f64_t`, `f32_t`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

/** The input types the alignment kinds read: @c f64_t and @c f32_t. */
template <typename value_type_>
concept an_alignments_dtype = std::is_same_v<value_type_, f64_t> || std::is_same_v<value_type_, f32_t>;

/**
 *  @brief The workspace record of @c alignment for a @p rows × @p columns matrix.
 *  @param[in] rows The number of rows.
 *  @param[in] columns The number of columns.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <an_alignments_dtype value_type_>
expected<nk_workspace_t> alignment_workspace(std::size_t rows, std::size_t columns,
                                             nk_capability_t capabilities = default_capabilities(),
                                             nk_stream_t stream = nullptr) noexcept {
    auto const call = [rows, columns, capabilities, stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(rows, columns, &workspace, capabilities, stream));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_alignment_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_alignment_workspace_f32_best);
    else static_assert(false, "nk_alignment_workspace has no kernel for this dtype");
}

/**
 *  @brief The workspace record of @c warping for a @p rows × @p columns matrix.
 *  @param[in] rows The number of rows.
 *  @param[in] columns The number of columns.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <an_alignments_dtype value_type_>
expected<nk_workspace_t> warping_workspace(std::size_t rows, std::size_t columns,
                                           nk_capability_t capabilities = default_capabilities(),
                                           nk_stream_t stream = nullptr) noexcept {
    auto const call = [rows, columns, capabilities, stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(rows, columns, &workspace, capabilities, stream));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_warping_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_warping_workspace_f32_best);
    else static_assert(false, "nk_warping_workspace has no kernel for this dtype");
}

/**
 *  @brief Semiglobal affine-gap alignment of a similarity matrix, as @c nk_alignment_f64_best.
 *  @param[in] similarities The @b [rows,columns] scores.
 *  @param[in] band_begins Empty, or each row's first visited column.
 *  @param[in] band_ends Empty, or each row's end of visited columns.
 *  @param[in] gap_open The cost of a gap's first step.
 *  @param[in] gap_extend The cost of each further step of a gap.
 *  @param[out] path_rows The rows of the matched pairs.
 *  @param[out] path_columns The columns of the matched pairs.
 *      Both path spans need room for the sum of the input extents.
 *  @param[out] path_count The number of matched pairs written to @p path_rows and @p path_columns.
 *  @param[out] result The alignment score.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c alignment_workspace record accepts.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <an_alignments_dtype value_type_>
status_t alignment(matrix_view<value_type_> similarities, vector_view<nk_u32_t> band_begins,
                   vector_view<nk_u32_t> band_ends, f64_t gap_open, f64_t gap_extend, vector_span<nk_u32_t> path_rows,
                   vector_span<nk_u32_t> path_columns, nk_size_t &path_count, f64_t &result,
                   std::span<byte_t> workspace, nk_capability_t capabilities = default_capabilities(),
                   nk_stream_t stream = nullptr) noexcept {
    if (!is_row_major(similarities) || !path_rows.is_contiguous() || !path_columns.is_contiguous() ||
        band_begins.size() != band_ends.size() ||
        (!band_begins.empty() &&
         (band_begins.size() != similarities.extent(0) || !band_begins.is_contiguous() || !band_ends.is_contiguous())))
        return status_t::unexpected_dimensions_k;
    auto const call = [&similarities, &band_begins, &band_ends, &gap_open, &gap_extend, &path_rows, &path_columns,
                       &path_count, &result, &workspace, capabilities, stream](auto kernel) {
        return static_cast<status_t>(
            kernel(similarities.raw_values_data(), similarities.extent(0), similarities.extent(1),
                   similarities.stride_bytes(0), band_begins.empty() ? nullptr : band_begins.data(),
                   band_ends.empty() ? nullptr : band_ends.data(), gap_open.raw_, gap_extend.raw_, path_rows.data(),
                   path_columns.data(), min_of(path_rows.size(), path_columns.size()), &path_count, &result.raw_,
                   workspace.data(), workspace.size(), capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_alignment_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_alignment_f32_best);
    else static_assert(false, "nk_alignment has no kernel for this dtype");
}

/**
 *  @brief Anchored dynamic time warping of a cost matrix, as @c nk_warping_f64_best.
 *  @param[in] costs The @b [rows,columns] costs.
 *  @param[in] band_begins Empty, or each row's first visited column.
 *  @param[in] band_ends Empty, or each row's end of visited columns.
 *  @param[out] path_rows The rows of the warping path's cells.
 *  @param[out] path_columns The columns of the warping path's cells.
 *      Both path spans need room for the sum of the input extents.
 *  @param[out] path_count The number of cells written to @p path_rows and @p path_columns.
 *  @param[out] result The warping cost, +∞ when the bands leave the last cell unreachable.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c warping_workspace record accepts.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <an_alignments_dtype value_type_>
status_t warping(matrix_view<value_type_> costs, vector_view<nk_u32_t> band_begins, vector_view<nk_u32_t> band_ends,
                 vector_span<nk_u32_t> path_rows, vector_span<nk_u32_t> path_columns, nk_size_t &path_count,
                 f64_t &result, std::span<byte_t> workspace, nk_capability_t capabilities = default_capabilities(),
                 nk_stream_t stream = nullptr) noexcept {
    if (!is_row_major(costs) || !path_rows.is_contiguous() || !path_columns.is_contiguous() ||
        band_begins.size() != band_ends.size() ||
        (!band_begins.empty() &&
         (band_begins.size() != costs.extent(0) || !band_begins.is_contiguous() || !band_ends.is_contiguous())))
        return status_t::unexpected_dimensions_k;
    auto const call = [&costs, &band_begins, &band_ends, &path_rows, &path_columns, &path_count, &result, &workspace,
                       capabilities, stream](auto kernel) {
        return static_cast<status_t>(
            kernel(costs.raw_values_data(), costs.extent(0), costs.extent(1), costs.stride_bytes(0),
                   band_begins.empty() ? nullptr : band_begins.data(), band_ends.empty() ? nullptr : band_ends.data(),
                   path_rows.data(), path_columns.data(), min_of(path_rows.size(), path_columns.size()), &path_count,
                   &result.raw_, workspace.data(), workspace.size(), capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_warping_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_warping_f32_best);
    else static_assert(false, "nk_warping has no kernel for this dtype");
}

/**
 *  @brief The proper rigid fit taking the paired @p a_points onto @p b_points, as
 *      @c nk_superposition_f64_best: b ≈ rotation × a + translation.
 *  @param[in] a_points The @b [a_count,3] moving points.
 *  @param[in] b_points The @b [b_count,3] target points.
 *  @param[in] pairs_a The moving point of each pair.
 *  @param[in] pairs_b The target point of each pair.
 *  @param[out] rotation The row-major 3 × 3 rotation.
 *  @param[out] translation The 3 translation coordinates.
 *  @param[out] rmsd The root mean squared distance of the fitted pairs.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <an_alignments_dtype value_type_>
status_t superposition(matrix_view<value_type_> a_points, matrix_view<value_type_> b_points,
                       vector_view<nk_u32_t> pairs_a, vector_view<nk_u32_t> pairs_b, matrix_span<f64_t> rotation,
                       vector_span<f64_t> translation, f64_t &rmsd,
                       nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    if (a_points.rank() != 2 || b_points.rank() != 2 || a_points.extent(1) != 3 || b_points.extent(1) != 3 ||
        !a_points.is_contiguous() || !b_points.is_contiguous() || pairs_a.size() != pairs_b.size() ||
        (!pairs_a.empty() && (!pairs_a.is_contiguous() || !pairs_b.is_contiguous())) || rotation.rank() != 2 ||
        rotation.extent(0) != 3 || rotation.extent(1) != 3 || !rotation.is_contiguous() || translation.size() != 3 ||
        !translation.is_contiguous())
        return status_t::unexpected_dimensions_k;
    auto const call = [&a_points, &b_points, &pairs_a, &pairs_b, &rotation, &translation, &rmsd, capabilities,
                       stream](auto kernel) {
        return static_cast<status_t>(kernel(a_points.raw_values_data(), a_points.extent(0), b_points.raw_values_data(),
                                            b_points.extent(0), pairs_a.data(), pairs_b.data(), pairs_a.size(),
                                            rotation.raw_values_data(), translation.raw_values_data(), &rmsd.raw_,
                                            capabilities, stream));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_superposition_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_superposition_f32_best);
    else static_assert(false, "nk_superposition has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_ALIGNMENTS_HPP
