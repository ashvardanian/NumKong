/**
 *  @file cpp/numkong/alignments.hpp
 *  @author Ash Vardanian
 *  @date November 30, 2026
 *  @brief C++ bindings for alignments, dynamic time warping and superpositions of ordered chains.
 *
 *  Every wrapper dispatches to the best C kernel of the capabilities it is given.
 *
 *  @code{.cpp}
 *  auto [record, status] = nk::warping_workspace<nk::f64_t>(rows, columns);
 *  nk::f64_t result;
 *  nk_size_t count = 0;
 *  status = nk::warping<nk::f64_t>(costs, rows, columns, columns * sizeof(nk::f64_t), nullptr, nullptr, path_rows,
 *                              path_columns, rows + columns, &count, &result, workspace);
 *  @endcode
 */
#ifndef NUMKONG_ALIGNMENTS_HPP
#define NUMKONG_ALIGNMENTS_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::byte`

#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`

#include "numkong/alignments.h"
#include "numkong/types.hpp"   // `f64_t`, `f32_t`
#include "numkong/devices.hpp" // `default_capabilities`

namespace ashvardanian::numkong {

/** The input types the alignment kinds read: @c f64_t and @c f32_t. */
template <typename in_type_>
concept an_alignments_dtype = std::is_same_v<in_type_, f64_t> || std::is_same_v<in_type_, f32_t>;

/**
 *  @brief The workspace record of @c alignment and @c warping between @p rows and @p columns.
 *  @param[in] capabilities Capabilities to pick from.
 *  @param[in] stream Null on the CPU, or the stream of the device @p capabilities describes.
 */
template <an_alignments_dtype in_type_>
expected<nk_workspace_t> alignment_workspace(std::size_t rows, std::size_t columns,
                                             nk_capability_t capabilities = default_capabilities(),
                                             nk_stream_t stream = nullptr) noexcept {
    nk_workspace_t workspace {};
    nk_status_t status;
    if constexpr (std::is_same_v<in_type_, f64_t>)
        status = nk_alignment_workspace_f64_best(rows, columns, &workspace, capabilities, stream);
    else status = nk_alignment_workspace_f32_best(rows, columns, &workspace, capabilities, stream);
    return {workspace, static_cast<status_t>(status)};
}

/** @copydoc alignment_workspace */
template <an_alignments_dtype in_type_>
expected<nk_workspace_t> warping_workspace(std::size_t rows, std::size_t columns,
                                           nk_capability_t capabilities = default_capabilities(),
                                           nk_stream_t stream = nullptr) noexcept {
    nk_workspace_t workspace {};
    nk_status_t status;
    if constexpr (std::is_same_v<in_type_, f64_t>)
        status = nk_warping_workspace_f64_best(rows, columns, &workspace, capabilities, stream);
    else status = nk_warping_workspace_f32_best(rows, columns, &workspace, capabilities, stream);
    return {workspace, static_cast<status_t>(status)};
}

/**
 *  @brief Semiglobal affine-gap alignment of a similarity matrix, as @c nk_alignment_f64_best.
 *  @param[out] path_count The number of matched pairs written to @p path_rows and @p path_columns.
 *  @param[out] result The alignment score.
 *  @param[in,out] workspace Scratch of the record's bytes, or more.
 */
template <an_alignments_dtype in_type_>
status_t alignment(in_type_ const *similarities, std::size_t rows, std::size_t columns, std::size_t similarities_stride,
                   nk_u32_t const *band_begins, nk_u32_t const *band_ends, f64_t gap_open, f64_t gap_extend,
                   nk_u32_t *path_rows, nk_u32_t *path_columns, std::size_t path_capacity, nk_size_t *path_count,
                   f64_t *result, std::span<std::byte> workspace, nk_capability_t capabilities = default_capabilities(),
                   nk_stream_t stream = nullptr) noexcept {
    nk_status_t status;
    if constexpr (std::is_same_v<in_type_, f64_t>)
        status = nk_alignment_f64_best(&similarities->raw_, rows, columns, similarities_stride, band_begins, band_ends,
                                       gap_open.raw_, gap_extend.raw_, path_rows, path_columns, path_capacity,
                                       path_count, &result->raw_, workspace.data(), workspace.size(), capabilities,
                                       stream);
    else
        status = nk_alignment_f32_best(&similarities->raw_, rows, columns, similarities_stride, band_begins, band_ends,
                                       gap_open.raw_, gap_extend.raw_, path_rows, path_columns, path_capacity,
                                       path_count, &result->raw_, workspace.data(), workspace.size(), capabilities,
                                       stream);
    return static_cast<status_t>(status);
}

/**
 *  @brief Anchored dynamic time warping of a cost matrix, as @c nk_warping_f64_best.
 *  @param[out] path_count The number of cells written to @p path_rows and @p path_columns.
 *  @param[out] result The warping cost, +∞ when the bands leave the last cell unreachable.
 *  @param[in,out] workspace Scratch of the record's bytes, or more.
 */
template <an_alignments_dtype in_type_>
status_t warping(in_type_ const *costs, std::size_t rows, std::size_t columns, std::size_t costs_stride,
                 nk_u32_t const *band_begins, nk_u32_t const *band_ends, nk_u32_t *path_rows, nk_u32_t *path_columns,
                 std::size_t path_capacity, nk_size_t *path_count, f64_t *result, std::span<std::byte> workspace,
                 nk_capability_t capabilities = default_capabilities(), nk_stream_t stream = nullptr) noexcept {
    nk_status_t status;
    if constexpr (std::is_same_v<in_type_, f64_t>)
        status = nk_warping_f64_best(&costs->raw_, rows, columns, costs_stride, band_begins, band_ends, path_rows,
                                     path_columns, path_capacity, path_count, &result->raw_, workspace.data(),
                                     workspace.size(), capabilities, stream);
    else
        status = nk_warping_f32_best(&costs->raw_, rows, columns, costs_stride, band_begins, band_ends, path_rows,
                                     path_columns, path_capacity, path_count, &result->raw_, workspace.data(),
                                     workspace.size(), capabilities, stream);
    return static_cast<status_t>(status);
}

/**
 *  @brief The proper rigid fit taking the paired @p a_points onto @p b_points, as
 *      @c nk_superposition_f64_best: b ≈ rotation × a + translation.
 *  @param[out] rotation The row-major 3 × 3 rotation.
 *  @param[out] translation The 3 translation coordinates.
 *  @param[out] rmsd The root mean squared distance of the fitted pairs.
 */
template <an_alignments_dtype in_type_>
status_t superposition(in_type_ const *a_points, std::size_t a_count, in_type_ const *b_points, std::size_t b_count,
                       nk_u32_t const *pairs_a, nk_u32_t const *pairs_b, std::size_t pairs, f64_t *rotation,
                       f64_t *translation, f64_t *rmsd, nk_capability_t capabilities = default_capabilities(),
                       nk_stream_t stream = nullptr) noexcept {
    if constexpr (std::is_same_v<in_type_, f64_t>)
        return static_cast<status_t>(nk_superposition_f64_best(&a_points->raw_, a_count, &b_points->raw_, b_count,
                                                               pairs_a, pairs_b, pairs, &rotation->raw_,
                                                               &translation->raw_, &rmsd->raw_, capabilities, stream));
    else
        return static_cast<status_t>(nk_superposition_f32_best(&a_points->raw_, a_count, &b_points->raw_, b_count,
                                                               pairs_a, pairs_b, pairs, &rotation->raw_,
                                                               &translation->raw_, &rmsd->raw_, capabilities, stream));
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_ALIGNMENTS_HPP
