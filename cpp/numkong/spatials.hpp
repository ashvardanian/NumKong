/**
 *  @file cpp/numkong/spatials.hpp
 *  @author Ash Vardanian
 *  @date March 6, 2026
 *  @brief C++ wrappers for SIMD-accelerated batched spatial distance matrices.
 */
#ifndef NUMKONG_SPATIALS_HPP
#define NUMKONG_SPATIALS_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`

#include "numkong/spatials.h" // `nk_angulars_packed_workspace_f32_best`

#include "numkong/dots.hpp" // `dots_packed_matrix`
#include "numkong/tensor.hpp"  // `extent`
#include "numkong/types.hpp"   // `f64_t`
#include "numkong/devices.hpp" // `stream`

namespace ashvardanian::numkong {

/** Reports the scratch @c angulars_symmetric accepts for the result rows from @p rows_begin up to
 *  @p rows_end, clamped to @p vector_count, all zero when it never takes any. */
template <a_numeric_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> angulars_symmetric_workspace(std::size_t vector_count, std::size_t depth,
                                                      std::size_t rows_begin, std::size_t rows_end,
                                                      stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, rows_begin, rows_end, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(vector_count, depth, rows_begin, rows_end, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_angulars_symmetric_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_angulars_symmetric_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_angulars_symmetric_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_angulars_symmetric_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_angulars_symmetric_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_angulars_symmetric_workspace_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_angulars_symmetric_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_angulars_symmetric_workspace_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_angulars_symmetric_workspace_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_angulars_symmetric_workspace_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_angulars_symmetric_workspace_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_angulars_symmetric_workspace_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_angulars_symmetric_workspace_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_angulars_symmetric_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_angulars_symmetric_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_angulars_symmetric_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_angulars_symmetric_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_angulars_symmetric_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_angulars_symmetric_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_angulars_symmetric_workspace has no kernel for this dtype");
}

/** Reports the scratch @c euclideans_symmetric accepts, as @c angulars_symmetric_workspace does. */
template <a_numeric_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> euclideans_symmetric_workspace(std::size_t vector_count, std::size_t depth,
                                                        std::size_t rows_begin, std::size_t rows_end,
                                                        stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, rows_begin, rows_end, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(vector_count, depth, rows_begin, rows_end, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_euclideans_symmetric_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_euclideans_symmetric_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_euclideans_symmetric_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_euclideans_symmetric_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_euclideans_symmetric_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_euclideans_symmetric_workspace_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_euclideans_symmetric_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_euclideans_symmetric_workspace_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_euclideans_symmetric_workspace_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_euclideans_symmetric_workspace_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_euclideans_symmetric_workspace_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_euclideans_symmetric_workspace_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_euclideans_symmetric_workspace_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_euclideans_symmetric_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_euclideans_symmetric_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_euclideans_symmetric_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_euclideans_symmetric_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_euclideans_symmetric_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_euclideans_symmetric_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_euclideans_symmetric_workspace has no kernel for this dtype");
}

/** Reports the scratch @c angulars_packed accepts, all zero when it never takes any. */
template <a_numeric_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> angulars_packed_workspace(std::size_t rows, std::size_t columns, std::size_t depth,
                                                   stream<vendor_> const &stream = {}) noexcept {
    auto const call = [rows, columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(rows, columns, depth, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_angulars_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_angulars_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_angulars_packed_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_angulars_packed_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_angulars_packed_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_angulars_packed_workspace_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_angulars_packed_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_angulars_packed_workspace_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_angulars_packed_workspace_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_angulars_packed_workspace_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_angulars_packed_workspace_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_angulars_packed_workspace_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_angulars_packed_workspace_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_angulars_packed_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_angulars_packed_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_angulars_packed_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_angulars_packed_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_angulars_packed_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_angulars_packed_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_angulars_packed_workspace has no kernel for this dtype");
}

/** Reports the scratch @c euclideans_packed accepts, all zero when it never takes any. */
template <a_numeric_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> euclideans_packed_workspace(std::size_t rows, std::size_t columns, std::size_t depth,
                                                     stream<vendor_> const &stream = {}) noexcept {
    auto const call = [rows, columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(rows, columns, depth, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_euclideans_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_euclideans_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_euclideans_packed_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_euclideans_packed_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_euclideans_packed_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_euclideans_packed_workspace_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_euclideans_packed_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_euclideans_packed_workspace_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_euclideans_packed_workspace_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_euclideans_packed_workspace_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_euclideans_packed_workspace_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_euclideans_packed_workspace_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_euclideans_packed_workspace_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_euclideans_packed_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_euclideans_packed_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_euclideans_packed_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_euclideans_packed_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_euclideans_packed_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_euclideans_packed_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_euclideans_packed_workspace has no kernel for this dtype");
}

#pragma region Symmetric

/**
 *  @brief Symmetric angular distances: C[i,j] = angular(A[i], A[j]).
 *  @param[in] input Matrix A of shape @b [vectors,depth], with contiguous rows.
 *  @param[out] output Square matrix C over the rows of @p input.
 *  @param[in] rows_begin First row of C to compute.
 *  @param[in] rows_end Row of C after the last to compute, clamped to the row count.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c angulars_symmetric_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k unless the output is square over the input rows.
 *
 *  Writes the upper triangle of rows from @p rows_begin up to @p rows_end, leaving other cells as
 *  they are. Block-scaled inputs use a @c block_scaled_tensor_view as for @c dots_pack.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, typename input_matrix_, a_numeric_dtype value_type_ = dtype_of<input_matrix_, dtype_>,
          a_mutable_matrix_of<typename value_type_::angular_result_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_tensor_operand_of<input_matrix_, value_type_>
status_t angulars_symmetric(input_matrix_ const &input_operand, output_matrix_ &&output, std::size_t rows_begin,
                            std::size_t rows_end, std::span<byte_t> workspace,
                            stream<vendor_> const &stream = {}) noexcept {
    auto const [input, input_status] = view_of<value_type_, 2>(input_operand);
    if (failed(input_status)) return input_status;
    if (input.rank() != 2 || !input.is_packed() || !is_row_major(output) || output.extent(0) != input.extent(0) ||
        output.extent(1) != input.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&input, &output, rows_begin, rows_end, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(input.raw_values_data(), input.extent(0), input.extent(1),
                                            input.stride_bytes(0), output.raw_values_data(), output.stride_bytes(0),
                                            rows_begin, rows_end, workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_angulars_symmetric_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_angulars_symmetric_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_angulars_symmetric_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_angulars_symmetric_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_angulars_symmetric_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_angulars_symmetric_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_angulars_symmetric_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_angulars_symmetric_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_angulars_symmetric_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_angulars_symmetric_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_angulars_symmetric_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_angulars_symmetric_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_angulars_symmetric_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_angulars_symmetric_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_angulars_symmetric_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_angulars_symmetric_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_angulars_symmetric_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_angulars_symmetric_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_angulars_symmetric_mxfp8e5m2_best);
    else static_assert(false, "nk_angulars_symmetric has no kernel for this dtype");
}

/**
 *  @brief Symmetric Euclidean distances: C[i,j] = euclidean(A[i], A[j]).
 *  @param[in] input Matrix A of shape @b [vectors,depth], with contiguous rows.
 *  @param[out] output Square matrix C over the rows of @p input.
 *  @param[in] rows_begin First row of C to compute.
 *  @param[in] rows_end Row of C after the last to compute, clamped to the row count.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c euclideans_symmetric_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k unless the output is square over the input rows.
 *
 *  Writes the upper triangle of rows from @p rows_begin up to @p rows_end, leaving other cells as
 *  they are. Block-scaled inputs use a @c block_scaled_tensor_view as for @c dots_pack.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, typename input_matrix_, a_numeric_dtype value_type_ = dtype_of<input_matrix_, dtype_>,
          a_mutable_matrix_of<typename value_type_::euclidean_result_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_tensor_operand_of<input_matrix_, value_type_>
status_t euclideans_symmetric(input_matrix_ const &input_operand, output_matrix_ &&output, std::size_t rows_begin,
                              std::size_t rows_end, std::span<byte_t> workspace,
                              stream<vendor_> const &stream = {}) noexcept {
    auto const [input, input_status] = view_of<value_type_, 2>(input_operand);
    if (failed(input_status)) return input_status;
    if (input.rank() != 2 || !input.is_packed() || !is_row_major(output) || output.extent(0) != input.extent(0) ||
        output.extent(1) != input.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&input, &output, rows_begin, rows_end, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(input.raw_values_data(), input.extent(0), input.extent(1),
                                            input.stride_bytes(0), output.raw_values_data(), output.stride_bytes(0),
                                            rows_begin, rows_end, workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_euclideans_symmetric_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_euclideans_symmetric_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_euclideans_symmetric_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_euclideans_symmetric_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_euclideans_symmetric_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_euclideans_symmetric_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_euclideans_symmetric_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_euclideans_symmetric_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_euclideans_symmetric_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_euclideans_symmetric_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_euclideans_symmetric_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_euclideans_symmetric_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_euclideans_symmetric_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_euclideans_symmetric_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_euclideans_symmetric_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_euclideans_symmetric_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_euclideans_symmetric_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_euclideans_symmetric_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_euclideans_symmetric_mxfp8e5m2_best);
    else static_assert(false, "nk_euclideans_symmetric has no kernel for this dtype");
}

#pragma endregion Symmetric

#pragma region Packed

/**
 *  @brief Packed angular distances: C[i,j] = angular(A[i], B[j]), with B packed.
 *  @param[in] a Matrix A of shape @b [rows,depth], with contiguous rows.
 *  @param[in] packed_b The right operand, packed by @c dots_pack for the device of @p stream.
 *  @param[out] c Output matrix C of shape @b [rows,columns].
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c angulars_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the views disagree and @c missing_kernel_k for a pack of
 *      another device's capabilities; the kernel refuses a pack of another shape on the CPU, and a
 *      GPU launch trusts it.
 */
template <a_numeric_dtype value_type_, typename packed_allocator_type_, a_tensor_operand_of<value_type_> input_matrix_,
          a_mutable_matrix_of<typename value_type_::angular_result_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<packed_allocator_type_>())
status_t angulars_packed(input_matrix_ const &a_operand,
                         dots_packed_matrix<value_type_, packed_allocator_type_> const &packed_b, output_matrix_ &&c,
                         std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    auto const [a, a_status] = view_of<value_type_, 2>(a_operand);
    if (failed(a_status)) return a_status;
    if (packed_b.empty() || a.rank() != 2 || !a.is_packed() || !is_row_major(c) || c.extent(0) != a.extent(0))
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(packed_b.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    auto const call = [&a, &packed_b, &c, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(a.raw_values_data(), packed_b.data(), c.raw_values_data(), a.extent(0),
                                            c.extent(1), a.extent(1), a.stride_bytes(0), c.stride_bytes(0),
                                            workspace.data(), workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_angulars_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_angulars_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_angulars_packed_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_angulars_packed_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_angulars_packed_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_angulars_packed_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_angulars_packed_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_angulars_packed_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_angulars_packed_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_angulars_packed_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_angulars_packed_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_angulars_packed_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_angulars_packed_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_angulars_packed_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_angulars_packed_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_angulars_packed_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_angulars_packed_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_angulars_packed_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_angulars_packed_mxfp8e5m2_best);
    else static_assert(false, "nk_angulars_packed has no kernel for this dtype");
}

/**
 *  @brief Packed Euclidean distances: C[i,j] = euclidean(A[i], B[j]), with B packed.
 *  @param[in] a Matrix A of shape @b [rows,depth], with contiguous rows.
 *  @param[in] packed_b The right operand, packed by @c dots_pack for the device of @p stream.
 *  @param[out] c Output matrix C of shape @b [rows,columns].
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c euclideans_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the views disagree and @c missing_kernel_k for a pack of
 *      another device's capabilities; the kernel refuses a pack of another shape on the CPU, and a
 *      GPU launch trusts it.
 */
template <a_numeric_dtype value_type_, typename packed_allocator_type_, a_tensor_operand_of<value_type_> input_matrix_,
          a_mutable_matrix_of<typename value_type_::euclidean_result_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<packed_allocator_type_>())
status_t euclideans_packed(input_matrix_ const &a_operand,
                           dots_packed_matrix<value_type_, packed_allocator_type_> const &packed_b, output_matrix_ &&c,
                           std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    auto const [a, a_status] = view_of<value_type_, 2>(a_operand);
    if (failed(a_status)) return a_status;
    if (packed_b.empty() || a.rank() != 2 || !a.is_packed() || !is_row_major(c) || c.extent(0) != a.extent(0))
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(packed_b.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    auto const call = [&a, &packed_b, &c, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(a.raw_values_data(), packed_b.data(), c.raw_values_data(), a.extent(0),
                                            c.extent(1), a.extent(1), a.stride_bytes(0), c.stride_bytes(0),
                                            workspace.data(), workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_euclideans_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_euclideans_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_euclideans_packed_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_euclideans_packed_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_euclideans_packed_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_euclideans_packed_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_euclideans_packed_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_euclideans_packed_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_euclideans_packed_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_euclideans_packed_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_euclideans_packed_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_euclideans_packed_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_euclideans_packed_i4_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_euclideans_packed_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_euclideans_packed_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_euclideans_packed_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_euclideans_packed_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_euclideans_packed_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_euclideans_packed_mxfp8e5m2_best);
    else static_assert(false, "nk_euclideans_packed has no kernel for this dtype");
}

#pragma endregion Packed

} // namespace ashvardanian::numkong

#endif // NUMKONG_SPATIALS_HPP
