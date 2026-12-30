/**
 *  @file cpp/numkong/dots.hpp
 *  @author Ash Vardanian
 *  @date February 5, 2026
 *  @brief C++ bindings for multi-target dot-product kernels.
 */
#ifndef NUMKONG_DOTS_HPP
#define NUMKONG_DOTS_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <limits>      // `std::numeric_limits`
#include <span>        // `std::span`
#include <type_traits> // `std::is_same_v`
#include <utility>     // `std::move`

#include "numkong/dot.h"  // `nk_capability_t`
#include "numkong/dots.h" // `nk_dots_pack_size_bf16_best`
#include "numkong/sets.h" // `nk_hammings_packed_u1_best`

#include "numkong/devices.hpp" // `stream`
#include "numkong/tensor.hpp"  // `matrix_view`

namespace ashvardanian::numkong {

/**
 *  @brief Estimates the memory requirements for packed B matrix.
 *  @param[in] columns Number of rows in B (n)
 *  @param[in] depth Number of dimensions per row (k)
 *  @param[in] stream The stream of the pack's allocator, the CPU's by default.
 *  @return Size in bytes of a @c dots_packed_matrix packed with the same @p stream
 *
 *  @tparam value_type_ The input type, a plain dtype or a block-scaled format.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> dots_pack_size(std::size_t columns, std::size_t depth,
                                     stream<vendor_> const &stream = {}) noexcept {
    auto const call = [columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(columns, depth, &workspace, stream.capabilities()));
        return expected<std::size_t> {static_cast<std::size_t>(workspace.device.fastest_bytes), status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_pack_size_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dots_pack_size_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_pack_size_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_pack_size_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_pack_size_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_pack_size_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_pack_size_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_pack_size_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_pack_size_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_pack_size_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_pack_size_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_pack_size_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_pack_size_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_pack_size_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_pack_size_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_pack_size_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dots_pack_size_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dots_pack_size_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dots_pack_size_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dots_pack_size_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_pack_size has no kernel for this dtype");
}

/** The logical shape of a packed right operand: B's row count and depth. */
struct dots_packed_shape_t {
    nk_size_t columns, depth;
};

/** Selects the kernel of @c dots_packed_matrix::assign for the dtype to fill @p packed. */
template <a_dtype value_type_, typename allocator_type_, a_readable_tensor_of<value_type_> matrix_type_>
status_t dots_pack_(packed_matrix_<allocator_type_> &packed, matrix_type_ const &b) noexcept {
    auto const [b_view, b_status] = view_of<value_type_, 2>(b);
    if (failed(b_status)) return b_status;
    auto const stream = allocator_stream_(packed.get_allocator());
    constexpr bool transposable = std::is_same_v<value_type_, f32_t> || std::is_same_v<value_type_, f16_t> ||
                                  std::is_same_v<value_type_, bf16_t>;
    bool const rows = b_view.rank() == 2 && b_view.is_packed();
    bool const transposed = transposable && !rows && b_view.rank() == 2 &&
                            b_view.stride_bytes(0) == sizeof(value_type_) && b_view.stride_bytes(1) >= 0;
    if (!rows && !transposed) return status_t::unexpected_dimensions_k;
    auto const [bytes, size_status] = dots_pack_size<value_type_>(b_view.extent(0), b_view.extent(1), stream);
    if (failed(size_status)) return size_status;
    auto const b_stride = b_view.stride_bytes(transposed ? 1 : 0);
    auto const call = [&packed, &b_view, bytes, b_stride, &stream](auto kernel) {
        return packed.repack_(bytes, stream.get(), [&](byte_t *target) {
            return kernel(b_view.raw_values_data(), b_view.extent(0), b_view.extent(1), b_stride, target, 0,
                          b_view.extent(0), stream.capabilities(), stream.get());
        });
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_pack_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>)
        return call(transposed ? nk_dots_pack_transposed_f32_best : nk_dots_pack_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>)
        return call(transposed ? nk_dots_pack_transposed_f16_best : nk_dots_pack_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>)
        return call(transposed ? nk_dots_pack_transposed_bf16_best : nk_dots_pack_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_pack_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_pack_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_pack_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_pack_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_pack_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_pack_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_pack_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_pack_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_pack_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_pack_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_pack_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_pack_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dots_pack_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dots_pack_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dots_pack_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dots_pack_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_pack has no kernel for this dtype");
}

/**
 *  @brief Move-only right operand for repeated products and pairwise distances.
 *  @tparam value_type_ The input type of B, a plain dtype or a block-scaled format.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  A matrix B of shape @b [columns,depth] supplies the columns of A × Bᵀ. The kernel packs
 *  B in panels for the device of the allocator's stream and records the dimensions in the
 *  header. The input can go away once packing completes. Keep the packed buffer alive
 *  until the last consumer finishes.
 *
 *  @code{.cpp}
 *  auto [b, b_status] = nk::matrix<nk::f32_t>::zeros({256, 512});
 *  if (nk::failed(b_status)) return b_status;
 *  auto [packed, packed_status] = nk::dots_packed_matrix<nk::f32_t>::make(b);
 *  if (nk::failed(packed_status)) return packed_status;
 *  auto [workspace, workspace_status] = nk::dots_packed_workspace<nk::f32_t>(a.extent(0), b.extent(0), b.extent(1));
 *  if (nk::failed(workspace_status)) return workspace_status;
 *  auto [scratch, scratch_status] = nk::vector<nk::byte_t>::uninitialized(workspace.device.fastest_bytes);
 *  if (nk::failed(scratch_status)) return scratch_status;
 *  return nk::dots_packed(a, packed, c.span(), scratch);
 *  @endcode
 */
template <a_dtype value_type_, typename allocator_type_ = heap_allocator<byte_t>>
class dots_packed_matrix {
    packed_matrix_<allocator_type_> packed_;

  public:
    using value_type = value_type_;
    using allocator_type = allocator_type_;

    dots_packed_matrix() noexcept = default;
    explicit dots_packed_matrix(allocator_type_ allocator) noexcept : packed_(allocator) {}

    /** @copydoc packed_matrix_::empty */
    bool empty() const noexcept { return packed_.empty(); }
    /** @copydoc packed_matrix_::data */
    void const *data() const noexcept nk_lifetime_bound_ { return packed_.data(); }
    /** @copydoc packed_matrix_::get_allocator */
    allocator_type get_allocator() const noexcept { return packed_.get_allocator(); }
    /** @copydoc packed_matrix_::size_bytes */
    std::size_t size_bytes() const noexcept { return packed_.size_bytes(); }
    /** @copydoc packed_matrix_::capacity_bytes */
    std::size_t capacity_bytes() const noexcept { return packed_.capacity_bytes(); }
    /** @copydoc packed_matrix_::reserve */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return packed_.reserve(bytes);
    }

    /** Packs @p b into a new pack over @p allocator, as @c assign does. */
    static expected<dots_packed_matrix> make(a_readable_tensor_of<value_type_> auto const &b,
                                             allocator_type_ allocator = {}) noexcept {
        dots_packed_matrix made(allocator);
        status_t const status = made.assign(b);
        return {std::move(made), status};
    }

    /** Packs B from its transpose @p b into a new pack over @p allocator, as
     *  @c assign_transposed packs it. */
    static expected<dots_packed_matrix> make_transposed(a_readable_tensor_of<value_type_> auto const &b,
                                                        allocator_type_ allocator = {}) noexcept {
        dots_packed_matrix made(allocator);
        status_t const status = made.assign_transposed(b);
        return {std::move(made), status};
    }

    /**
     *  @brief Packs a right operand for repeated products and distances, growing the
     *      buffer as needed.
     *  @param[in] b A @b [columns,depth] view with contiguous rows, or for @c f32_t, @c f16_t and
     *      @c bf16_t with contiguous columns, like a @c transpose() view.
     *
     *  Rows must have contiguous values and a nonnegative pitch, or for @c f32_t, @c f16_t and
     *  @c bf16_t the columns may, which packs through @c nk_dots_pack_transposed_* without a copy.
     *  Pass a @c block_scaled_tensor_view for block-scaled formats, with one scale per block and
     *  matching padding on both planes.
     *  For asynchronous packing, keep B and every scale device-accessible until the read completes.
     *
     *  Finish all reads of the previous contents before overwriting them. A failed allocation
     *  preserves the previous pack. If the pack kernel fails, the owner becomes empty but
     *  retains its storage. The pack is laid out for the allocator's stream and packed on it,
     *  so every product and distance computed from this owner takes that stream or another on
     *  the same device.
     */
    status_t assign(a_readable_tensor_of<value_type_> auto const &b) noexcept {
        return dots_pack_<value_type_>(packed_, b);
    }

    /** Packs B from @p b, its @b [depth,columns] transpose with contiguous rows, for @c f32_t,
     *  @c f16_t and @c bf16_t, as @c nk_dots_pack_transposed_bf16_best does. */
    status_t assign_transposed(a_readable_tensor_of<value_type_> auto const &b) noexcept {
        auto const [b_view, b_status] = view_of<value_type_, 2>(b);
        if (failed(b_status)) return b_status;
        return assign(b_view.transpose());
    }
};

/** Reads B's row count and depth from the packed header. An empty owner returns
 *  @c unexpected_dimensions_k. On a GPU this waits for the allocator's stream outside graph
 *  capture, and a readback during graph capture returns @c device_code_mismatch_k. */
template <a_dtype value_type_, typename allocator_type_>
expected<dots_packed_shape_t> dots_packed_shape(
    dots_packed_matrix<value_type_, allocator_type_> const &b_packed) noexcept {
    if (b_packed.empty()) return {{}, status_t::unexpected_dimensions_k};
    auto const stream = allocator_stream_(b_packed.get_allocator());
    auto const call = [&b_packed, &stream](auto kernel) {
        dots_packed_shape_t shape {};
        status_t const status = static_cast<status_t>(
            kernel(b_packed.data(), &shape.columns, &shape.depth, stream.capabilities(), stream.get()));
        return expected<dots_packed_shape_t> {shape, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_packed_shape_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dots_packed_shape_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_packed_shape_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_packed_shape_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_packed_shape_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_packed_shape_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_packed_shape_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_packed_shape_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_packed_shape_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_packed_shape_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_packed_shape_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_packed_shape_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_packed_shape_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_packed_shape_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_packed_shape_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_packed_shape_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dots_packed_shape_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dots_packed_shape_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dots_packed_shape_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dots_packed_shape_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_packed_shape has no kernel for this dtype");
}

/** Reports the scratch @c dots_packed accepts, all zero when it never takes any. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> dots_packed_workspace(std::size_t rows, std::size_t columns, std::size_t depth,
                                               stream<vendor_> const &stream = {}) noexcept {
    auto const call = [rows, columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(rows, columns, depth, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_packed_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dots_packed_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_packed_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_packed_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_packed_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_packed_workspace_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_packed_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_packed_workspace_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_packed_workspace_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_packed_workspace_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_packed_workspace_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_packed_workspace_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_packed_workspace_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_packed_workspace_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_packed_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_packed_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dots_packed_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dots_packed_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dots_packed_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dots_packed_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_packed_workspace has no kernel for this dtype");
}

/** Reports the scratch @c dots_symmetric accepts for the result rows from @p rows_begin up to
 *  @p rows_end, clamped to @p vector_count, all zero when it never takes any. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> dots_symmetric_workspace(std::size_t vector_count, std::size_t depth, std::size_t rows_begin,
                                                  std::size_t rows_end, stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, rows_begin, rows_end, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(vector_count, depth, rows_begin, rows_end, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_symmetric_workspace_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dots_symmetric_workspace_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_symmetric_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_symmetric_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_symmetric_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_symmetric_workspace_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_symmetric_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_symmetric_workspace_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_symmetric_workspace_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_symmetric_workspace_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_symmetric_workspace_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_symmetric_workspace_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_symmetric_workspace_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_symmetric_workspace_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_symmetric_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_symmetric_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_dots_symmetric_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_dots_symmetric_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_dots_symmetric_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_dots_symmetric_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_symmetric_workspace has no kernel for this dtype");
}

/** Reports the scratch @c hammings_packed accepts, all zero when it never takes any. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> hammings_packed_workspace(std::size_t rows, std::size_t columns, std::size_t depth,
                                                   stream<vendor_> const &stream = {}) noexcept {
    auto const call = [rows, columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(rows, columns, depth, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_hammings_packed_workspace_u1_best);
    else static_assert(false, "nk_hammings_packed_workspace has no kernel for this dtype");
}

/** Reports the scratch @c jaccards_packed accepts, all zero when it never takes any. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> jaccards_packed_workspace(std::size_t rows, std::size_t columns, std::size_t depth,
                                                   stream<vendor_> const &stream = {}) noexcept {
    auto const call = [rows, columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(rows, columns, depth, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_jaccards_packed_workspace_u1_best);
    else static_assert(false, "nk_jaccards_packed_workspace has no kernel for this dtype");
}

/** Reports the scratch @c hammings_symmetric accepts, as @c dots_symmetric_workspace does. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> hammings_symmetric_workspace(std::size_t vector_count, std::size_t depth,
                                                      std::size_t rows_begin, std::size_t rows_end,
                                                      stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, rows_begin, rows_end, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(vector_count, depth, rows_begin, rows_end, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_hammings_symmetric_workspace_u1_best);
    else static_assert(false, "nk_hammings_symmetric_workspace has no kernel for this dtype");
}

/** Reports the scratch @c jaccards_symmetric accepts, as @c dots_symmetric_workspace does. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> jaccards_symmetric_workspace(std::size_t vector_count, std::size_t depth,
                                                      std::size_t rows_begin, std::size_t rows_end,
                                                      stream<vendor_> const &stream = {}) noexcept {
    auto const call = [vector_count, depth, rows_begin, rows_end, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(vector_count, depth, rows_begin, rows_end, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_jaccards_symmetric_workspace_u1_best);
    else static_assert(false, "nk_jaccards_symmetric_workspace has no kernel for this dtype");
}

#pragma region Symmetric

/**
 *  @brief Symmetric dot products: C = A × Aᵀ where C[i,j] = ⟨A[i], A[j]⟩.
 *  @param[in] vectors Matrix A of shape @b [vectors,depth], with contiguous rows.
 *  @param[out] result Square matrix C over the rows of @p vectors.
 *  @param[in] rows_begin First row of C to compute.
 *  @param[in] rows_end Row of C after the last to compute, clamped to the row count.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c dots_symmetric_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k unless the output is square over the input rows.
 *
 *  Writes the upper triangle of rows from @p rows_begin up to @p rows_end, leaving other cells as
 *  they are. Block-scaled inputs use a @c block_scaled_tensor_view as for
 *  @c dots_packed_matrix::assign.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, typename input_matrix_, a_dtype value_type_ = dtype_of<input_matrix_, dtype_>,
          a_writable_tensor_of<typename value_type_::dot_output_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_readable_tensor_of<input_matrix_, value_type_>
status_t dots_symmetric(input_matrix_ const &vectors, output_matrix_ &&result, std::size_t rows_begin,
                        std::size_t rows_end, std::span<byte_t> workspace,
                        stream<vendor_> const &stream = {}) noexcept {
    auto const [vectors_view, vectors_status] = view_of<value_type_, 2>(vectors);
    if (failed(vectors_status)) return vectors_status;
    if (vectors_view.rank() != 2 || !vectors_view.is_packed() || !is_row_major(result) ||
        result.extent(0) != vectors_view.extent(0) || result.extent(1) != vectors_view.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&vectors_view, &result, rows_begin, rows_end, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(vectors_view.raw_values_data(), vectors_view.extent(0),
                                            vectors_view.extent(1), vectors_view.stride_bytes(0),
                                            result.raw_values_data(), result.stride_bytes(0), rows_begin, rows_end,
                                            workspace.data(), workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_symmetric_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dots_symmetric_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_symmetric_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_symmetric_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_symmetric_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_symmetric_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_symmetric_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_symmetric_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_symmetric_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_symmetric_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_symmetric_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_symmetric_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_symmetric_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_symmetric_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_symmetric_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_symmetric_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dots_symmetric_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dots_symmetric_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dots_symmetric_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dots_symmetric_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_symmetric has no kernel for this dtype");
}

/**
 *  @brief Symmetric Hamming distances: C[i,j] = hamming(A[i], A[j]).
 *  @param[in] vectors Matrix A of shape @b [vectors,depth], with contiguous rows.
 *  @param[out] result Square matrix C over the rows of @p vectors.
 *  @param[in] rows_begin First row of C to compute.
 *  @param[in] rows_end Row of C after the last to compute, clamped to the row count.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c hammings_symmetric_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k unless the output is square over the input rows.
 *
 *  Writes the upper triangle of rows from @p rows_begin up to @p rows_end, leaving other cells as
 *  they are. For @c u1x8_t inputs, distances are exact bit counts, returned as @c u32_t.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, typename input_matrix_, a_dtype value_type_ = dtype_of<input_matrix_, dtype_>,
          a_writable_tensor_of<typename value_type_::hamming_output_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_readable_tensor_of<input_matrix_, value_type_>
status_t hammings_symmetric(input_matrix_ const &vectors, output_matrix_ &&result, std::size_t rows_begin,
                            std::size_t rows_end, std::span<byte_t> workspace,
                            stream<vendor_> const &stream = {}) noexcept {
    auto const [vectors_view, vectors_status] = view_of<value_type_, 2>(vectors);
    if (failed(vectors_status)) return vectors_status;
    if (vectors_view.rank() != 2 || !vectors_view.is_packed() || !is_row_major(result) ||
        result.extent(0) != vectors_view.extent(0) || result.extent(1) != vectors_view.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&vectors_view, &result, rows_begin, rows_end, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(vectors_view.raw_values_data(), vectors_view.extent(0),
                                            vectors_view.extent(1), vectors_view.stride_bytes(0),
                                            result.raw_values_data(), result.stride_bytes(0), rows_begin, rows_end,
                                            workspace.data(), workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_hammings_symmetric_u1_best);
    else static_assert(false, "nk_hammings_symmetric has no kernel for this dtype");
}

/**
 *  @brief Symmetric Jaccard distances: C[i,j] = jaccard(A[i], A[j]).
 *  @param[in] vectors Matrix A of shape @b [vectors,depth], with contiguous rows.
 *  @param[out] result Square matrix C over the rows of @p vectors.
 *  @param[in] rows_begin First row of C to compute.
 *  @param[in] rows_end Row of C after the last to compute, clamped to the row count.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c jaccards_symmetric_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k unless the output is square over the input rows.
 *
 *  Writes the upper triangle of rows @p rows_begin up to @p rows_end and leaves the other cells.
 *
 *  @tparam dtype_ The input type, when the storage is raw.
 */
template <typename dtype_ = void, typename input_matrix_, a_dtype value_type_ = dtype_of<input_matrix_, dtype_>,
          a_writable_tensor_of<typename value_type_::jaccard_output_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_readable_tensor_of<input_matrix_, value_type_>
status_t jaccards_symmetric(input_matrix_ const &vectors, output_matrix_ &&result, std::size_t rows_begin,
                            std::size_t rows_end, std::span<byte_t> workspace,
                            stream<vendor_> const &stream = {}) noexcept {
    auto const [vectors_view, vectors_status] = view_of<value_type_, 2>(vectors);
    if (failed(vectors_status)) return vectors_status;
    if (vectors_view.rank() != 2 || !vectors_view.is_packed() || !is_row_major(result) ||
        result.extent(0) != vectors_view.extent(0) || result.extent(1) != vectors_view.extent(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&vectors_view, &result, rows_begin, rows_end, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(vectors_view.raw_values_data(), vectors_view.extent(0),
                                            vectors_view.extent(1), vectors_view.stride_bytes(0),
                                            result.raw_values_data(), result.stride_bytes(0), rows_begin, rows_end,
                                            workspace.data(), workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_jaccards_symmetric_u1_best);
    else static_assert(false, "nk_jaccards_symmetric has no kernel for this dtype");
}

#pragma endregion Symmetric

#pragma region Packed

/**
 *  @brief Packed dot products: C = A × Bᵀ, with B packed.
 *  @param[in] a Matrix A of shape @b [rows,depth], with contiguous rows.
 *  @param[in] b_packed The right operand, a @c dots_packed_matrix for the device of @p stream.
 *  @param[out] c Output matrix C of shape @b [rows,columns].
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c dots_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the views disagree and @c missing_kernel_k for a pack of
 *      another device's capabilities; the kernel refuses a pack of another shape on the CPU, and a
 *      GPU launch trusts it.
 *
 *  Supply a @c block_scaled_tensor_view for block-scaled A, just as for B in
 *  @c dots_packed_matrix::assign.
 */
template <a_dtype value_type_, typename packed_allocator_type_, a_readable_tensor_of<value_type_> input_matrix_,
          a_writable_tensor_of<typename value_type_::dot_output_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<packed_allocator_type_>())
status_t dots_packed(input_matrix_ const &a, dots_packed_matrix<value_type_, packed_allocator_type_> const &b_packed,
                     output_matrix_ &&c, std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_, 2>(a);
    if (failed(a_status)) return a_status;
    if (b_packed.empty() || a_view.rank() != 2 || !a_view.is_packed() || !is_row_major(c) ||
        c.extent(0) != a_view.extent(0))
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(b_packed.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    auto const call = [&a_view, &b_packed, &c, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(a_view.raw_values_data(), b_packed.data(), c.raw_values_data(),
                                            a_view.extent(0), c.extent(1), a_view.extent(1), a_view.stride_bytes(0),
                                            c.stride_bytes(0), workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f64_t>) return call(nk_dots_packed_f64_best);
    else if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_dots_packed_f32_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_packed_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_packed_bf16_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_dots_packed_i8_best);
    else if constexpr (std::is_same_v<value_type_, u8_t>) return call(nk_dots_packed_u8_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_dots_packed_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, e5m2_t>) return call(nk_dots_packed_e5m2_best);
    else if constexpr (std::is_same_v<value_type_, e2m3_t>) return call(nk_dots_packed_e2m3_best);
    else if constexpr (std::is_same_v<value_type_, e2m1x2_t>) return call(nk_dots_packed_e2m1_best);
    else if constexpr (std::is_same_v<value_type_, e3m2_t>) return call(nk_dots_packed_e3m2_best);
    else if constexpr (std::is_same_v<value_type_, u4x2_t>) return call(nk_dots_packed_u4_best);
    else if constexpr (std::is_same_v<value_type_, i4x2_t>) return call(nk_dots_packed_i4_best);
    else if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_dots_packed_u1_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_dots_packed_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_dots_packed_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_dots_packed_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_dots_packed_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_dots_packed_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_dots_packed_mxfp8e5m2_best);
    else static_assert(false, "nk_dots_packed has no kernel for this dtype");
}

/**
 *  @brief Packed Hamming distances: C[i,j] = hamming(A[i], B[j]), with B packed.
 *  @param[in] a Matrix A of shape @b [rows,depth], with contiguous rows.
 *  @param[in] b_packed The right operand, a @c dots_packed_matrix for the device of @p stream.
 *  @param[out] c Output matrix C of shape @b [rows,columns].
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c hammings_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the views disagree and @c missing_kernel_k for a pack of
 *      another device's capabilities; the kernel refuses a pack of another shape on the CPU, and a
 *      GPU launch trusts it.
 *
 *  For @c u1x8_t inputs, distances are exact bit counts, returned as @c u32_t.
 */
template <a_dtype value_type_, typename packed_allocator_type_, a_readable_tensor_of<value_type_> input_matrix_,
          a_writable_tensor_of<typename value_type_::hamming_output_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<packed_allocator_type_>())
status_t hammings_packed(input_matrix_ const &a,
                         dots_packed_matrix<value_type_, packed_allocator_type_> const &b_packed, output_matrix_ &&c,
                         std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_, 2>(a);
    if (failed(a_status)) return a_status;
    if (b_packed.empty() || a_view.rank() != 2 || !a_view.is_packed() || !is_row_major(c) ||
        c.extent(0) != a_view.extent(0))
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(b_packed.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    auto const call = [&a_view, &b_packed, &c, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(a_view.raw_values_data(), b_packed.data(), c.raw_values_data(),
                                            a_view.extent(0), c.extent(1), a_view.extent(1), a_view.stride_bytes(0),
                                            c.stride_bytes(0), workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_hammings_packed_u1_best);
    else static_assert(false, "nk_hammings_packed has no kernel for this dtype");
}

/**
 *  @brief Packed Jaccard distances: C[i,j] = jaccard(A[i], B[j]), with B packed.
 *  @param[in] a Matrix A of shape @b [rows,depth], with contiguous rows.
 *  @param[in] b_packed The right operand, a @c dots_packed_matrix for the device of @p stream.
 *  @param[out] c Output matrix C of shape @b [rows,columns].
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c jaccards_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the views disagree and @c missing_kernel_k for a pack of
 *      another device's capabilities; the kernel refuses a pack of another shape on the CPU, and a
 *      GPU launch trusts it.
 */
template <a_dtype value_type_, typename packed_allocator_type_, a_readable_tensor_of<value_type_> input_matrix_,
          a_writable_tensor_of<typename value_type_::jaccard_output_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<packed_allocator_type_>())
status_t jaccards_packed(input_matrix_ const &a,
                         dots_packed_matrix<value_type_, packed_allocator_type_> const &b_packed, output_matrix_ &&c,
                         std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_, 2>(a);
    if (failed(a_status)) return a_status;
    if (b_packed.empty() || a_view.rank() != 2 || !a_view.is_packed() || !is_row_major(c) ||
        c.extent(0) != a_view.extent(0))
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(b_packed.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    auto const call = [&a_view, &b_packed, &c, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(a_view.raw_values_data(), b_packed.data(), c.raw_values_data(),
                                            a_view.extent(0), c.extent(1), a_view.extent(1), a_view.stride_bytes(0),
                                            c.stride_bytes(0), workspace.data(), workspace.size(),
                                            stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, u1x8_t>) return call(nk_jaccards_packed_u1_best);
    else static_assert(false, "nk_jaccards_packed has no kernel for this dtype");
}

/** Reports the scratch @c dots_packed_gradients accepts, all zero when it never takes any. */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> dots_packed_gradients_workspace(std::size_t rows, std::size_t columns, std::size_t depth,
                                                         stream<vendor_> const &stream = {}) noexcept {
    auto const call = [rows, columns, depth, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(rows, columns, depth, &workspace, stream.capabilities(), stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_packed_gradients_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_packed_gradients_workspace_bf16_best);
    else static_assert(false, "nk_dots_packed_gradients_workspace has no kernel for this dtype");
}

/**
 *  @brief Gradient of B for C = A × Bᵀ: the transposed product of C's gradient and A, in F32.
 *  @param[in] c_gradient F32 gradient of C, of shape @b [rows,columns], with contiguous rows.
 *  @param[in] a Matrix A of the forward product, of shape @b [rows,depth], with contiguous rows.
 *  @param[out] b_gradient F32 gradient of B, of shape @b [columns,depth], overwritten.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k, of a size the
 *      @c dots_packed_gradients_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the views disagree.
 *
 *  Sums run in F32 in row order, as @c nk_dots_packed_gradients_bf16_best documents. The gradient
 *  of A is @c dots_packed of C's gradient, narrowed to A's dtype, against B packed by
 *  @c dots_packed_matrix::make_transposed.
 *
 *  @tparam dtype_ The input type of A, when the storage is raw.
 */
template <typename dtype_ = void, a_readable_tensor_of<f32_t> gradient_matrix_, typename input_matrix_,
          a_dtype value_type_ = dtype_of<input_matrix_, dtype_>, a_writable_tensor_of<f32_t> output_matrix_,
          nk_capability_t vendor_ = nk_cap_cpus_k>
    requires a_readable_tensor_of<input_matrix_, value_type_>
status_t dots_packed_gradients(gradient_matrix_ const &c_gradient, input_matrix_ const &a, output_matrix_ &&b_gradient,
                               std::span<byte_t> workspace, stream<vendor_> const &stream = {}) noexcept {
    auto const [a_view, a_status] = view_of<value_type_, 2>(a);
    if (failed(a_status)) return a_status;
    if (!is_row_major(c_gradient) || a_view.rank() != 2 || !a_view.is_packed() || !is_row_major(b_gradient) ||
        c_gradient.extent(0) != a_view.extent(0) || b_gradient.extent(0) != c_gradient.extent(1) ||
        b_gradient.extent(1) != a_view.extent(1))
        return status_t::unexpected_dimensions_k;
    auto const call = [&c_gradient, &a_view, &b_gradient, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(
            c_gradient.raw_values_data(), a_view.raw_values_data(), b_gradient.raw_values_data(), a_view.extent(0),
            c_gradient.extent(1), a_view.extent(1), c_gradient.stride_bytes(0), a_view.stride_bytes(0),
            b_gradient.stride_bytes(0), workspace.data(), workspace.size(), stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_dots_packed_gradients_f16_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_dots_packed_gradients_bf16_best);
    else static_assert(false, "nk_dots_packed_gradients has no kernel for this dtype");
}

#pragma endregion Packed

} // namespace ashvardanian::numkong

#endif // NUMKONG_DOTS_HPP
