/**
 *  @file include/numkong/tensor.hpp
 *  @author Ash Vardanian
 *  @date January 11, 2026
 *  @brief NumKong tensor types and tensor-level operations for C++23 and newer.
 *
 *  Provides owning and non-owning N-dimensional tensor types:
 *
 *  - <tt>nk::tensor<T, A, max_rank></tt>: Owning, non-resizable
 *  - <tt>nk::tensor_view<T, max_rank></tt>: Non-owning, const
 *  - <tt>nk::tensor_span<T, max_rank></tt>: Non-owning, mutable
 *  - <tt>nk::matrix<T, A></tt>, @c nk::matrix_view<T>, @c nk::matrix_span<T>: rank-2 aliases
 *  - @c nk::block_scaled_matrix_view<F>: Non-owning, const, block-scaled rows as kernels take them
 *
 *  Tensor-level free functions:
 *  - Non-allocating scalar results: <tt>sum(view)</tt>, <tt>min(view)</tt>, <tt>max(view)</tt>, etc.
 *  - Allocating ops, returning an @c expected tensor: <tt>add(a, b)</tt>, <tt>sum(view, axis)</tt>, etc.
 *  - In-place into pre-allocated output, returning a @c status_t: <tt>add(a, b, out)</tt>, etc.
 *
 *  Features:
 *  - Signed strides (ptrdiff_t) for reversed/transposed views
 *  - Signed indexing (negative = from end)
 *  - Multidimensional @c operator[] for flat or exact access and a trailing @c slice
 *  - Axis iteration (rows(), axis_iterator)
 *  - Conversion to vector_view/vector_span for rank-1 tensors
 */

#ifndef NUMKONG_TENSOR_HPP
#define NUMKONG_TENSOR_HPP

#include <cstddef> // `std::byte`
#include <cstdint> // `std::uintptr_t`
#include <cstring> // `std::memcpy`, `std::memcmp`, `std::memset`

#include <array>       // `std::array`
#include <iterator>    // `std::data`, `std::size`, `std::indirectly_readable_traits`
#include <memory>      // `std::align`
#include <span>        // `std::span`
#include <tuple>       // `std::tuple_element_t`
#include <type_traits> // `std::remove_cvref_t`

#include "numkong/vector.hpp" // `heap_allocator`

namespace ashvardanian::numkong {

template <typename value_type_, std::size_t max_rank_>
struct tensor_view;
template <typename value_type_, std::size_t max_rank_>
struct tensor_span;
template <typename value_type_, typename allocator_type_, std::size_t max_rank_>
struct tensor;

struct tensor_slice_t {};
inline constexpr tensor_slice_t slice {};

template <typename... arg_types_>
struct trailing_tensor_slice_args_ : std::false_type {};

template <>
struct trailing_tensor_slice_args_<tensor_slice_t> : std::true_type {};

template <std::integral index_type_, typename... rest_types_>
struct trailing_tensor_slice_args_<index_type_, rest_types_...> : trailing_tensor_slice_args_<rest_types_...> {};

template <typename... rest_types_>
struct trailing_tensor_slice_args_<all_t, rest_types_...> : trailing_tensor_slice_args_<rest_types_...> {};

template <typename... rest_types_>
struct trailing_tensor_slice_args_<range_t, rest_types_...> : trailing_tensor_slice_args_<rest_types_...> {};

template <typename... arg_types_>
inline constexpr bool trailing_tensor_slice_args_v =
    trailing_tensor_slice_args_<std::remove_cvref_t<arg_types_>...>::value;

/** The static rank a slice of a @p max_rank_ handle keeps: one less for every integral index
 *  among @p arg_types_, so <tt>matrix[row, nk::slice]</tt> is a rank-1 handle, and never below one. */
template <std::size_t max_rank_, typename... arg_types_>
constexpr std::size_t sliced_max_rank_() noexcept {
    constexpr std::size_t indexed = (std::size_t {std::integral<std::remove_cvref_t<arg_types_>>} + ... + 0);
    return indexed < max_rank_ ? max_rank_ - indexed : 1;
}

#pragma region Shape Storage

/**
 *  @brief Inline fixed-capacity shape descriptor.
 *  @tparam max_rank_ Maximum number of dimensions supported.
 *
 *  Stores extents and signed strides for up to @c max_rank_ dimensions, taking 40 bytes for a
 *  matrix, <tt>max_rank_ = 2</tt>, and 1032 bytes for <tt>max_rank_ = 64</tt>.
 */
template <std::size_t max_rank_>
struct shape_storage_ {
    std::size_t extents[max_rank_] = {};
    std::ptrdiff_t strides[max_rank_] = {};
    std::size_t rank = 0;

    /** Total number of elements. */
    constexpr std::size_t numel() const noexcept {
        std::size_t n = 1;
        // A fixed trip count keeps a kernel's by-value shape in registers; a `rank` bound spills.
        for (std::size_t i = 0; i != max_rank_; ++i) n *= i < rank ? extents[i] : 1;
        return n;
    }

    /** Linearize multi-dimensional coordinates to a byte offset. */
    constexpr std::ptrdiff_t linearize(std::size_t const *coords) const noexcept {
        std::ptrdiff_t offset = 0;
        for (std::size_t i = 0; i < rank; ++i) offset += static_cast<std::ptrdiff_t>(coords[i]) * strides[i];
        return offset;
    }

    /**
     *  @brief Reset the spare slots [rank, max_rank_) to a harmless 1x0 layout.
     *
     *  @c tensor_flat_lookup_ runs <tt>flat % extents[d]; flat /= extents[d]</tt> up to a runtime @c rank,
     *  but under @c -flto the compiler unrolls/vectorises that loop to @c max_rank_ iterations and
     *  speculatively evaluates <tt>flat / extents[d]</tt> for every @c d - including <tt>d >= rank</tt>. Leaving
     *  those extents at the in-class <tt>= {}</tt> zero turns the unused speculative quotient into a
     *  hardware divide-by-zero trap. Any builder that produces a reduced-rank shape must call this.
     */
    constexpr void normalize_spare_() noexcept {
        for (std::size_t d = rank; d < max_rank_; ++d) {
            extents[d] = 1;
            strides[d] = 0;
        }
    }

    /** Create contiguous (row-major) shape storage. */
    static constexpr shape_storage_ contiguous(std::size_t const *exts, std::size_t rank_val,
                                               std::size_t elem_bytes) noexcept {
        shape_storage_ s;
        s.rank = rank_val;
        std::size_t stride_bytes = elem_bytes;
        for (std::size_t i = rank_val; i > 0; --i) {
            s.extents[i - 1] = exts[i - 1];
            s.strides[i - 1] = static_cast<std::ptrdiff_t>(stride_bytes);
            stride_bytes *= exts[i - 1];
        }
        s.normalize_spare_();
        return s;
    }
};

template <typename value_type_>
constexpr std::size_t dimensions_to_values_(std::size_t dimensions) noexcept {
    return dimensions / dimensions_per_value<value_type_>();
}

template <typename value_type_, std::size_t max_rank_>
constexpr std::size_t storage_values_for_shape_(shape_storage_<max_rank_> const &shape) noexcept {
    if (shape.rank == 0) return 1;
    std::size_t values = 1;
    for (std::size_t i = 0; i < shape.rank; ++i) {
        bool const is_last = i + 1 == shape.rank;
        values *= is_last ? dimensions_to_values_<value_type_>(shape.extents[i]) : shape.extents[i];
    }
    return values;
}

/** Whether the last extent is a whole number of storage values: @c storage_values_for_shape_ rounds
 *  a partial one down, leaving the trailing dimensions without storage. */
template <typename value_type_, std::size_t max_rank_>
constexpr bool shape_fills_whole_values_(shape_storage_<max_rank_> const &shape) noexcept {
    return shape.rank == 0 || fills_whole_values_<value_type_>(shape.extents[shape.rank - 1]);
}

template <typename value_type_, std::size_t max_rank_>
constexpr shape_storage_<max_rank_> make_contiguous_shape_(std::size_t const *exts, std::size_t rank_val) noexcept {
    shape_storage_<max_rank_> s;
    s.rank = rank_val;
    // Unsigned, as an oversized product wraps here and `is_tensor_contiguous_` refuses it
    std::size_t stride_bytes = sizeof(value_type_);
    for (std::size_t i = rank_val; i > 0; --i) {
        s.extents[i - 1] = exts[i - 1];
        s.strides[i - 1] = static_cast<std::ptrdiff_t>(stride_bytes);
        stride_bytes *= i == rank_val ? dimensions_to_values_<value_type_>(exts[i - 1]) : exts[i - 1];
    }
    s.normalize_spare_();
    return s;
}

template <typename value_type_, std::size_t max_rank_>
constexpr bool is_tensor_contiguous_(shape_storage_<max_rank_> const &shape) noexcept {
    if (shape.rank == 0) return true;
    constexpr std::size_t max_stride = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
    std::size_t stride_bytes = sizeof(value_type_);
    for (std::size_t i = shape.rank; i > 0; --i) {
        if (shape.strides[i - 1] != static_cast<std::ptrdiff_t>(stride_bytes)) return false;
        auto const extent_factor = i == shape.rank ? dimensions_to_values_<value_type_>(shape.extents[i - 1])
                                                   : shape.extents[i - 1];
        if (stride_bytes && extent_factor > max_stride / stride_bytes) return false;
        stride_bytes *= extent_factor;
    }
    return true;
}

template <typename value_type_, std::size_t max_rank_>
constexpr bool packed_tensor_layout_supported_(shape_storage_<max_rank_> const &shape) noexcept {
    if constexpr (dimensions_per_value<value_type_>() == 1) return true;
    else return is_tensor_contiguous_<value_type_>(shape);
}

/** Byte offset of @p coords over a compile-time rank, so neither the coordinates nor the strides
 *  leave registers on GPUs. */
template <std::size_t max_rank_, std::size_t extent_, std::size_t... axes_>
constexpr std::ptrdiff_t tensor_offset_(shape_storage_<max_rank_> const &shape,
                                        std::span<std::size_t const, extent_> coords,
                                        std::index_sequence<axes_...>) noexcept {
    return ((static_cast<std::ptrdiff_t>(coords[axes_]) * shape.strides[axes_]) + ...);
}

template <typename value_type_, std::size_t max_rank_, std::size_t... indices_, typename... index_types_>
constexpr std::array<std::size_t, sizeof...(indices_)> resolve_tensor_indices_(shape_storage_<max_rank_> const &shape,
                                                                               std::index_sequence<indices_...>,
                                                                               index_types_... idxs) noexcept {
    std::array<std::size_t, sizeof...(indices_)> const coords {resolve_index_(idxs, shape.extents[indices_])...};
    nk_assert_(((coords[indices_] < shape.extents[indices_]) && ...));
    return coords;
}

template <typename tensor_type_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, tensor_slice_t) noexcept;

template <typename tensor_type_, std::integral index_type_, typename... rest_types_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, index_type_ idx, rest_types_... rest) noexcept;

template <typename tensor_type_, typename... rest_types_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, all_t, rest_types_... rest) noexcept;

template <typename tensor_type_, typename... rest_types_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, range_t r, rest_types_... rest) noexcept;

#pragma endregion Shape Storage

#pragma region Tensor View

template <typename view_type_>
class axis_iterator;
template <typename view_type_>
class tensor_view_iterator_;
template <typename span_type_>
class tensor_span_iterator_;
template <typename iterator_type_>
struct tensor_dims_view_;

/**
 *  @brief Non-owning, immutable, N-dimensional view.
 *  @tparam value_type_ Element type.
 *  @tparam max_rank_ Maximum number of dimensions.
 */
template <typename value_type_, std::size_t max_rank_ = 8>
struct tensor_view {
    using value_type = value_type_;
    using raw_value_type = typename raw_pod_type<value_type>::type;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

  private:
    byte_t const *data_ = nullptr;
    shape_storage_<max_rank_> shape_;

  public:
    constexpr tensor_view() noexcept = default;

    constexpr tensor_view(byte_t const *data, shape_storage_<max_rank_> const &shape) noexcept
        : data_(data), shape_(shape) {}

    /** Convenience constructor for rank-2 views from typed pointer, rows, and columns. */
    constexpr tensor_view(value_type const *data, size_type rows, size_type columns) noexcept
        requires(max_rank_ >= 2)
        : data_(reinterpret_cast<byte_t const *>(data)) {
        std::size_t extents[2] = {rows, columns};
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents, 2);
    }

    /** Convenience constructor for a rank-1 view from a typed pointer and element @p count. */
    constexpr tensor_view(value_type const *data, size_type count) noexcept
        requires(max_rank_ >= 1)
        : data_(reinterpret_cast<byte_t const *>(data)) {
        std::size_t extents[1] = {count};
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents, 1);
    }

    /** Views contiguous storage values as a rank-1 tensor of every logical dimension they hold,
     *  the inverse of @ref values. */
    template <typename span_value_type_, std::size_t span_extent_>
        requires(max_rank_ >= 1 && std::is_same_v<std::remove_const_t<span_value_type_>, value_type>)
    constexpr tensor_view(std::span<span_value_type_, span_extent_> values) noexcept
        : tensor_view(values.data(), values.size() * dimensions_per_value<value_type>()) {}

    /** Convenience constructor from a typed pointer and an explicit @p extents list, where rank
     *  equals the list size. An out-of-range rank, empty or greater than @c max_rank_, yields an
     *  empty handle rather than overflowing the fixed-capacity shape storage. */
    constexpr tensor_view(value_type const *data, std::initializer_list<size_type> extents) noexcept {
        if (extents.size() == 0 || extents.size() > max_rank_) return; // fail closed, like reshape()
        data_ = reinterpret_cast<byte_t const *>(data);
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents.begin(), extents.size());
    }

    /** Convenience constructor from a typed pointer and a fixed-size @p extents array, where rank
     *  equals @c array_rank_. */
    template <std::size_t array_rank_>
    constexpr tensor_view(value_type const *data, std::array<size_type, array_rank_> const &extents) noexcept
        requires(array_rank_ <= max_rank_)
        : data_(reinterpret_cast<byte_t const *>(data)) {
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents.data(), array_rank_);
    }

    /** Views storage laid out by a foreign interface, @p byte_strides apart along each of the
     *  @p extents , as a C call hands a base pointer and a row pitch; rank equals
     *  @c array_rank_ . */
    template <std::size_t array_rank_>
    constexpr tensor_view(value_type const *data, std::array<size_type, array_rank_> const &extents,
                          std::array<difference_type, array_rank_> const &byte_strides) noexcept
        requires(array_rank_ >= 1 && array_rank_ <= max_rank_)
        : data_(reinterpret_cast<byte_t const *>(data)) {
        shape_.rank = array_rank_;
        for (std::size_t i = 0; i != array_rank_; ++i)
            shape_.extents[i] = extents[i], shape_.strides[i] = byte_strides[i];
        shape_.normalize_spare_();
    }

    /** Number of dimensions. */
    constexpr size_type rank() const noexcept { return shape_.rank; }

    /** Extent along the i-th dimension. */
    constexpr size_type extent(size_type i) const noexcept { return shape_.extents[i]; }

    /** Stride in bytes along the i-th dimension, signed. */
    constexpr difference_type stride_bytes(size_type i) const noexcept { return shape_.strides[i]; }

    /** Total number of elements. */
    constexpr size_type numel() const noexcept { return shape_.numel(); }

    /** True if empty. */
    constexpr bool empty() const noexcept { return data_ == nullptr || shape_.numel() == 0; }

    /** Contextual-bool: truthy when the handle is non-empty. Enables the @c if(!view) empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Raw byte pointer. */
    constexpr byte_t const *byte_data() const noexcept { return data_; }

    /** Typed pointer, assumes data is contiguous from this pointer. */
    constexpr value_type const *data() const noexcept { return reinterpret_cast<value_type const *>(data_); }

    /** The storage as C kernels take it: @c raw_t for NumKong's types, else the type itself. */
    constexpr raw_value_type const *raw_values_data() const noexcept {
        return reinterpret_cast<raw_value_type const *>(data_);
    }

    /** Access the shape storage. */
    constexpr shape_storage_<max_rank_> const &shape() const noexcept { return shape_; }

    /** Slice along the leading dimension. */
    template <std::integral index_type_>
    constexpr tensor_view<value_type_, max_rank_> slice_leading(index_type_ idx) const noexcept {
        nk_assert_(shape_.rank >= 1);
        if (shape_.rank == 0) return {};
        auto i = resolve_index_(idx, shape_.extents[0]);
        nk_assert_(i < shape_.extents[0]);
        auto offset = static_cast<difference_type>(i) * shape_.strides[0];
        shape_storage_<max_rank_> sub;
        sub.rank = shape_.rank - 1;
        for (size_type d = 0; d < sub.rank; ++d) {
            sub.extents[d] = shape_.extents[d + 1];
            sub.strides[d] = shape_.strides[d + 1];
        }
        sub.normalize_spare_(); // keep [rank, max_rank_) at 1x0 so -flto's speculative divides are harmless
        return {data_ + offset, sub};
    }

    /** Row access, an alias for slice_leading. */
    template <std::integral index_type_>
    constexpr tensor_view<value_type_, max_rank_> row(index_type_ i) const noexcept {
        return slice_leading(i);
    }

    /** Rank-0 scalar access — @c constexpr like the accessors, so it stays device-callable. */
    template <std::integral index_type_>
    constexpr dimension_cref<value_type_> operator[](index_type_ idx) const noexcept {
        return tensor_flat_lookup_(*this, idx);
    }

    /** Exact multi-dimensional scalar lookup, <tt>t[i, j, k]</tt>. */
    template <std::integral... index_types_>
        requires(sizeof...(index_types_) >= 2)
    constexpr dimension_cref<value_type_> operator[](index_types_... idxs) const noexcept {
        nk_assert_(shape_.rank == sizeof...(index_types_));
        auto coords = resolve_tensor_indices_<value_type_>(shape_, std::index_sequence_for<index_types_...> {},
                                                           idxs...);
        return tensor_lookup_resolved_(*this, std::span<std::size_t const, sizeof...(index_types_)>(coords));
    }

    /** Trailing @c slice returns the same view. */
    constexpr tensor_view operator[](tensor_slice_t) const noexcept { return *this; }

    /** Prefix leading-axis slicing with a trailing @c slice marker, <tt>t[i, nk::slice]</tt>. Every
     *  integral index drops one static rank. */
    template <typename first_type_, typename second_type_, typename... rest_types_>
        requires(trailing_tensor_slice_args_v<first_type_, second_type_, rest_types_...>)
    constexpr tensor_view<value_type_, sliced_max_rank_<max_rank_, first_type_, second_type_, rest_types_...>()>
    operator[](first_type_ first, second_type_ second, rest_types_... rest) const noexcept {
        return tensor_slice_suffix_(*this, first, second, rest...)
            .template with_max_rank<sliced_max_rank_<max_rank_, first_type_, second_type_, rest_types_...>()>();
    }

    /** The same view under the static rank @p out_rank_, which must hold its runtime rank; an
     *  empty view otherwise. */
    template <std::size_t out_rank_>
    constexpr tensor_view<value_type_, out_rank_> with_max_rank() const noexcept {
        if constexpr (out_rank_ == max_rank_) return *this;
        else {
            nk_assert_(shape_.rank <= out_rank_);
            if (shape_.rank > out_rank_) return {};
            shape_storage_<out_rank_> narrowed;
            narrowed.rank = shape_.rank;
            for (size_type d = 0; d < shape_.rank; ++d) {
                narrowed.extents[d] = shape_.extents[d];
                narrowed.strides[d] = shape_.strides[d];
            }
            narrowed.normalize_spare_();
            return {data_, narrowed};
        }
    }

    /** Rank-0 scalar access. */
    constexpr value_type_ const &scalar() const noexcept {
        nk_assert_(shape_.rank == 0);
        nk_assert_(data_ != nullptr);
        return *reinterpret_cast<value_type_ const *>(data_);
    }

    /** Convert to vector_view; requires rank == 1. */
    constexpr vector_view<value_type> as_vector() const noexcept {
        nk_assert_(shape_.rank == 1);
        if (shape_.rank != 1) return {};
        return {data_, shape_.extents[0], shape_.strides[0]};
    }

    /** Narrow an already-2D handle to a rank-2 type. Requires rank == 2; use reshape<2>({...}) to
     *  collapse a higher-rank tensor. */
    constexpr tensor_view<value_type_, 2> as_matrix() const noexcept {
        nk_assert_(shape_.rank == 2);
        if (shape_.rank != 2) return {};
        shape_storage_<2> matrix_shape;
        matrix_shape.rank = 2;
        matrix_shape.extents[0] = shape_.extents[0];
        matrix_shape.extents[1] = shape_.extents[1];
        matrix_shape.strides[0] = shape_.strides[0];
        matrix_shape.strides[1] = shape_.strides[1];
        return {data_, matrix_shape};
    }

    /** Check if the tensor is contiguous in memory. */
    constexpr bool is_contiguous() const noexcept { return is_tensor_contiguous_<value_type>(shape_); }

    /** Whether the last axis holds whole values side by side and no other axis runs backwards, as
     *  kernels take rows. */
    constexpr bool is_packed() const noexcept {
        if (!rank()) return false;
        size_type const last = rank() - 1;
        for (size_type axis = 0; axis != last; ++axis)
            if (stride_bytes(axis) < 0) return false;
        return stride_bytes(last) == sizeof(value_type) && fills_whole_values_<value_type>(extent(last));
    }

    /** Storage values as a contiguous span; @c unexpected_dimensions_k for a strided view, one
     *  whose last extent ends mid-value, or one past the largest @c std::ptrdiff_t in bytes. */
    constexpr expected<std::span<value_type const>> values() const noexcept {
        if (!is_contiguous() || !shape_fills_whole_values_<value_type>(shape_))
            return {{}, status_t::unexpected_dimensions_k};
        if (data_ == nullptr) return {{}, status_t::success_k};
        return {{data(), storage_values_for_shape_<value_type>(shape_)}, status_t::success_k};
    }

    /** Transpose: reverse the order of all dimensions, swapping extents and strides. */
    constexpr tensor_view transpose() const noexcept {
        if constexpr (dimensions_per_value<value_type>() > 1) {
            if (shape_.rank >= 2) return {};
        }
        if (shape_.rank < 2) return *this;
        auto transposed = shape_;
        for (size_type i = 0; i < transposed.rank / 2; ++i) {
            std::swap(transposed.extents[i], transposed.extents[transposed.rank - 1 - i]);
            std::swap(transposed.strides[i], transposed.strides[transposed.rank - 1 - i]);
        }
        return {data_, transposed};
    }

    /** Reshape to new extents, requires contiguous layout and matching element count. The output
     *  rank may differ from the source; pass it as the template argument when narrowing or
     *  widening. Returns an empty view when not contiguous, when element counts disagree, or when
     *  the last extent is not a whole number of storage values. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_view<value_type_, out_rank_> reshape(std::initializer_list<size_type> new_extents) const noexcept {
        auto new_rank = new_extents.size();
        if (!is_contiguous() || new_rank > out_rank_ || new_rank == 0) return {};
        auto new_shape = make_contiguous_shape_<value_type, out_rank_>(new_extents.begin(), new_rank);
        if (!shape_fills_whole_values_<value_type>(new_shape) || !is_tensor_contiguous_<value_type>(new_shape) ||
            storage_values_for_shape_<value_type>(new_shape) != storage_values_for_shape_<value_type>(shape_))
            return {};
        return {data_, new_shape};
    }

    /** Range of sub-views along the leading dimension. */
    struct rows_views_t {
        tensor_view parent;
        constexpr axis_iterator<tensor_view> begin() const noexcept { return {parent, 0}; }
        constexpr axis_iterator<tensor_view> end() const noexcept { return {parent, parent.extent(0)}; }
    };

    constexpr rows_views_t rows() const noexcept { return {*this}; }

    static constexpr std::size_t max_rank = max_rank_;

    /** Element iterator, begin: yields @b (position,scalar) pairs. */
    constexpr tensor_view_iterator_<tensor_view> begin() const noexcept { return {*this}; }

    /** Element iterator, end. */
    constexpr tensor_view_iterator_<tensor_view> end() const noexcept { return {*this, true}; }

    /** Number of logical scalar elements. */
    constexpr size_type size() const noexcept { return numel(); }

    /** Dimension-only view: iterate scalars without positions. */
    constexpr tensor_dims_view_<tensor_view_iterator_<tensor_view>> dims() const noexcept {
        return {tensor_view_iterator_<tensor_view> {*this}, numel()};
    }

    /** Flatten to 1D view, requires contiguous layout. Returns empty view if not contiguous. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_view<value_type_, out_rank_> flatten() const noexcept {
        return reshape<out_rank_>({numel()});
    }

    /** Remove dimensions of size 1. */
    constexpr tensor_view squeeze() const noexcept {
        auto result = shape_;
        size_type new_rank = 0;
        for (size_type i = 0; i < shape_.rank; ++i) {
            if (shape_.extents[i] != 1) {
                result.extents[new_rank] = shape_.extents[i];
                result.strides[new_rank] = shape_.strides[i];
                ++new_rank;
            }
        }
        if (new_rank == 0) {
            new_rank = 1;
            result.extents[0] = 1;
            result.strides[0] = static_cast<difference_type>(sizeof(value_type));
        }
        result.rank = new_rank;
        result.normalize_spare_(); // the copy of `shape_` may carry zeros in [new_rank, max_rank_)
        return {data_, result};
    }
};

#pragma endregion Tensor View

#pragma region Tensor Span

/**
 *  @brief Non-owning, mutable, N-dimensional view.
 *  @tparam value_type_ Element type.
 *  @tparam max_rank_ Maximum number of dimensions.
 */
template <typename value_type_, std::size_t max_rank_ = 8>
struct tensor_span {
    static_assert(!std::is_const_v<value_type_>,
                  "tensor_span requires a non-const value_type_; use tensor_view<value_type_> for read-only access");

    using value_type = value_type_;
    using raw_value_type = typename raw_pod_type<value_type>::type;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

  private:
    byte_t *data_ = nullptr;
    shape_storage_<max_rank_> shape_;

  public:
    constexpr tensor_span() noexcept = default;

    constexpr tensor_span(byte_t *data, shape_storage_<max_rank_> const &shape) noexcept : data_(data), shape_(shape) {}

    /** Convenience constructor for rank-2 spans from typed pointer, rows, and columns. */
    constexpr tensor_span(value_type *data, size_type rows, size_type columns) noexcept
        requires(max_rank_ >= 2)
        : data_(reinterpret_cast<byte_t *>(data)) {
        std::size_t extents[2] = {rows, columns};
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents, 2);
    }

    /** Convenience constructor for a rank-1 span from a typed pointer and element @p count. */
    constexpr tensor_span(value_type *data, size_type count) noexcept
        requires(max_rank_ >= 1)
        : data_(reinterpret_cast<byte_t *>(data)) {
        std::size_t extents[1] = {count};
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents, 1);
    }

    /** Spans contiguous storage values as a rank-1 tensor of every logical dimension they hold,
     *  the inverse of @ref values. */
    template <std::size_t span_extent_>
        requires(max_rank_ >= 1)
    constexpr tensor_span(std::span<value_type, span_extent_> values) noexcept
        : tensor_span(values.data(), values.size() * dimensions_per_value<value_type>()) {}

    /** Convenience constructor from a typed pointer and an explicit @p extents list, where rank
     *  equals the list size. An out-of-range rank, empty or greater than @c max_rank_, yields an
     *  empty handle rather than overflowing the fixed-capacity shape storage. */
    constexpr tensor_span(value_type *data, std::initializer_list<size_type> extents) noexcept {
        if (extents.size() == 0 || extents.size() > max_rank_) return; // fail closed, like reshape()
        data_ = reinterpret_cast<byte_t *>(data);
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents.begin(), extents.size());
    }

    /** Convenience constructor from a typed pointer and a fixed-size @p extents array, where rank
     *  equals @c array_rank_. */
    template <std::size_t array_rank_>
    constexpr tensor_span(value_type *data, std::array<size_type, array_rank_> const &extents) noexcept
        requires(array_rank_ <= max_rank_)
        : data_(reinterpret_cast<byte_t *>(data)) {
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents.data(), array_rank_);
    }

    /** Spans storage laid out by a foreign interface, @p byte_strides apart along each of the
     *  @p extents , as a C call hands a base pointer and a row pitch; rank equals
     *  @c array_rank_ . */
    template <std::size_t array_rank_>
    constexpr tensor_span(value_type *data, std::array<size_type, array_rank_> const &extents,
                          std::array<difference_type, array_rank_> const &byte_strides) noexcept
        requires(array_rank_ >= 1 && array_rank_ <= max_rank_)
        : data_(reinterpret_cast<byte_t *>(data)) {
        shape_.rank = array_rank_;
        for (std::size_t i = 0; i != array_rank_; ++i)
            shape_.extents[i] = extents[i], shape_.strides[i] = byte_strides[i];
        shape_.normalize_spare_();
    }

    /** Number of dimensions. */
    constexpr size_type rank() const noexcept { return shape_.rank; }

    /** Extent along the i-th dimension. */
    constexpr size_type extent(size_type i) const noexcept { return shape_.extents[i]; }

    /** Stride in bytes along the i-th dimension, signed. */
    constexpr difference_type stride_bytes(size_type i) const noexcept { return shape_.strides[i]; }

    /** Total number of elements. */
    constexpr size_type numel() const noexcept { return shape_.numel(); }

    /** True if empty. */
    constexpr bool empty() const noexcept { return data_ == nullptr || shape_.numel() == 0; }

    /** Contextual-bool: truthy when the handle is non-empty. Enables the @c if(!view) empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Raw byte pointer. */
    constexpr byte_t *byte_data() const noexcept { return data_; }

    /** Typed pointer, assumes data is contiguous from this pointer. */
    constexpr value_type *data() const noexcept { return reinterpret_cast<value_type *>(data_); }

    /** The storage as C kernels take it: @c raw_t for NumKong's types, else the type itself. */
    constexpr raw_value_type *raw_values_data() const noexcept { return reinterpret_cast<raw_value_type *>(data_); }

    /** Access the shape storage. */
    constexpr shape_storage_<max_rank_> const &shape() const noexcept { return shape_; }

    /** Implicit conversion to const view. */
    constexpr operator tensor_view<value_type_, max_rank_>() const noexcept {
        return {static_cast<byte_t const *>(data_), shape_};
    }

    /** Slice along leading dimension. */
    template <std::integral index_type_>
    constexpr tensor_span slice_leading(index_type_ idx) const noexcept {
        nk_assert_(shape_.rank >= 1);
        if (shape_.rank == 0) return {};
        auto i = resolve_index_(idx, shape_.extents[0]);
        nk_assert_(i < shape_.extents[0]);
        auto offset = static_cast<difference_type>(i) * shape_.strides[0];
        shape_storage_<max_rank_> sub;
        sub.rank = shape_.rank - 1;
        for (size_type d = 0; d < sub.rank; ++d) {
            sub.extents[d] = shape_.extents[d + 1];
            sub.strides[d] = shape_.strides[d + 1];
        }
        sub.normalize_spare_(); // keep [rank, max_rank_) at 1x0 so -flto's speculative divides are harmless
        return {data_ + offset, sub};
    }

    /** Mutable row access, an alias for slice_leading. */
    template <std::integral index_type_>
    constexpr tensor_span row(index_type_ i) const noexcept {
        return slice_leading(i);
    }

    /** Flat logical scalar access — @c constexpr like the other accessors, so it stays
     *  device-callable. */
    template <std::integral index_type_>
    constexpr dimension_ref<value_type_> operator[](index_type_ idx) const noexcept {
        return tensor_flat_lookup_(*this, idx);
    }

    /** Exact multi-dimensional scalar lookup, <tt>t[i, j, k]</tt>. */
    template <std::integral... index_types_>
        requires(sizeof...(index_types_) >= 2)
    constexpr dimension_ref<value_type_> operator[](index_types_... idxs) const noexcept {
        nk_assert_(shape_.rank == sizeof...(index_types_));
        auto coords = resolve_tensor_indices_<value_type_>(shape_, std::index_sequence_for<index_types_...> {},
                                                           idxs...);
        return tensor_lookup_resolved_(*this, std::span<std::size_t const, sizeof...(index_types_)>(coords));
    }

    /** Trailing @c slice returns the same span. */
    constexpr tensor_span operator[](tensor_slice_t) const noexcept { return *this; }

    /** Prefix leading-axis slicing, <tt>t[i, nk::slice]</tt>. Every integral index drops one static
     *  rank. */
    template <typename first_type_, typename second_type_, typename... rest_types_>
        requires(trailing_tensor_slice_args_v<first_type_, second_type_, rest_types_...>)
    constexpr tensor_span<value_type_, sliced_max_rank_<max_rank_, first_type_, second_type_, rest_types_...>()>
    operator[](first_type_ first, second_type_ second, rest_types_... rest) const noexcept {
        return tensor_slice_suffix_(*this, first, second, rest...)
            .template with_max_rank<sliced_max_rank_<max_rank_, first_type_, second_type_, rest_types_...>()>();
    }

    /** The same span under the static rank @p out_rank_, which must hold its runtime rank; an
     *  empty span otherwise. */
    template <std::size_t out_rank_>
    constexpr tensor_span<value_type_, out_rank_> with_max_rank() const noexcept {
        if constexpr (out_rank_ == max_rank_) return *this;
        else {
            nk_assert_(shape_.rank <= out_rank_);
            if (shape_.rank > out_rank_) return {};
            shape_storage_<out_rank_> narrowed;
            narrowed.rank = shape_.rank;
            for (size_type d = 0; d < shape_.rank; ++d) {
                narrowed.extents[d] = shape_.extents[d];
                narrowed.strides[d] = shape_.strides[d];
            }
            narrowed.normalize_spare_();
            return {data_, narrowed};
        }
    }

    /** Rank-0 mutable scalar access. */
    constexpr value_type_ &scalar_ref() const noexcept {
        nk_assert_(shape_.rank == 0);
        nk_assert_(data_ != nullptr);
        return *reinterpret_cast<value_type_ *>(data_);
    }

    /** Rank-0 const scalar access. */
    constexpr value_type_ const &scalar() const noexcept {
        return static_cast<tensor_view<value_type_, max_rank_>>(*this).scalar();
    }

    /** Convert to vector_span; requires rank == 1. */
    constexpr vector_span<value_type> as_vector() const noexcept {
        nk_assert_(shape_.rank == 1);
        if (shape_.rank != 1) return {};
        return {data_, shape_.extents[0], shape_.strides[0]};
    }

    /** Narrow an already-2D handle to a rank-2 type. Requires rank == 2; use reshape<2>({...}) to
     *  collapse a higher-rank tensor. */
    constexpr tensor_span<value_type_, 2> as_matrix() const noexcept {
        nk_assert_(shape_.rank == 2);
        if (shape_.rank != 2) return {};
        shape_storage_<2> matrix_shape;
        matrix_shape.rank = 2;
        matrix_shape.extents[0] = shape_.extents[0];
        matrix_shape.extents[1] = shape_.extents[1];
        matrix_shape.strides[0] = shape_.strides[0];
        matrix_shape.strides[1] = shape_.strides[1];
        return {data_, matrix_shape};
    }

    /** Check if contiguous in memory. */
    constexpr bool is_contiguous() const noexcept { return is_tensor_contiguous_<value_type>(shape_); }

    /** Storage values as a contiguous span; @c unexpected_dimensions_k for a strided span, one
     *  whose last extent ends mid-value, or one past the largest @c std::ptrdiff_t in bytes. */
    constexpr expected<std::span<value_type>> values() const noexcept {
        if (!is_contiguous() || !shape_fills_whole_values_<value_type>(shape_))
            return {{}, status_t::unexpected_dimensions_k};
        if (data_ == nullptr) return {{}, status_t::success_k};
        return {{data(), storage_values_for_shape_<value_type>(shape_)}, status_t::success_k};
    }

    /** Transpose: reverse the order of all dimensions, swapping extents and strides. */
    constexpr tensor_span transpose() const noexcept {
        if constexpr (dimensions_per_value<value_type>() > 1) {
            if (shape_.rank >= 2) return {};
        }
        if (shape_.rank < 2) return *this;
        auto transposed = shape_;
        for (size_type i = 0; i < transposed.rank / 2; ++i) {
            std::swap(transposed.extents[i], transposed.extents[transposed.rank - 1 - i]);
            std::swap(transposed.strides[i], transposed.strides[transposed.rank - 1 - i]);
        }
        return {data_, transposed};
    }

    /** Reshape to new extents, requires contiguous layout and matching element count. The output
     *  rank may differ from the source; pass it as the template argument when narrowing or
     *  widening. Returns an empty span if not contiguous, if element counts don't match, or if the
     *  last extent is not a whole number of storage values. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_span<value_type_, out_rank_> reshape(std::initializer_list<size_type> new_extents) const noexcept {
        auto new_rank = new_extents.size();
        if (!is_contiguous() || new_rank > out_rank_ || new_rank == 0) return {};
        auto new_shape = make_contiguous_shape_<value_type, out_rank_>(new_extents.begin(), new_rank);
        if (!shape_fills_whole_values_<value_type>(new_shape) || !is_tensor_contiguous_<value_type>(new_shape) ||
            storage_values_for_shape_<value_type>(new_shape) != storage_values_for_shape_<value_type>(shape_))
            return {};
        return {data_, new_shape};
    }

    /** Range of mutable sub-spans along the leading dimension. */
    struct rows_spans_t {
        tensor_span parent;
        constexpr axis_iterator<tensor_span> begin() const noexcept { return {parent, 0}; }
        constexpr axis_iterator<tensor_span> end() const noexcept { return {parent, parent.extent(0)}; }
    };

    constexpr rows_spans_t rows() const noexcept { return {*this}; }

    static constexpr std::size_t max_rank = max_rank_;

    /** Mutable element iterator, begin: yields @b (position,ref_or_proxy) pairs. */
    constexpr tensor_span_iterator_<tensor_span> begin() const noexcept { return {const_cast<tensor_span &>(*this)}; }

    /** Mutable element iterator, end. */
    constexpr tensor_span_iterator_<tensor_span> end() const noexcept {
        return {const_cast<tensor_span &>(*this), true};
    }

    /** Number of logical scalar elements. */
    constexpr size_type size() const noexcept { return numel(); }

    /** Mutable dimension-only view. */
    constexpr tensor_dims_view_<tensor_span_iterator_<tensor_span>> dims() const noexcept {
        return {tensor_span_iterator_<tensor_span> {const_cast<tensor_span &>(*this)}, numel()};
    }

    /** Flatten to 1D span, requires contiguous layout. Returns empty span if not contiguous. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_span<value_type_, out_rank_> flatten() const noexcept {
        return reshape<out_rank_>({numel()});
    }

    /** Zero-fill every element; declared here, defined after the free @c fill_zeros. */
    status_t fill_zeros() noexcept;

    /** Fill every element with @p value; declared here, defined after the free @c fill. */
    status_t fill(value_type value) noexcept;

    /** Copy from a same-shape view; declared here, defined after the free @c copy. */
    status_t copy_from(tensor_view<value_type_, max_rank_> input) noexcept;

    /** Remove dimensions of size 1. */
    constexpr tensor_span squeeze() const noexcept {
        auto result = shape_;
        size_type new_rank = 0;
        for (size_type i = 0; i < shape_.rank; ++i) {
            if (shape_.extents[i] != 1) {
                result.extents[new_rank] = shape_.extents[i];
                result.strides[new_rank] = shape_.strides[i];
                ++new_rank;
            }
        }
        if (new_rank == 0) {
            new_rank = 1;
            result.extents[0] = 1;
            result.strides[0] = static_cast<difference_type>(sizeof(value_type));
        }
        result.rank = new_rank;
        result.normalize_spare_(); // the copy of `shape_` may carry zeros in [new_rank, max_rank_)
        return {data_, result};
    }
};

#pragma endregion Tensor Span

#pragma region Byte Views

/**
 *  @brief The bytes a typed @p view spans, as @c std::as_bytes takes a span: the same rank and
 *      outer byte strides, the last extent counting its storage bytes one byte apart.
 *
 *  Empty if the last dimension is strided, ends mid-value, or spans more bytes than the largest
 *  @c std::ptrdiff_t can count.
 */
template <typename value_type_, std::size_t max_rank_>
constexpr tensor_view<std::byte, max_rank_> as_bytes(tensor_view<value_type_, max_rank_> view) noexcept {
    shape_storage_<max_rank_> shape = view.shape();
    if (shape.rank == 0) return {};
    std::size_t const last = shape.rank - 1;
    if (shape.strides[last] != static_cast<std::ptrdiff_t>(sizeof(value_type_))) return {};
    if (!shape_fills_whole_values_<value_type_>(shape)) return {};
    std::size_t const values = dimensions_to_values_<value_type_>(shape.extents[last]);
    if (values > static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(value_type_))
        return {};
    shape.extents[last] = values * sizeof(value_type_);
    shape.strides[last] = 1;
    return {view.byte_data(), shape};
}

/** The read-only bytes a typed @p span spans, as @ref as_bytes of its view. */
template <typename value_type_, std::size_t max_rank_>
constexpr tensor_view<std::byte, max_rank_> as_bytes(tensor_span<value_type_, max_rank_> span) noexcept {
    return as_bytes(tensor_view<value_type_, max_rank_>(span));
}

/** The writable bytes a typed @p span spans, as @c std::as_writable_bytes takes a span, laid out
 *  as @ref as_bytes lays them. */
template <typename value_type_, std::size_t max_rank_>
constexpr tensor_span<std::byte, max_rank_> as_writable_bytes(tensor_span<value_type_, max_rank_> span) noexcept {
    tensor_view<std::byte, max_rank_> const bytes = as_bytes(tensor_view<value_type_, max_rank_>(span));
    return {bytes.byte_data() ? span.byte_data() : nullptr, bytes.shape()};
}

/**
 *  @brief The @p value_type_ values @p bytes hold, the reverse of @c as_bytes : the same rank and
 *      outer byte strides, the last extent counting the logical dimensions its bytes store.
 *
 *  Empty when the last dimension's bytes are strided or end mid-value, or when the base or an
 *  outer stride is misaligned for @p value_type_ .
 */
template <typename value_type_, std::size_t max_rank_>
constexpr tensor_view<value_type_, max_rank_> as_values(tensor_view<std::byte, max_rank_> bytes) noexcept {
    shape_storage_<max_rank_> shape = bytes.shape();
    if (shape.rank == 0) return {};
    std::size_t const last = shape.rank - 1;
    if (shape.strides[last] != 1 || shape.extents[last] % sizeof(value_type_) != 0) return {};
    if (reinterpret_cast<std::uintptr_t>(bytes.byte_data()) % alignof(value_type_) != 0) return {};
    for (std::size_t i = 0; i != last; ++i)
        if (shape.strides[i] % static_cast<std::ptrdiff_t>(alignof(value_type_)) != 0) return {};
    shape.extents[last] = shape.extents[last] / sizeof(value_type_) * dimensions_per_value<value_type_>();
    shape.strides[last] = static_cast<std::ptrdiff_t>(sizeof(value_type_));
    return {bytes.byte_data(), shape};
}

/** The read-only @p value_type_ values a byte @p span holds, as @ref as_values of its view. */
template <typename value_type_, std::size_t max_rank_>
constexpr tensor_view<value_type_, max_rank_> as_values(tensor_span<std::byte, max_rank_> bytes) noexcept {
    return as_values<value_type_>(tensor_view<std::byte, max_rank_>(bytes));
}

/** The writable @p value_type_ values @p bytes hold, laid out as @ref as_values lays them. */
template <typename value_type_, std::size_t max_rank_>
constexpr tensor_span<value_type_, max_rank_> as_writable_values(tensor_span<std::byte, max_rank_> bytes) noexcept {
    tensor_view<value_type_, max_rank_> const values = as_values<value_type_>(tensor_view<std::byte, max_rank_>(bytes));
    return {values.byte_data() ? bytes.byte_data() : nullptr, values.shape()};
}

/** The @p value_type_ values a byte @c std::span holds, as a rank-1 view. */
template <typename value_type_, typename byte_type_, std::size_t extent_>
    requires std::is_same_v<std::remove_const_t<byte_type_>, std::byte>
constexpr tensor_view<value_type_, 1> as_values(std::span<byte_type_, extent_> bytes) noexcept {
    return as_values<value_type_>(tensor_view<std::byte, 1>(std::span<std::byte const>(bytes)));
}

/** The writable @p value_type_ values a byte @c std::span holds, as a rank-1 span. */
template <typename value_type_, std::size_t extent_>
constexpr tensor_span<value_type_, 1> as_writable_values(std::span<std::byte, extent_> bytes) noexcept {
    return as_writable_values<value_type_>(tensor_span<std::byte, 1>(std::span<std::byte>(bytes)));
}

#pragma endregion Byte Views

template <typename value_type_, std::size_t max_rank_, std::size_t extent_>
constexpr dimension_cref<value_type_> tensor_lookup_resolved_(tensor_view<value_type_, max_rank_> input,
                                                              std::span<std::size_t const, extent_> coords) noexcept {
    nk_assert_(input.byte_data() != nullptr);
    nk_assert_(coords.size() == input.rank());
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        nk_assert_(input.rank() > 0); // every axis is reached through its stride, so row slices look up exactly
        auto offset = std::ptrdiff_t {};
        for (std::size_t i = 0; i + 1 < input.rank(); ++i)
            offset += static_cast<std::ptrdiff_t>(coords[i]) * input.stride_bytes(i);
        constexpr auto dims_per_value = dimensions_per_value<value_type_>();
        auto last_index = coords[input.rank() - 1];
        offset += static_cast<std::ptrdiff_t>(last_index / dims_per_value) * input.stride_bytes(input.rank() - 1);
        return dimension_at_<value_type_>(input.byte_data() + offset, last_index % dims_per_value);
    }
    else if constexpr (extent_ != std::dynamic_extent)
        return dimension_at_<value_type_>(
            input.byte_data() + tensor_offset_(input.shape(), coords, std::make_index_sequence<extent_> {}), 0);
    else return dimension_at_<value_type_>(input.byte_data() + input.shape().linearize(coords.data()), 0);
}

template <typename value_type_, std::size_t max_rank_, std::size_t extent_>
constexpr dimension_ref<value_type_> tensor_lookup_resolved_(tensor_span<value_type_, max_rank_> input,
                                                             std::span<std::size_t const, extent_> coords) noexcept {
    nk_assert_(input.byte_data() != nullptr);
    nk_assert_(coords.size() == input.rank());
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        nk_assert_(input.rank() > 0); // every axis is reached through its stride, so row slices look up exactly
        auto offset = std::ptrdiff_t {};
        for (std::size_t i = 0; i + 1 < input.rank(); ++i)
            offset += static_cast<std::ptrdiff_t>(coords[i]) * input.stride_bytes(i);
        constexpr auto dims_per_value = dimensions_per_value<value_type_>();
        auto last_index = coords[input.rank() - 1];
        offset += static_cast<std::ptrdiff_t>(last_index / dims_per_value) * input.stride_bytes(input.rank() - 1);
        return dimension_ref_at_<value_type_>(input.byte_data() + offset, last_index % dims_per_value);
    }
    else if constexpr (extent_ != std::dynamic_extent)
        return dimension_ref_at_<value_type_>(
            input.byte_data() + tensor_offset_(input.shape(), coords, std::make_index_sequence<extent_> {}), 0);
    else return dimension_ref_at_<value_type_>(input.byte_data() + input.shape().linearize(coords.data()), 0);
}

template <typename value_type_, std::size_t max_rank_, typename index_type_>
constexpr dimension_cref<value_type_> tensor_flat_lookup_(tensor_view<value_type_, max_rank_> input,
                                                          index_type_ idx) noexcept {
    nk_assert_(input.byte_data() != nullptr);
    if constexpr (dimensions_per_value<value_type_>() > 1) nk_assert_(input.rank() > 0);
    auto flat = resolve_index_(idx, input.numel());
    nk_assert_(flat < input.numel());
    if constexpr (dimensions_per_value<value_type_>() == 1) {
        if (input.rank() == 0) return input.scalar();
        if constexpr (max_rank_ == 1)
            return dimension_at_<value_type_>(
                input.byte_data() + static_cast<std::ptrdiff_t>(flat) * input.stride_bytes(0), 0);
    }

    std::array<std::size_t, max_rank_> coords {};
    for (std::size_t dim = input.rank(); dim > 0; --dim) {
        auto axis = dim - 1;
        auto extent = input.extent(axis);
        coords[axis] = flat % extent;
        flat /= extent;
    }
    return tensor_lookup_resolved_(input, std::span<std::size_t const>(coords.data(), input.rank()));
}

template <typename value_type_, std::size_t max_rank_, typename index_type_>
constexpr dimension_ref<value_type_> tensor_flat_lookup_(tensor_span<value_type_, max_rank_> input,
                                                         index_type_ idx) noexcept {
    nk_assert_(input.byte_data() != nullptr);
    if constexpr (dimensions_per_value<value_type_>() > 1) nk_assert_(input.rank() > 0);
    auto flat = resolve_index_(idx, input.numel());
    nk_assert_(flat < input.numel());
    if constexpr (dimensions_per_value<value_type_>() == 1) {
        if (input.rank() == 0) return input.scalar_ref();
        if constexpr (max_rank_ == 1)
            return dimension_ref_at_<value_type_>(
                input.byte_data() + static_cast<std::ptrdiff_t>(flat) * input.stride_bytes(0), 0);
    }

    std::array<std::size_t, max_rank_> coords {};
    for (std::size_t dim = input.rank(); dim > 0; --dim) {
        auto axis = dim - 1;
        auto extent = input.extent(axis);
        coords[axis] = flat % extent;
        flat /= extent;
    }
    return tensor_lookup_resolved_(input, std::span<std::size_t const>(coords.data(), input.rank()));
}

template <typename tensor_type_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, tensor_slice_t) noexcept {
    return input;
}

template <typename tensor_type_, std::integral index_type_, typename... rest_types_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, index_type_ idx, rest_types_... rest) noexcept {
    if constexpr (dimensions_per_value<typename tensor_type_::value_type>() > 1) {
        if constexpr (sizeof...(rest_types_) == 1)
            if (input.rank() <= 1) return {};
    }
    if (input.rank() == 0) return {};
    return tensor_slice_suffix_(input.slice_leading(idx), rest...);
}

/**
 *  @brief Byte offset of a recursively-sliced inner view relative to its first row.
 *
 *  Returns @c false when either operand's data pointer is null, meaning the inner slice over-sliced
 *  to an empty tensor, so callers bail before subtracting @p first_row.byte_data() from
 *  inner.byte_data(), which is undefined behavior for a null operand. Shared by the @c all_t and
 *  @c range_t slice overloads.
 */
template <typename tensor_type_>
constexpr bool slice_inner_byte_offset_(tensor_type_ const &inner, tensor_type_ const &first_row,
                                        typename tensor_type_::difference_type &offset) noexcept {
    if (inner.byte_data() == nullptr || first_row.byte_data() == nullptr) return false;
    offset = inner.byte_data() - first_row.byte_data();
    return true;
}

template <typename tensor_type_, typename... rest_types_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, all_t, rest_types_... rest) noexcept {
    // `all` keeps the leading dimension intact — apply remaining args to inner dimensions.
    if (input.rank() == 0) return {};
    using size_type = typename tensor_type_::size_type;
    using difference_type = typename tensor_type_::difference_type;
    using shape_type = std::remove_cvref_t<decltype(input.shape())>;

    auto leading_extent = input.extent(0);
    auto leading_stride = input.stride_bytes(0);

    // Slice the first row to discover the resulting sub-shape.
    auto first_row = input.slice_leading(static_cast<size_type>(0));
    auto inner = tensor_slice_suffix_(first_row, rest...);

    // A degenerate inner (over-sliced to a null/empty tensor) makes the whole `all` slice
    // degenerate; bail before the pointer subtraction, which is UB with a null operand.
    difference_type inner_byte_offset;
    if (!slice_inner_byte_offset_(inner, first_row, inner_byte_offset)) return {};

    // Build the output shape: leading dimension + inner dimensions.
    shape_type result_shape;
    result_shape.rank = 1 + inner.rank();
    result_shape.extents[0] = leading_extent;
    result_shape.strides[0] = leading_stride;
    for (size_type d = 0; d < inner.rank(); ++d) {
        result_shape.extents[1 + d] = inner.extent(d);
        result_shape.strides[1 + d] = inner.stride_bytes(d);
    }
    result_shape.normalize_spare_(); // see shape_storage_::normalize_spare_ — -flto speculative-divide guard

    // The data pointer is the inner slice's offset relative to the first row,
    // applied to the original data pointer.
    using byte_ptr = decltype(input.byte_data());
    return {const_cast<byte_ptr>(input.byte_data() + inner_byte_offset), result_shape};
}

template <typename tensor_type_, typename... rest_types_>
constexpr tensor_type_ tensor_slice_suffix_(tensor_type_ input, range_t r, rest_types_... rest) noexcept {
    if (input.rank() == 0) return {};
    using size_type = typename tensor_type_::size_type;
    using difference_type = typename tensor_type_::difference_type;
    using shape_type = std::remove_cvref_t<decltype(input.shape())>;

    auto leading_extent = input.extent(0);
    auto leading_stride = input.stride_bytes(0);
    auto start = resolve_index_(r.start, leading_extent);
    auto stop = resolve_index_(r.stop, leading_extent);
    auto step = r.step;
    if (step <= 0) return {};

    // An empty range keeps the rank with a zero leading extent, so its `numel()` reads 0, not 1
    auto range_extent = start < stop ? divide_round_up(stop - start, static_cast<size_type>(step)) : size_type {0};
    auto range_stride = leading_stride * static_cast<difference_type>(step);
    auto data_offset = static_cast<difference_type>(start) * leading_stride;

    if constexpr (sizeof...(rest_types_) == 1 &&
                  std::is_same_v<std::tuple_element_t<0, std::tuple<std::remove_cvref_t<rest_types_>...>>,
                                 tensor_slice_t>) {
        // Fast path: range_t followed by just `slice` — no inner recursion needed.
        shape_type result_shape;
        result_shape.rank = input.rank();
        result_shape.extents[0] = range_extent;
        result_shape.strides[0] = range_stride;
        for (size_type d = 1; d < input.rank(); ++d) {
            result_shape.extents[d] = input.extent(d);
            result_shape.strides[d] = input.stride_bytes(d);
        }
        result_shape.normalize_spare_();
        using byte_ptr = decltype(input.byte_data());
        return {const_cast<byte_ptr>(input.byte_data() + data_offset), result_shape};
    }
    else {
        // General path: recurse into inner dimensions (like `all_t` but with narrowed leading).
        auto const shape_row = range_extent != 0 ? start : size_type {0};
        if (shape_row >= leading_extent) return {};
        auto first_row = input.slice_leading(static_cast<size_type>(shape_row));
        auto inner = tensor_slice_suffix_(first_row, rest...);

        // Same degenerate-inner guard as the `all_t` overload: bail before the pointer
        // subtraction, which is UB with a null operand.
        difference_type inner_byte_offset;
        if (!slice_inner_byte_offset_(inner, first_row, inner_byte_offset)) return {};

        shape_type result_shape;
        result_shape.rank = 1 + inner.rank();
        result_shape.extents[0] = range_extent;
        result_shape.strides[0] = range_stride;
        for (size_type d = 0; d < inner.rank(); ++d) {
            result_shape.extents[1 + d] = inner.extent(d);
            result_shape.strides[1 + d] = inner.stride_bytes(d);
        }
        result_shape.normalize_spare_();

        using byte_ptr = decltype(input.byte_data());
        return {const_cast<byte_ptr>(input.byte_data() + data_offset + inner_byte_offset), result_shape};
    }
}

#pragma region Axis Iterator

/**
 *  @brief Random-access iterator over slices along the leading dimension.
 *  @tparam view_type_ Either @c tensor_view or @c tensor_span.
 *
 *  For a rank-2 matrix, iterating yields rank-1 row views/spans.
 *  Dereference calls <tt>parent_.slice_leading(index_)</tt> to produce each sub-view.
 */
template <typename view_type_>
class axis_iterator {
    using value_type = typename view_type_::value_type;
    using difference_type = std::ptrdiff_t;

    byte_t const *data_ = nullptr;
    difference_type stride_ = 0;
    std::size_t index_ = 0;
    view_type_ parent_;

  public:
    using iterator_category = std::random_access_iterator_tag;

    constexpr axis_iterator() noexcept = default;

    constexpr axis_iterator(view_type_ const &parent, std::size_t index) noexcept
        : data_(parent.byte_data()), stride_(parent.stride_bytes(0)), index_(index), parent_(parent) {}

    constexpr view_type_ operator*() const noexcept {
        return parent_.slice_leading(static_cast<difference_type>(index_));
    }

    constexpr axis_iterator &operator++() noexcept {
        ++index_;
        return *this;
    }
    constexpr axis_iterator operator++(int) noexcept {
        auto tmp = *this;
        ++index_;
        return tmp;
    }
    constexpr axis_iterator &operator--() noexcept {
        --index_;
        return *this;
    }
    constexpr axis_iterator operator--(int) noexcept {
        auto tmp = *this;
        --index_;
        return tmp;
    }

    constexpr axis_iterator operator+(difference_type n) const noexcept {
        auto copy = *this;
        copy.index_ += n;
        return copy;
    }
    constexpr axis_iterator operator-(difference_type n) const noexcept {
        auto copy = *this;
        copy.index_ -= n;
        return copy;
    }
    constexpr difference_type operator-(axis_iterator const &other) const noexcept {
        return static_cast<difference_type>(index_) - static_cast<difference_type>(other.index_);
    }

    constexpr bool operator==(axis_iterator const &other) const noexcept { return index_ == other.index_; }
    constexpr bool operator!=(axis_iterator const &other) const noexcept { return index_ != other.index_; }
    constexpr bool operator<(axis_iterator const &other) const noexcept { return index_ < other.index_; }

    constexpr std::size_t index() const noexcept { return index_; }
};

#pragma endregion Axis Iterator

#pragma region Tensor Element Iterators

/**
 *  @brief The walk both element iterators share, over every logical element of a view or span.
 *
 *  The innermost index and the address of the value holding it live in scalars, so a step along a
 *  row indexes no array; the outer indices move, and the address is re-derived, when a row ends.
 */
template <typename parent_type_, typename byte_type_>
class tensor_walk_ {
  protected:
    static constexpr std::size_t max_rank_ = parent_type_::max_rank;
    static constexpr std::size_t dims_per_value_ = dimensions_per_value<typename parent_type_::value_type>();

    parent_type_ parent_ {};
    byte_type_ *value_ = nullptr;
    std::size_t inner_ = 0, inner_extent_ = 0, remaining_ = 0;
    std::ptrdiff_t inner_stride_ = 0;
    std::size_t outer_[max_rank_] = {};

    constexpr tensor_walk_() noexcept = default;
    constexpr tensor_walk_(parent_type_ const &parent, std::size_t remaining) noexcept
        : parent_(parent), value_(parent.byte_data()), remaining_(parent.empty() ? 0 : remaining) {
        if (!parent.rank()) return;
        inner_extent_ = parent.extent(parent.rank() - 1);
        inner_stride_ = parent.stride_bytes(parent.rank() - 1);
    }

    constexpr std::size_t sub_index_() const noexcept { return inner_ % dims_per_value_; }

    constexpr void advance_() noexcept {
        --remaining_;
        if (++inner_ < inner_extent_) {
            if (inner_ % dims_per_value_ == 0) value_ += inner_stride_;
            return;
        }
        inner_ = 0;
        std::size_t const outer = parent_.rank() ? parent_.rank() - 1 : 0;
        for (std::size_t axis = outer; axis > 0 && ++outer_[axis - 1] == parent_.extent(axis - 1); --axis)
            outer_[axis - 1] = 0;
        value_ = parent_.byte_data();
        for (std::size_t axis = 0; axis != outer; ++axis)
            value_ += static_cast<std::ptrdiff_t>(outer_[axis]) * parent_.stride_bytes(axis);
    }

  public:
    using index_type = std::array<std::size_t, max_rank_>;
    using iterator_category = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using size_type = std::size_t;

    constexpr bool operator==(tensor_walk_ const &other) const noexcept { return remaining_ == other.remaining_; }

    constexpr index_type position() const noexcept {
        index_type position {};
        std::size_t const rank = parent_.rank();
        for (std::size_t axis = 0; axis + 1 < rank; ++axis) position[axis] = outer_[axis];
        if (rank) position[rank - 1] = inner_;
        return position;
    }

    constexpr size_type remaining() const noexcept { return remaining_; }
};

/** Forward iterator over every element of a const tensor view, yielding each position beside a
 *  copy of what the view's lookup reads: the value itself, of any type, or a packed raw code. */
template <typename view_type_>
class tensor_view_iterator_ : public tensor_walk_<view_type_, byte_t const> {
    using walk_type_ = tensor_walk_<view_type_, byte_t const>;

  public:
    using scalar_type = dimension_copy<typename view_type_::value_type>;
    using value_type = std::pair<typename walk_type_::index_type, scalar_type>;

    constexpr tensor_view_iterator_() noexcept = default;
    constexpr tensor_view_iterator_(view_type_ const &parent, bool at_end = false) noexcept
        : walk_type_(parent, at_end ? 0 : parent.numel()) {}

    constexpr value_type operator*() const noexcept {
        return {this->position(), dimension_at_<typename view_type_::value_type>(this->value_, this->sub_index_())};
    }

    constexpr tensor_view_iterator_ &operator++() noexcept {
        this->advance_();
        return *this;
    }

    constexpr tensor_view_iterator_ operator++(int) noexcept {
        auto previous = *this;
        this->advance_();
        return previous;
    }
};

/** Forward iterator over every element of a mutable tensor span, yielding each position beside
 *  the reference its lookup returns: a @c T& to a value, or a @c dimension_proxy to a code. */
template <typename span_type_>
class tensor_span_iterator_ : public tensor_walk_<span_type_, byte_t> {
    using walk_type_ = tensor_walk_<span_type_, byte_t>;

  public:
    using value_reference_type = dimension_ref<typename span_type_::value_type>;
    using value_type = std::pair<typename walk_type_::index_type, value_reference_type>;

    constexpr tensor_span_iterator_() noexcept = default;
    constexpr tensor_span_iterator_(span_type_ const &parent, bool at_end = false) noexcept
        : walk_type_(parent, at_end ? 0 : parent.numel()) {}

    constexpr value_type operator*() const noexcept {
        return {this->position(), dimension_ref_at_<typename span_type_::value_type>(this->value_, this->sub_index_())};
    }

    constexpr tensor_span_iterator_ &operator++() noexcept {
        this->advance_();
        return *this;
    }

    constexpr tensor_span_iterator_ operator++(int) noexcept {
        auto previous = *this;
        this->advance_();
        return previous;
    }
};

/**
 *  @brief Adapter view that strips positions from a tensor element iterator, yielding only scalars.
 *
 *  Works with both @c tensor_view_iterator_, which yields scalar copies, and
 *  @c tensor_span_iterator_, which yields references or sub-byte proxies.
 */
template <typename iterator_type_>
struct tensor_dims_view_ {
    iterator_type_ begin_;
    std::size_t size_;

    struct iterator_ {
        iterator_type_ it_;

        constexpr typename iterator_type_::value_type::second_type operator*() const noexcept { return (*it_).second; }
        constexpr iterator_ &operator++() noexcept {
            ++it_;
            return *this;
        }
        constexpr iterator_ operator++(int) noexcept {
            auto tmp = *this;
            ++it_;
            return tmp;
        }
        constexpr bool operator==(iterator_ const &o) const noexcept { return it_ == o.it_; }
        constexpr bool operator!=(iterator_ const &o) const noexcept { return it_ != o.it_; }
    };

    constexpr iterator_ begin() const noexcept { return {begin_}; }

    /** A default-constructed iterator has nothing remaining, so it equals the exhausted one. */
    constexpr iterator_ end() const noexcept { return {iterator_type_ {}}; }
    constexpr std::size_t size() const noexcept { return size_; }
};

#pragma endregion Tensor Element Iterators

#pragma region Tensor

/**
 *  @brief Owning, N-dimensional tensor: allocated once, reshaped freely within its capacity.
 *  @tparam value_type_ Element type.
 *  @tparam allocator_type_ Allocator.
 *  @tparam max_rank_ Maximum number of dimensions.
 *
 *  <tt>resize()</tt> adjusts the *shape* within the allocated <tt>capacity()</tt> and fails beyond it, so
 *  <tt>data()</tt> is stable across resizes — the contract capture-replaying GPU code depends on.
 *  <tt>reserve()</tt> is the explicit opt-in that may reallocate to grow <tt>capacity()</tt>, and thus move
 *  <tt>data()</tt>. Allocate at the worst-case extents, or <tt>reserve()</tt> up front, then <tt>resize()</tt> to
 *  each step's live extents; <tt>clear()</tt> drops back to an empty shape while keeping the buffer.
 */
template <typename value_type_, typename allocator_type_ = heap_allocator<value_type_>, std::size_t max_rank_ = 8>
struct tensor {
    using value_type = value_type_;
    using raw_value_type = typename raw_pod_type<value_type>::type;
    using allocator_type = allocator_type_;
    using alloc_traits = std::allocator_traits<allocator_type_>;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using pointer = value_type_ *;

    using view_type = tensor_view<value_type_, max_rank_>;
    using span_type = tensor_span<value_type_, max_rank_>;
    static constexpr std::size_t max_rank = max_rank_;

  private:
    pointer data_ = nullptr;
    shape_storage_<max_rank_> shape_;
    size_type capacity_ = 0; // Allocated values; the shape may cover any prefix of them.
    [[no_unique_address]] allocator_type_ alloc_;

  public:
    tensor() noexcept = default;

    constexpr explicit tensor(allocator_type_ const &alloc) noexcept : alloc_(alloc) {}

    ~tensor() noexcept {
        if (data_) alloc_traits::deallocate(alloc_, data_, capacity_);
    }

    constexpr tensor(tensor &&other) noexcept
        : data_(std::exchange(other.data_, nullptr)), shape_(std::exchange(other.shape_, {})),
          capacity_(std::exchange(other.capacity_, 0)), alloc_(std::move(other.alloc_)) {}

    tensor &operator=(tensor &&other) noexcept {
        if (this != &other) {
            if (data_) alloc_traits::deallocate(alloc_, data_, capacity_);
            if constexpr (alloc_traits::propagate_on_container_move_assignment::value) alloc_ = std::move(other.alloc_);
            data_ = std::exchange(other.data_, nullptr);
            shape_ = std::exchange(other.shape_, {});
            capacity_ = std::exchange(other.capacity_, 0);
        }
        return *this;
    }

    tensor(tensor const &) = delete;
    tensor &operator=(tensor const &) = delete;

    /** Allocated values — the ceiling <tt>resize()</tt> honors; at least <tt>numel()</tt>. */
    constexpr size_type capacity() const noexcept { return capacity_; }

    /**
     *  @brief Reshape in place to contiguous @p extents, without reallocating: succeeds iff the new
     *      volume fits <tt>capacity()</tt>, the rank fits @c max_rank_ and the last extent is a whole
     *      number of storage values, so <tt>data()</tt> never moves — resizing to a step's live extents is
     *      safe under captured GPU graphs.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k Leaving the shape untouched.
     */
    constexpr status_t resize(std::initializer_list<size_type> extents) noexcept {
        return resize(extents.begin(), extents.size());
    }

    /** Reshape in place from an @p extents array of @p rank dims, mirroring the list overload. */
    constexpr status_t resize(size_type const *extents, size_type rank) noexcept {
        if (rank > max_rank_) return status_t::unexpected_dimensions_k;
        shape_storage_<max_rank_> const resized = make_contiguous_shape_<value_type_, max_rank_>(extents, rank);
        if (!shape_fills_whole_values_<value_type_>(resized) || !is_tensor_contiguous_<value_type_>(resized) ||
            storage_values_for_shape_<value_type_>(resized) > capacity_)
            return status_t::unexpected_dimensions_k;
        shape_ = resized;
        return status_t::success_k;
    }

    /**
     *  @brief Grow the allocated <tt>capacity()</tt> to at least @p values elements. Unlike
     *      <tt>resize()</tt>, this may reallocate and move <tt>data()</tt>; the live <tt>numel()</tt>-storage
     *      elements are preserved. No-op when <tt>capacity() >= values</tt>.
     *
     *  A failed growth leaves the state unchanged.
     */
    status_t reserve(size_type values) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        if (values <= capacity_) return status_t::success_k;
        pointer fresh = alloc_traits::allocate(alloc_, values);
        if (!fresh) return status_t::bad_alloc_k;
        if (data_) {
            size_type const live = storage_values_for_shape_<value_type_>(shape_);
            if (live)
                std::memcpy(static_cast<void *>(fresh), static_cast<void const *>(data_), live * sizeof(value_type_));
            alloc_traits::deallocate(alloc_, data_, capacity_);
        }
        data_ = fresh;
        capacity_ = values;
        return status_t::success_k;
    }

    /** Reset to a logically empty shape, <tt>empty()</tt> becomes true, while keeping <tt>capacity()</tt>, so the
     *  buffer can be refilled via <tt>resize()</tt> without reallocating. Storage only frees when the
     *  tensor is destroyed. */
    constexpr void clear() noexcept {
        size_type const zero = 0;
        shape_ = make_contiguous_shape_<value_type_, max_rank_>(&zero, 1);
    }

    /** Swap contents: data, shape, capacity, and allocator if it propagates on swap. */
    constexpr void swap(tensor &other) noexcept {
        using std::swap;
        swap(data_, other.data_);
        swap(shape_, other.shape_);
        swap(capacity_, other.capacity_);
        if constexpr (alloc_traits::propagate_on_container_swap::value) swap(alloc_, other.alloc_);
    }

    /**
     *  @brief Factory: allocate an uninitialized tensor from an @p extents array of @p rank dims.
     *  @return The tensor, empty for a zero volume.
     *  @warning Contents are uninitialized. Caller must fill before reading.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p rank exceeds @c max_rank_, the last extent is not a whole
     *    number of storage values, or the bytes exceed the largest @c std::ptrdiff_t.
     */
    static expected<tensor> uninitialized(size_type const *extents, size_type rank,
                                          allocator_type_ alloc = {}) noexcept {
        tensor t(alloc);
        if (rank > max_rank_) return {std::move(t), status_t::unexpected_dimensions_k};
        t.shape_ = make_contiguous_shape_<value_type_, max_rank_>(extents, rank);
        if (!shape_fills_whole_values_<value_type_>(t.shape_) || !is_tensor_contiguous_<value_type_>(t.shape_))
            return {tensor(alloc), status_t::unexpected_dimensions_k};
        auto storage_values = storage_values_for_shape_<value_type_>(t.shape_);
        if (storage_values == 0) return {std::move(t), status_t::success_k};
        pointer ptr = alloc_traits::allocate(t.alloc_, storage_values);
        if (!ptr) return {tensor(alloc), status_t::bad_alloc_k};
        t.data_ = ptr;
        t.capacity_ = storage_values;
        return {std::move(t), status_t::success_k};
    }

    /** Factory: zero-initialized tensor from an @p extents array; fails like @c uninitialized. */
    static expected<tensor> zeros(size_type const *extents, size_type rank, allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        auto result = uninitialized(extents, rank, alloc);
        if (!result) return result;
        pointer ptr = result.value.data_;
        size_type storage_values = result.value.capacity_;
        if constexpr (is_memset_zero_safe_v<value_type_>) {
            if (storage_values) std::memset(static_cast<void *>(ptr), 0, storage_values * sizeof(value_type_));
        }
        else
            for (size_type i = 0; i < storage_values; ++i) ptr[i] = value_type_ {};
        return result;
    }

    /** Factory: tensor filled with @p val from an @p extents array; fails like @c uninitialized. */
    static expected<tensor> full(size_type const *extents, size_type rank, value_type_ val,
                                 allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        auto result = uninitialized(extents, rank, alloc);
        if (!result) return result;
        for (size_type i = 0; i < result.value.capacity_; ++i) result.value.data_[i] = val;
        return result;
    }

    /**
     *  @brief Factory: allocate a zero-initialized tensor with the given extents.
     *  @param[in] extents Extents, one per dimension, e.g. <tt>{3, 4}</tt>.
     *  @param[in] alloc Allocator instance.
     *  @return The tensor.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k As @c uninitialized reports.
     */
    static expected<tensor> zeros(std::initializer_list<size_type> extents, allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return zeros(extents.begin(), extents.size(), alloc);
    }

    /**
     *  @brief Factory: allocate a tensor filled with a given value.
     *  @param[in] extents Extents, one per dimension, e.g. <tt>{3, 4}</tt>.
     *  @param[in] val Fill value.
     *  @param[in] alloc Allocator instance.
     *  @return The tensor.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k As @c uninitialized reports.
     */
    static expected<tensor> full(std::initializer_list<size_type> extents, value_type_ val,
                                 allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return full(extents.begin(), extents.size(), val, alloc);
    }

    /**
     *  @brief Factory: allocate an uninitialized tensor.
     *  @param[in] extents Extents, one per dimension, e.g. <tt>{3, 4}</tt>.
     *  @param[in] alloc Allocator instance.
     *  @return The tensor.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k As the pointer overload reports.
     */
    static expected<tensor> uninitialized(std::initializer_list<size_type> extents,
                                          allocator_type_ alloc = {}) noexcept {
        return uninitialized(extents.begin(), extents.size(), alloc);
    }

    /**
     *  @brief Factory: create a rank-1 tensor from an initializer list of values.
     *  @param[in] values Values to fill the tensor with.
     *  @param[in] alloc Allocator instance.
     *  @return The tensor.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k As @c uninitialized reports.
     */
    static expected<tensor> from(std::initializer_list<value_type_> values, allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        auto result = uninitialized({values.size()}, alloc);
        if (!result) return result;
        size_type index = 0;
        for (auto const &value : values) result.value.data_[index++] = value;
        return result;
    }

    /**
     *  @brief Factory: create a rank-2 tensor from a nested initializer list.
     *  @param[in] rows Each inner list is a row. All rows must have the same length.
     *  @param[in] alloc Allocator instance.
     *  @return The tensor, empty for no rows.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k Ragged rows, or as @c uninitialized reports.
     */
    static expected<tensor> from(std::initializer_list<std::initializer_list<value_type_>> rows,
                                 allocator_type_ alloc = {}) noexcept
        requires(max_rank_ >= 2 && a_host_accessible_allocator<allocator_type_>)
    {
        auto num_rows = rows.size();
        if (num_rows == 0) return {tensor(alloc), status_t::success_k};
        auto num_columns = rows.begin()->size();
        for (auto const &row : rows)
            if (row.size() != num_columns) return {tensor(alloc), status_t::unexpected_dimensions_k};
        auto result = uninitialized({num_rows, num_columns}, alloc);
        if (!result) return result;
        size_type index = 0;
        for (auto const &row : rows)
            for (auto const &value : row) result.value.data_[index++] = value;
        return result;
    }

    /** Factory: adopt raw memory, whose @p shape must end in a whole number of storage values. */
    [[nodiscard]] static tensor from_raw(pointer ptr, shape_storage_<max_rank_> const &shape,
                                         allocator_type_ alloc = {}) noexcept {
        nk_assert_(shape_fills_whole_values_<value_type_>(shape));
        tensor t(alloc);
        t.data_ = ptr;
        t.capacity_ = storage_values_for_shape_<value_type_>(shape);
        t.shape_ = shape;
        return t;
    }

    /** Number of dimensions. */
    constexpr size_type rank() const noexcept { return shape_.rank; }

    /** Extent along dimension i. */
    constexpr size_type extent(size_type i) const noexcept { return shape_.extents[i]; }

    /** Stride in bytes along dimension i, signed. */
    constexpr difference_type stride_bytes(size_type i) const noexcept { return shape_.strides[i]; }

    /** Total number of elements. */
    constexpr size_type numel() const noexcept { return shape_.numel(); }

    /** True if empty. */
    constexpr bool empty() const noexcept { return data_ == nullptr || numel() == 0; }

    /** Contextual-bool: truthy when the tensor owns storage. Enables the <tt>if(!t)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Typed pointer to data. */
    constexpr pointer data() noexcept nk_lifetime_bound_ { return data_; }
    constexpr value_type const *data() const noexcept nk_lifetime_bound_ { return data_; }

    /** The storage as C kernels take it: @c raw_t for NumKong's types, else the type itself. */
    constexpr raw_value_type *raw_values_data() noexcept nk_lifetime_bound_ {
        return reinterpret_cast<raw_value_type *>(data_);
    }
    constexpr raw_value_type const *raw_values_data() const noexcept nk_lifetime_bound_ {
        return reinterpret_cast<raw_value_type const *>(data_);
    }

    /** Shape storage. */
    constexpr shape_storage_<max_rank_> const &shape() const noexcept nk_lifetime_bound_ { return shape_; }

    /** Allocator. */
    constexpr allocator_type get_allocator() const noexcept { return alloc_; }

    /** Create an immutable view. */
    constexpr view_type view() const noexcept nk_lifetime_bound_ {
        return {reinterpret_cast<byte_t const *>(data_), shape_};
    }

    /** Create a mutable span. */
    constexpr span_type span() noexcept nk_lifetime_bound_ { return {reinterpret_cast<byte_t *>(data_), shape_}; }

    /** Iterate rows as immutable views. */
    constexpr typename view_type::rows_views_t rows() const noexcept nk_lifetime_bound_ { return view().rows(); }

    /** Iterate rows as mutable spans. */
    constexpr typename span_type::rows_spans_t rows() noexcept nk_lifetime_bound_ { return span().rows(); }

    /** Const element iterator, begin. */
    constexpr tensor_view_iterator_<view_type> begin() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return view().begin();
    }

    /** Const element iterator, end. */
    constexpr tensor_view_iterator_<view_type> end() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return view().end();
    }

    /** Mutable element iterator, begin. */
    constexpr tensor_span_iterator_<span_type> begin() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().begin();
    }

    /** Mutable element iterator, end. */
    constexpr tensor_span_iterator_<span_type> end() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().end();
    }

    /** Number of logical scalar elements. */
    constexpr size_type size() const noexcept { return numel(); }

    /** Const dimension-only view. */
    constexpr tensor_dims_view_<tensor_view_iterator_<view_type>> dims() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return view().dims();
    }

    /** Mutable dimension-only view. */
    constexpr tensor_dims_view_<tensor_span_iterator_<span_type>> dims() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().dims();
    }

    /** Reinterpret as a 2D matrix view or span. Requires rank >= 2. */
    constexpr tensor_view<value_type_, 2> as_matrix() const noexcept nk_lifetime_bound_ { return view().as_matrix(); }
    constexpr tensor_span<value_type_, 2> as_matrix() noexcept nk_lifetime_bound_ { return span().as_matrix(); }

    /** Transpose: reverse dimension order, immutable view. */
    constexpr view_type transpose() const noexcept nk_lifetime_bound_ { return view().transpose(); }

    /** Transpose: reverse dimension order, mutable span. */
    constexpr span_type transpose() noexcept nk_lifetime_bound_ { return span().transpose(); }

    /** Reshape, immutable view. The output rank may differ from the source; pass it as the template
     *  argument when narrowing or widening, given contiguous layout and matching element counts. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_view<value_type_, out_rank_> reshape(std::initializer_list<size_type> new_extents) const noexcept
        nk_lifetime_bound_ {
        return view().template reshape<out_rank_>(new_extents);
    }

    /** Reshape, mutable span. The output rank may differ from the source; pass it as the template
     *  argument when narrowing or widening, given contiguous layout and matching element counts. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_span<value_type_, out_rank_> reshape(std::initializer_list<size_type> new_extents) noexcept
        nk_lifetime_bound_ {
        return span().template reshape<out_rank_>(new_extents);
    }

    /** Check if contiguous in memory. Always true for freshly-constructed tensors. */
    constexpr bool is_contiguous() const noexcept { return view().is_contiguous(); }

    /** Storage values as a contiguous span, refused like @c tensor_view::values. */
    constexpr expected<std::span<value_type const>> values() const noexcept nk_lifetime_bound_ {
        return view().values();
    }

    /** Mutable storage values as a contiguous span, refused like @c tensor_span::values. */
    constexpr expected<std::span<value_type>> values() noexcept nk_lifetime_bound_ { return span().values(); }

    /** Slice along leading dimension, immutable view. */
    template <std::integral index_type_>
    constexpr view_type slice_leading(index_type_ idx) const noexcept nk_lifetime_bound_ {
        return view().slice_leading(idx);
    }

    /** Slice along leading dimension, mutable span. */
    template <std::integral index_type_>
    constexpr span_type slice_leading(index_type_ idx) noexcept nk_lifetime_bound_ {
        return span().slice_leading(idx);
    }

    /** Row access, immutable view, an alias for slice_leading. */
    template <std::integral index_type_>
    constexpr view_type row(index_type_ i) const noexcept nk_lifetime_bound_ {
        return view().slice_leading(i);
    }

    /** Row access, mutable span, an alias for slice_leading. */
    template <std::integral index_type_>
    constexpr span_type row(index_type_ i) noexcept nk_lifetime_bound_ {
        return span().slice_leading(i);
    }

    /** Flat logical scalar access. */
    template <std::integral index_type_>
    constexpr dimension_ref<value_type_> operator[](index_type_ idx) noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        span_type const whole = span();
        return whole[idx];
    }

    /** Const flat logical scalar access. */
    template <std::integral index_type_>
    constexpr dimension_cref<value_type_> operator[](index_type_ idx) const noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        view_type const whole = view();
        return whole[idx];
    }

    /** Exact multi-dimensional scalar lookup, <tt>t[i, j, k]</tt>. */
    template <std::integral... index_types_>
        requires(sizeof...(index_types_) >= 2 && a_host_accessible_allocator<allocator_type_>)
    constexpr dimension_ref<value_type_> operator[](index_types_... idxs) noexcept nk_lifetime_bound_ {
        span_type const whole = span();
        // nvcc's host code keeps only the first index of a multi-argument subscript in a template
        return whole.operator[](idxs...);
    }

    /** Const multidimensional lookup. */
    template <std::integral... index_types_>
        requires(sizeof...(index_types_) >= 2 && a_host_accessible_allocator<allocator_type_>)
    constexpr dimension_cref<value_type_> operator[](index_types_... idxs) const noexcept {
        view_type const whole = view();
        return whole.operator[](idxs...);
    }

    /** Trailing @c slice returns the same tensor view/span category. */
    constexpr span_type operator[](tensor_slice_t) noexcept nk_lifetime_bound_ { return span(); }
    constexpr view_type operator[](tensor_slice_t) const noexcept nk_lifetime_bound_ { return view(); }

    /** Prefix leading-axis slicing, <tt>t[i, nk::slice]</tt>, narrowed like the span's. */
    template <typename first_type_, typename second_type_, typename... rest_types_>
        requires(trailing_tensor_slice_args_v<first_type_, second_type_, rest_types_...>)
    constexpr tensor_span<value_type_, sliced_max_rank_<max_rank_, first_type_, second_type_, rest_types_...>()>
    operator[](first_type_ first, second_type_ second, rest_types_... rest) noexcept nk_lifetime_bound_ {
        span_type const whole = span();
        // nvcc's host code keeps only the first index of a multi-argument subscript in a template
        return whole.operator[](first, second, rest...);
    }

    /** Const prefix leading-axis slicing. */
    template <typename first_type_, typename second_type_, typename... rest_types_>
        requires(trailing_tensor_slice_args_v<first_type_, second_type_, rest_types_...>)
    constexpr tensor_view<value_type_, sliced_max_rank_<max_rank_, first_type_, second_type_, rest_types_...>()>
    operator[](first_type_ first, second_type_ second, rest_types_... rest) const noexcept nk_lifetime_bound_ {
        view_type const whole = view();
        return whole.operator[](first, second, rest...);
    }

    /** Rank-0 mutable scalar access. */
    constexpr value_type_ &scalar_ref() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().scalar_ref();
    }

    /** Rank-0 const scalar access. */
    constexpr value_type_ const &scalar() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return view().scalar();
    }

    /** Convert to a vector view or span; requires rank == 1. */
    constexpr vector_view<value_type> as_vector() const noexcept nk_lifetime_bound_ { return view().as_vector(); }
    constexpr vector_span<value_type> as_vector() noexcept nk_lifetime_bound_ { return span().as_vector(); }

    /** Flatten, immutable view. Requires contiguous layout. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_view<value_type_, out_rank_> flatten() const noexcept nk_lifetime_bound_ {
        return view().template flatten<out_rank_>();
    }

    /** Flatten, mutable span. Requires contiguous layout. */
    template <std::size_t out_rank_ = max_rank_>
    constexpr tensor_span<value_type_, out_rank_> flatten() noexcept nk_lifetime_bound_ {
        return span().template flatten<out_rank_>();
    }

    /** Squeeze, immutable view. Removes size-1 dimensions. */
    constexpr view_type squeeze() const noexcept nk_lifetime_bound_ { return view().squeeze(); }

    /** Squeeze, mutable span. Removes size-1 dimensions. */
    constexpr span_type squeeze() noexcept nk_lifetime_bound_ { return span().squeeze(); }

    /** Zero-fill every element. */
    status_t fill_zeros() noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().fill_zeros();
    }

    /** Fill every element with @p value. */
    status_t fill(value_type value) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().fill(value);
    }

    /** Copy from a same-shape view. */
    status_t copy_from(view_type input) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().copy_from(input);
    }
};

/** Non-member swap. */
template <typename V, typename A, std::size_t R>
constexpr void swap(tensor<V, A, R> &a, tensor<V, A, R> &b) noexcept {
    a.swap(b); // delegate to the O(1) member swap (no realloc; preserves capacity)
}

#pragma endregion Tensor

#pragma region Matrix Aliases

/** 2D owning matrix, max_rank = 2, smaller shape_storage. */
template <typename value_type_, typename allocator_type_ = heap_allocator<value_type_>>
using matrix = tensor<value_type_, allocator_type_, 2>;

/** 2D immutable view. */
template <typename value_type_>
using matrix_view = tensor_view<value_type_, 2>;

/** 2D mutable span. */
template <typename value_type_>
using matrix_span = tensor_span<value_type_, 2>;

#pragma endregion Matrix Aliases

#pragma region Tensor Concepts

/** Read members every tensor handle offers, views, spans and owners alike, matrices included, so
 *  callers reach any of them without converting first. */
template <typename tensor_type_>
concept a_tensor_handle_ = requires(tensor_type_ const &tensor, std::size_t axis) {
    tensor.rank();
    tensor.extent(axis);
    tensor.stride_bytes(axis);
    tensor.numel();
    tensor.size();
    tensor.empty();
    tensor.is_contiguous();
    tensor.data();
    tensor.raw_values_data();
    tensor.values();
    tensor.as_vector();
    tensor.as_matrix();
    tensor.rows();
    tensor.transpose();
    tensor.scalar();
};

/** Write members every mutable tensor handle offers, spans and owners alike. */
template <typename tensor_type_>
concept a_writable_tensor_handle_ = a_tensor_handle_<tensor_type_> &&
                                    requires(
                                        tensor_type_ &tensor, typename tensor_type_::value_type value,
                                        tensor_view<typename tensor_type_::value_type, tensor_type_::max_rank> input) {
                                        tensor.fill_zeros();
                                        tensor.fill(value);
                                        tensor.copy_from(input);
                                        tensor.scalar_ref();
                                    };

static_assert(a_tensor_handle_<tensor_view<f32_t>> && a_writable_tensor_handle_<tensor_span<f32_t>> &&
                  a_writable_tensor_handle_<tensor<f32_t>> && a_tensor_handle_<matrix_view<u4x2_t>> &&
                  a_writable_tensor_handle_<matrix_span<u4x2_t>> && a_writable_tensor_handle_<matrix<u4x2_t>>,
              "every tensor handle offers the same members, so callers never convert one to reach a member");

#pragma endregion Tensor Concepts

#pragma region Operands

template <typename format_, std::size_t max_rank_ = 8>
struct block_scaled_tensor_view;
template <typename format_, std::size_t max_rank_ = 8>
struct block_scaled_tensor_span;

/** The dtype an operand stores, or @p explicit_type_ when raw storage needs one named. */
template <typename operand_type_, typename explicit_type_ = void>
using dtype_of = typename std::indirectly_readable_traits<std::conditional_t<
    std::is_void_v<explicit_type_>, std::remove_cvref_t<operand_type_>, explicit_type_ *>>::value_type;

/** Containers that hand out their storage values as one checked span, like the tensors. */
template <typename operand_type_>
concept a_values_holder_ = requires(operand_type_ &operand) { operand.values(); };

/** Containers that count storage values apart from their dimensions, like sub-byte vectors. */
template <typename operand_type_>
concept a_storage_counter_ = requires(operand_type_ &operand) { operand.size_values(); };

/** Runs with one stride between neighbours, chosen at runtime, like vector views and spans. */
template <typename operand_type_>
concept a_strided_run_ = requires(operand_type_ &operand) { operand.stride_bytes(); };

/** Tensors that lend a view of themselves, owners and spans. */
template <typename operand_type_>
concept a_view_lender_ = requires(operand_type_ const &operand) { operand.view(); };

/** The storage values of a run, or of a rank-1 tensor, as one span; strided views and tensors of
 *  other ranks refuse with @c unexpected_dimensions_k. */
template <typename value_type_, typename vector_type_>
constexpr expected<std::span<value_type_>> values_of(vector_type_ &&vector) noexcept {
    if constexpr (a_tensor_layout<std::remove_cvref_t<vector_type_>>)
        if (vector.rank() != 1) return {{}, status_t::unexpected_dimensions_k};
    if constexpr (a_values_holder_<std::remove_reference_t<vector_type_>>) {
        auto const [values, status] = vector.values();
        return {{reinterpret_cast<value_type_ *>(values.data()), values.size()}, status};
    }
    else if constexpr (a_storage_counter_<std::remove_reference_t<vector_type_>>)
        return {{reinterpret_cast<value_type_ *>(std::data(vector)), vector.size_values()}, status_t::success_k};
    else return {{reinterpret_cast<value_type_ *>(std::data(vector)), std::size(vector)}, status_t::success_k};
}

/** The body of @c view_of and @c span_of: a view of a const operand, a span of a mutable one. */
template <typename value_type_, std::size_t max_rank_, typename operand_type_,
          typename tensor_type_ = std::conditional_t<
              std::is_const_v<operand_type_>, tensor_view<value_type_, max_rank_>, tensor_span<value_type_, max_rank_>>>
constexpr expected<tensor_type_> tensor_of_(operand_type_ &operand) noexcept {
    using byte_pointer_t = std::conditional_t<std::is_const_v<operand_type_>, byte_t const *, byte_t *>;
    using element_t = std::conditional_t<std::is_const_v<operand_type_>, value_type_ const, value_type_>;
    shape_storage_<max_rank_> shape;
    if constexpr (a_tensor_layout<std::remove_const_t<operand_type_>>) {
        if (operand.rank() > max_rank_) return {{}, status_t::unexpected_dimensions_k};
        shape.rank = operand.rank();
        for (std::size_t axis = 0; axis != shape.rank; ++axis)
            shape.extents[axis] = operand.extent(axis), shape.strides[axis] = operand.stride_bytes(axis);
        shape.normalize_spare_();
        return {{reinterpret_cast<byte_pointer_t>(std::data(operand)), shape}, status_t::success_k};
    }
    else if constexpr (a_strided_run_<operand_type_>) {
        if (operand.is_contiguous()) {
            auto const [values, status] = values_of<element_t>(operand);
            return {tensor_type_(values), status};
        }
        shape.rank = 1, shape.extents[0] = operand.size(), shape.strides[0] = operand.stride_bytes();
        shape.normalize_spare_();
        return {{reinterpret_cast<byte_pointer_t>(std::data(operand)), shape}, status_t::success_k};
    }
    else {
        auto const [values, status] = values_of<element_t>(operand);
        return {tensor_type_(values), status};
    }
}

/** An operand as a tensor view: NumKong's tensors and vector views keep their shape and strides,
 *  every other run becomes a rank-1 tensor of its contiguous values. */
template <a_plain_dtype dtype_, std::size_t max_rank_ = 8, a_run_of_<dtype_> operand_type_>
constexpr expected<tensor_view<dtype_, max_rank_>> view_of(operand_type_ const &operand) noexcept {
    return tensor_of_<dtype_, max_rank_>(operand);
}

/** A block-scaled operand as a view of both planes, codes and scales. */
template <a_block_scaled_dtype dtype_, std::size_t max_rank_ = 8, typename operand_type_>
    requires std::same_as<typename operand_type_::value_type, dtype_> &&
             (requires(operand_type_ const &operand) { operand.block_scales(); } ||
              requires(operand_type_ const &operand) { operand.cref(); })
constexpr expected<block_scaled_tensor_view<dtype_, max_rank_>> view_of(operand_type_ const &operand) noexcept {
    if constexpr (!a_tensor_layout<operand_type_>) {
        if (!operand.is_contiguous() || !fills_whole_values_<dtype_>(operand.size()))
            return {{}, status_t::unexpected_dimensions_k};
        auto const row = operand.cref();
        using code_t = typename dtype_::element_t;
        using scale_t = typename dtype_::scale_t;
        return {{{reinterpret_cast<code_t const *>(row.elements), operand.size()},
                 {reinterpret_cast<scale_t const *>(row.scales), operand.size() / dimensions_per_value<dtype_>()}},
                status_t::success_k};
    }
    else if (operand.rank() > max_rank_) return {{}, status_t::unexpected_dimensions_k};
    else if constexpr (a_view_lender_<operand_type_>)
        return {operand.view().template with_max_rank<max_rank_>(), status_t::success_k};
    else return {operand.template with_max_rank<max_rank_>(), status_t::success_k};
}

/** Any run of values @c view_of reads as @p dtype_, or as its own value type when @p dtype_ is
 *  void: a standard container, a C array, or a tensor of any rank, block-scaled ones included. */
template <typename vector_type_, typename dtype_ = void>
concept a_readable_vector_of = requires(vector_type_ const &vector) {
    view_of<dtype_of<vector_type_, dtype_>>(vector);
};

/** A readable run with a rank, extents and strides of its own, as matrix verbs take. */
template <typename tensor_type_, typename dtype_ = void>
concept a_readable_tensor_of = a_tensor_layout<tensor_type_> && a_readable_vector_of<tensor_type_, dtype_>;

/** The writable twin of @c view_of. */
template <typename value_type_, typename operand_type_>
    requires(!std::is_const_v<operand_type_>)
constexpr expected<tensor_span<value_type_>> span_of(operand_type_ &operand) noexcept {
    return tensor_of_<value_type_, 8>(operand);
}

/** Whether a matrix holds one value per cell in rows, possibly separated by padding, so a kernel
 *  can read or write it row by row. */
template <typename matrix_type_>
constexpr bool is_row_major(matrix_type_ const &matrix) noexcept {
    constexpr std::size_t bytes = sizeof(*matrix.data());
    return matrix.rank() == 2 && matrix.stride_bytes(1) == bytes && matrix.stride_bytes(0) >= 0 &&
           (matrix.extent(0) < 2 || static_cast<std::size_t>(matrix.stride_bytes(0)) / bytes >= matrix.extent(1));
}

#pragma endregion Operands

#pragma region Scaled Tensor

/**
 *  @brief A block-scaled tensor = packed micro-float @b elements + per-block @b scales + an
 *      optional per-tensor @b scale, all on the last, quantized, axis.
 *
 *  Composes two ordinary tensors rather than inventing a parallel container family:
 *
 *  @verbatim
 *  - elements()   — tensor<format::element_t>   of the logical shape, packed sub-byte.
 *  - block_scales()   — tensor<format::scale_t>   of the same shape with the last extent
 *    divided by block_size  ; one scale per block.
 *  - tensor_scale()   — a scalar f32_t   multiplier, NVFP4 only; the call is removed by a
 *    requires   clause for the MX family, which has no per-tensor scale.
 *  @endverbatim
 *
 *  Because the scales are a real reduced-shape tensor, slicing reuses the tensor machinery and
 *  slices both components in lockstep; a last-axis, column, range is divided by @c block_size.
 *  Encode / decode / transcode all go through <tt>cast()</tt> in <tt>cast.hpp</tt>;
 *  @c block_scaled_tensor itself is pure storage and never calls a kernel.
 *  The struct-of-arrays layout is exactly the NVFP4/MXFP8 GPU representation — <tt>elements()</tt>
 *  and <tt>block_scales()</tt> each export a DLPack / CUDA-array interface for zero-copy access.
 *
 *  Shape convention: <tt>elements()</tt> reports the @b logical shape @b [rows,columns] because its value
 *  type is the sub-byte-aware packed scalar, e.g. @c e2m1x2_t, so <tt>extent(last)</tt> is the element
 *  count even though storage is packed. Array-protocol bindings without a sub-byte scalar — the
 *  Python <tt>BlockScaledTensor.elements</tt> ndarray, Rust's packed slice — instead expose the @b packed
 *  byte shape @b [rows,columns] with the column extent scaled by element_bits/8, same bytes,
 *  reported per their type system.
 *
 *  @tparam format_ Block-scaled format tag of @c types.hpp: @c nvfp4_t, @c mxfp4_t, … @c mxint8_t.
 */
template <typename format_, typename element_allocator_, typename scale_allocator_, std::size_t max_rank_>
struct block_scaled_tensor;

/** Non-owning, immutable view of a block-scaled tensor. */
template <typename format_, std::size_t max_rank_>
struct block_scaled_tensor_view {
    using value_type = format_;
    using code_type = typename format_::element_t;
    using scale_type = typename format_::scale_t;
    using cref_type = typename format_::cref_t;
    using element_view_type = tensor_view<code_type, max_rank_>;
    using scale_view_type = tensor_view<scale_type, max_rank_>;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

    static constexpr size_type block_size = format_::dimensions_per_value();

  private:
    template <typename, std::size_t>
    friend struct block_scaled_tensor_view;

    cref_type operand_ {};
    shape_storage_<max_rank_> elements_shape_ {};
    shape_storage_<max_rank_> block_scales_shape_ {};

    constexpr block_scaled_tensor_view(cref_type const &tensor, element_view_type elements,
                                       scale_view_type block_scales) noexcept
        : operand_(tensor), elements_shape_(elements.shape()), block_scales_shape_(block_scales.shape()) {
        operand_.elements = elements.raw_values_data();
        operand_.scales = block_scales.raw_values_data();
    }

  public:
    constexpr block_scaled_tensor_view() noexcept = default;

    /** Borrows both planes and the optional NVFP4 multiplier for the lifetime of every queued use.
     *  A null multiplier denotes one. On a device, supply storage the device can read. */
    constexpr block_scaled_tensor_view(element_view_type elements, scale_view_type block_scales,
                                       f32_t const *tensor_scale = nullptr) noexcept
        : block_scaled_tensor_view(cref_type {}, elements, block_scales) {
        if constexpr (format_::has_tensor_scale()) operand_.tensor_scale = tensor_scale ? &tensor_scale->raw_ : nullptr;
    }

    /** Number of dimensions. */
    constexpr size_type rank() const noexcept { return elements_shape_.rank; }

    /** Logical extent along dimension i. */
    constexpr size_type extent(size_type i) const noexcept { return elements().extent(i); }

    /** Bytes of codes between neighbours along dimension i; @c cref_type documents the scales. */
    constexpr difference_type stride_bytes(size_type i) const noexcept { return elements().stride_bytes(i); }

    /** Total number of logical elements. */
    constexpr size_type numel() const noexcept { return elements().numel(); }

    /** The same count, as @c std::size reads it. */
    constexpr size_type size() const noexcept { return numel(); }

    /** True if empty. */
    constexpr bool empty() const noexcept { return elements().empty(); }

    /** Contextual-bool: truthy when the handle is non-empty. Enables the <tt>if(!view)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Immutable view of the packed micro-float elements, DLPack/CAI-exportable. */
    constexpr element_view_type elements() const noexcept {
        return {reinterpret_cast<byte_t const *>(operand_.elements), elements_shape_};
    }

    /** Immutable view of the per-block scales, one per @c block_size on the last axis. */
    constexpr scale_view_type block_scales() const noexcept {
        return {reinterpret_cast<byte_t const *>(operand_.scales), block_scales_shape_};
    }

    /** Whether the code and scale planes describe the same whole blocks, including row padding. */
    constexpr bool is_packed() const noexcept {
        element_view_type const codes = elements();
        scale_view_type const scales = block_scales();
        if (!rank() || scales.rank() != rank()) return false;
        constexpr difference_type block_bytes = block_size / dimensions_per_value<code_type>() * sizeof(code_type);
        size_type const last = rank() - 1;
        if (extent(last) % block_size || scales.extent(last) != extent(last) / block_size ||
            codes.stride_bytes(last) != sizeof(code_type) || scales.stride_bytes(last) != sizeof(scale_type))
            return false;
        for (size_type axis = 0; axis < last; ++axis) {
            difference_type const pitch = codes.stride_bytes(axis);
            if (extent(axis) != scales.extent(axis) || pitch < 0 || pitch % block_bytes ||
                pitch / block_bytes != scales.stride_bytes(axis) / static_cast<difference_type>(sizeof(scale_type)))
                return false;
        }
        return true;
    }

    /** The C operand of the first value, as kernels take it in place of an element pointer. */
    constexpr cref_type const *data() const noexcept { return &operand_; }

    /** The storage as C kernels take it, the same operand as @c data. */
    constexpr cref_type const *raw_values_data() const noexcept { return &operand_; }

    /** The C operand borrows the code, block scale and optional tensor scale buffers. */
    constexpr cref_type cref() const noexcept { return operand_; }

    /** Read the NVFP4 multiplier from host-accessible storage. */
    constexpr f32_t tensor_scale() const noexcept
        requires(format_::has_tensor_scale())
    {
        return operand_.tensor_scale ? f32_t(*operand_.tensor_scale) : f32_t(1.0f);
    }

    /** The same view with another rank ceiling, which its rank must fit. */
    template <std::size_t out_rank_>
    constexpr block_scaled_tensor_view<format_, out_rank_> with_max_rank() const noexcept {
        return {operand_, elements().template with_max_rank<out_rank_>(),
                block_scales().template with_max_rank<out_rank_>()};
    }

    /** Slice along the leading axis, rank-reducing; shares the per-tensor scale. */
    template <std::integral index_type_>
    constexpr block_scaled_tensor_view slice_leading(index_type_ i) const noexcept {
        return {operand_, elements().slice_leading(i), block_scales().slice_leading(i)};
    }

    /** Row access, an alias for @c slice_leading. */
    template <std::integral index_type_>
    constexpr block_scaled_tensor_view row(index_type_ i) const noexcept {
        return slice_leading(i);
    }

    /**
     *  @brief Block-aligned last-axis (column) range; preserves every leading axis. Zero-copy.
     *
     *  @p start and @p stop must be multiples of @c block_size so both the element and the scale
     *  offsets stay integral and land on container boundaries, essential for packed sub-byte
     *  elements. Returns an empty view otherwise; materialize sub-block ranges with <tt>cast()</tt> first.
     */
    constexpr block_scaled_tensor_view columns(size_type start, size_type stop) const noexcept {
        auto r = rank();
        if (r == 0 || stop <= start || !fills_whole_values_<format_>(start) || !fills_whole_values_<format_>(stop))
            return {};
        size_type const last = r - 1;
        if (stop > extent(last)) return {};

        shape_storage_<max_rank_> element_shape = elements_shape_;
        auto element_offset = static_cast<difference_type>(start / dimensions_per_value<code_type>()) *
                              static_cast<difference_type>(sizeof(code_type));
        element_shape.extents[last] = stop - start;
        element_view_type element_tile {elements().byte_data() + element_offset, element_shape};

        shape_storage_<max_rank_> scale_shape = block_scales_shape_;
        auto scale_offset = static_cast<difference_type>(start / block_size) *
                            static_cast<difference_type>(sizeof(scale_type));
        scale_shape.extents[last] = (stop - start) / block_size;
        scale_view_type scale_tile {block_scales().byte_data() + scale_offset, scale_shape};

        return {operand_, element_tile, scale_tile};
    }

    /** Forward iterator over leading-axis row views. */
    struct row_iterator_t {
        block_scaled_tensor_view parent;
        size_type index;
        constexpr block_scaled_tensor_view operator*() const noexcept { return parent.row(index); }
        constexpr row_iterator_t &operator++() noexcept {
            ++index;
            return *this;
        }
        constexpr bool operator!=(row_iterator_t const &other) const noexcept { return index != other.index; }
    };

    /** Leading-axis rows borrow the same per-tensor scale. */
    struct rows_views_t {
        block_scaled_tensor_view parent;
        constexpr row_iterator_t begin() const noexcept { return {parent, 0}; }
        constexpr row_iterator_t end() const noexcept { return {parent, parent.extent(0)}; }
    };

    constexpr rows_views_t rows() const noexcept { return {*this}; }
};

/** Non-owning, mutable span of a block-scaled tensor, a write target for <tt>cast()</tt>. */
template <typename format_, std::size_t max_rank_>
struct block_scaled_tensor_span {
    using value_type = format_;
    using code_type = typename format_::element_t;
    using scale_type = typename format_::scale_t;
    using element_span_type = tensor_span<code_type, max_rank_>;
    using scale_span_type = tensor_span<scale_type, max_rank_>;
    using view_type = block_scaled_tensor_view<format_, max_rank_>;
    using size_type = std::size_t;

    static constexpr size_type block_size = format_::dimensions_per_value();

  private:
    element_span_type elements_;
    scale_span_type block_scales_;
    f32_t *tensor_scale_ = nullptr;

  public:
    constexpr block_scaled_tensor_span() noexcept = default;
    constexpr block_scaled_tensor_span(element_span_type elements, scale_span_type block_scales,
                                       f32_t *tensor_scale = nullptr) noexcept
        : elements_(elements), block_scales_(block_scales), tensor_scale_(tensor_scale) {}

    constexpr size_type rank() const noexcept { return elements_.rank(); }
    constexpr size_type extent(size_type i) const noexcept { return elements_.extent(i); }
    constexpr std::ptrdiff_t stride_bytes(size_type i) const noexcept { return elements_.stride_bytes(i); }
    constexpr size_type numel() const noexcept { return elements_.numel(); }
    constexpr bool empty() const noexcept { return elements_.empty(); }

    /** Contextual-bool: truthy when the handle is non-empty. Enables the <tt>if(!span)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Mutable span of the packed micro-float elements. */
    constexpr element_span_type elements() const noexcept { return elements_; }

    /** Mutable span of the per-block scales. */
    constexpr scale_span_type block_scales() const noexcept { return block_scales_; }

    /** Pointer to the per-tensor multiplier slot, NVFP4 only; kernels write it here. */
    constexpr f32_t *tensor_scale_slot() const noexcept
        requires(format_::has_tensor_scale())
    {
        return tensor_scale_;
    }

    /** Whether the two writable planes describe the same whole blocks. */
    constexpr bool is_packed() const noexcept { return view().is_packed(); }

    /** The writable C operand, including the slot for the derived NVFP4 scale. */
    constexpr typename format_::ref_t ref() const noexcept {
        if constexpr (format_::has_tensor_scale())
            return {elements_.raw_values_data(), block_scales_.raw_values_data(),
                    tensor_scale_ ? &tensor_scale_->raw_ : nullptr};
        else return {elements_.raw_values_data(), block_scales_.raw_values_data()};
    }

    /** Decay to an immutable view. */
    constexpr view_type view() const noexcept {
        return {element_view_of_(elements_), scale_view_of_(block_scales_), tensor_scale_};
    }

  private:
    constexpr static tensor_view<code_type, max_rank_> element_view_of_(element_span_type s) noexcept {
        return {s.byte_data(), s.shape()};
    }
    constexpr static tensor_view<scale_type, max_rank_> scale_view_of_(scale_span_type s) noexcept {
        return {s.byte_data(), s.shape()};
    }
};

/** Owning, allocating block-scaled tensor. */
template <typename format_, typename element_allocator_ = heap_allocator<typename format_::element_t>,
          typename scale_allocator_ = heap_allocator<typename format_::scale_t>, std::size_t max_rank_ = 8>
struct block_scaled_tensor {
    using value_type = format_;
    using code_type = typename format_::element_t;
    using scale_type = typename format_::scale_t;
    using element_tensor_type = tensor<code_type, element_allocator_, max_rank_>;
    using scale_tensor_type = tensor<scale_type, scale_allocator_, max_rank_>;
    using view_type = block_scaled_tensor_view<format_, max_rank_>;
    using span_type = block_scaled_tensor_span<format_, max_rank_>;
    using size_type = std::size_t;

    static constexpr size_type block_size = format_::dimensions_per_value();

  private:
    element_tensor_type elements_;
    scale_tensor_type block_scales_;
    f32_t tensor_scale_ = 1.0f;

    block_scaled_tensor(element_tensor_type elements, scale_tensor_type block_scales, f32_t tensor_scale) noexcept
        : elements_(std::move(elements)), block_scales_(std::move(block_scales)), tensor_scale_(tensor_scale) {}

  public:
    block_scaled_tensor() noexcept = default;
    block_scaled_tensor(block_scaled_tensor &&) noexcept = default;
    block_scaled_tensor &operator=(block_scaled_tensor &&) noexcept = default;
    block_scaled_tensor(block_scaled_tensor const &) = delete;
    block_scaled_tensor &operator=(block_scaled_tensor const &) = delete;

    /**
     *  @brief Factory: allocate an uninitialized block-scaled tensor with the given extents.
     *  @param[in] extents Logical extents; the last one must be a multiple of @c block_size.
     *  @param[in] rank Number of extents.
     *  @param[in] element_alloc Allocator of the element tensor.
     *  @param[in] scale_alloc Allocator of the block-scale tensor.
     *  @return The tensor.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A bad rank or an unaligned last extent.
     */
    static expected<block_scaled_tensor> uninitialized(size_type const *extents, size_type rank,
                                                       element_allocator_ element_alloc = {},
                                                       scale_allocator_ scale_alloc = {}) noexcept {
        block_scaled_tensor failure(element_tensor_type(element_alloc), scale_tensor_type(scale_alloc), 1.0f);
        if (rank == 0 || rank > max_rank_ || !fills_whole_values_<format_>(extents[rank - 1]))
            return {std::move(failure), status_t::unexpected_dimensions_k};
        size_type scale_extents[max_rank_];
        for (size_type d = 0; d < rank; ++d) scale_extents[d] = extents[d];
        scale_extents[rank - 1] = extents[rank - 1] / block_size;

        auto elements = element_tensor_type::uninitialized(extents, rank, element_alloc);
        if (!elements) return {std::move(failure), elements.status};
        auto block_scales = scale_tensor_type::uninitialized(scale_extents, rank, scale_alloc);
        if (!block_scales) return {std::move(failure), block_scales.status};
        return {block_scaled_tensor(std::move(elements.value), std::move(block_scales.value), 1.0f),
                status_t::success_k};
    }

    /** Allocate from an @p extents list; see the pointer overload for the failure statuses. */
    static expected<block_scaled_tensor> uninitialized(std::initializer_list<size_type> extents,
                                                       element_allocator_ element_alloc = {},
                                                       scale_allocator_ scale_alloc = {}) noexcept {
        return uninitialized(extents.begin(), extents.size(), element_alloc, scale_alloc);
    }

    /**
     *  @brief Adopt already-built component tensors and a per-tensor scale.
     *  @return The tensor.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p block_scales isn't shaped like @p elements with the last
     *    extent divided by @c block_size.
     */
    static expected<block_scaled_tensor> from_components(element_tensor_type elements, scale_tensor_type block_scales,
                                                         f32_t tensor_scale = 1.0f) noexcept {
        size_type const rank = elements.rank();
        bool shaped = rank != 0 && block_scales.rank() == rank &&
                      elements.extent(rank - 1) == block_scales.extent(rank - 1) * block_size;
        for (size_type d = 0; shaped && d + 1 < rank; ++d) shaped = elements.extent(d) == block_scales.extent(d);
        if (!shaped)
            return {block_scaled_tensor(element_tensor_type(elements.get_allocator()),
                                        scale_tensor_type(block_scales.get_allocator()), 1.0f),
                    status_t::unexpected_dimensions_k};
        return {block_scaled_tensor(std::move(elements), std::move(block_scales), tensor_scale), status_t::success_k};
    }

    constexpr size_type rank() const noexcept { return elements_.rank(); }
    constexpr size_type extent(size_type i) const noexcept { return elements_.extent(i); }
    constexpr std::ptrdiff_t stride_bytes(size_type i) const noexcept { return elements_.stride_bytes(i); }
    constexpr size_type numel() const noexcept { return elements_.numel(); }
    constexpr bool empty() const noexcept { return elements_.empty(); }

    /** Contextual-bool: truthy when the tensor owns storage. Enables the <tt>if(!t)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Allocated logical-element capacity — the ceiling coordinated <tt>resize()</tt> honors. */
    constexpr size_type capacity() const noexcept { return elements_.capacity(); }

    /**
     *  @brief Reshape in place to @p extents whose last dimension is a multiple of @c block_size,
     *      resizing both tensors without reallocating.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k Leaving both untouched, if the rank is bad, the last extent is
     *    not block-aligned, or either component's capacity is exceeded.
     */
    constexpr status_t resize(size_type const *extents, size_type rank) noexcept {
        if (rank == 0 || rank > max_rank_) return status_t::unexpected_dimensions_k;
        if (!fills_whole_values_<format_>(extents[rank - 1])) return status_t::unexpected_dimensions_k;
        size_type scale_extents[max_rank_];
        for (size_type d = 0; d < rank; ++d) scale_extents[d] = extents[d];
        scale_extents[rank - 1] = extents[rank - 1] / block_size;
        // Pre-check both fit so we never apply a half-resize that would desync elements/scales.
        auto const elem_shape = make_contiguous_shape_<code_type, max_rank_>(extents, rank);
        auto const scale_shape = make_contiguous_shape_<scale_type, max_rank_>(scale_extents, rank);
        if (!is_tensor_contiguous_<code_type>(elem_shape) ||
            storage_values_for_shape_<code_type>(elem_shape) > elements_.capacity())
            return status_t::unexpected_dimensions_k;
        if (storage_values_for_shape_<scale_type>(scale_shape) > block_scales_.capacity())
            return status_t::unexpected_dimensions_k;
        [[maybe_unused]] status_t const elements_resized = elements_.resize(extents, rank);
        [[maybe_unused]] status_t const scales_resized = block_scales_.resize(scale_extents, rank);
        return status_t::success_k;
    }

    /** @copydoc resize(size_type const *, size_type) */
    constexpr status_t resize(std::initializer_list<size_type> extents) noexcept {
        return resize(extents.begin(), extents.size());
    }

    /**
     *  @brief Grow capacity to at least @p values logical elements, plus the matching per-block
     *      scales; may reallocate/move the component buffers. No-op when already large enough.
     */
    status_t reserve(size_type values) noexcept
        requires(a_host_accessible_allocator<element_allocator_> && a_host_accessible_allocator<scale_allocator_>)
    {
        if (status_t status = elements_.reserve(values); failed(status)) return status;
        return block_scales_.reserve(divide_round_up<block_size>(values));
    }

    /** Drop to an empty shape while keeping both component capacities. */
    constexpr void clear() noexcept {
        elements_.clear();
        block_scales_.clear();
    }

    /** Swap contents: both component tensors and the per-tensor scale. */
    constexpr void swap(block_scaled_tensor &other) noexcept {
        elements_.swap(other.elements_);
        block_scales_.swap(other.block_scales_);
        using std::swap;
        swap(tensor_scale_, other.tensor_scale_);
    }

    /** Immutable component accessors. */
    constexpr typename element_tensor_type::view_type elements() const noexcept nk_lifetime_bound_ {
        return elements_.view();
    }
    constexpr typename scale_tensor_type::view_type block_scales() const noexcept nk_lifetime_bound_ {
        return block_scales_.view();
    }

    /** Per-tensor multiplier, NVFP4 only, absent for the MX family. <tt>cast()</tt> derives and writes it
     *  on encode through <tt>span().tensor_scale_slot()</tt>. */
    f32_t tensor_scale() const noexcept
        requires(format_::has_tensor_scale())
    {
        return tensor_scale_;
    }

    /** Immutable whole-tensor view. */
    constexpr view_type view() const noexcept nk_lifetime_bound_ {
        return {elements_.view(), block_scales_.view(), &tensor_scale_};
    }

    /** Mutable whole-tensor span, writes through to the per-tensor scale. */
    constexpr span_type span() noexcept nk_lifetime_bound_ {
        return {elements_.span(), block_scales_.span(), &tensor_scale_};
    }

    /** Leading-axis row view. */
    template <std::integral index_type_>
    constexpr view_type row(index_type_ i) const noexcept nk_lifetime_bound_ {
        return view().row(i);
    }

    /** Block-aligned last-axis, column, range view. */
    constexpr view_type columns(size_type start, size_type stop) const noexcept nk_lifetime_bound_ {
        return view().columns(start, stop);
    }

    /** Iterate leading-axis rows as immutable views. */
    constexpr typename view_type::rows_views_t rows() const noexcept nk_lifetime_bound_ { return view().rows(); }
};

/**
 *  @brief Non-owning, immutable block-scaled matrix as kernels take it: the @c cref_t of its first
 *      row, rows of codes @c row_stride_bytes apart, and rows of scales that stride divided by
 *      @c block_bytes apart, so a dense layout's scales follow its codes.
 *  @tparam block_scaled_type_ Block-scaled format tag of @c types.hpp, like @c nvfp4_t.
 */
template <typename block_scaled_type_>
struct block_scaled_matrix_view {
    using format_type = block_scaled_type_;
    using cref_type = typename block_scaled_type_::cref_t;
    using size_type = std::size_t;

    static constexpr size_type block_size = block_scaled_type_::dimensions_per_value();
    static constexpr size_type block_bytes = nk_block_scaled_format_of_dtype(block_scaled_type_::dtype()).block_bytes;
    static_assert(sizeof(typename block_scaled_type_::element_t) == 1 &&
                      sizeof(typename block_scaled_type_::scale_t) == 1,
                  "codes and scales are addressed in bytes");

  private:
    cref_type first_ {};
    size_type rows_ = 0;
    size_type columns_ = 0;
    size_type row_stride_bytes_ = 0;

  public:
    constexpr block_scaled_matrix_view() noexcept = default;
    constexpr block_scaled_matrix_view(cref_type first, size_type rows, size_type columns,
                                       size_type row_stride_bytes) noexcept
        : first_(first), rows_(rows), columns_(columns), row_stride_bytes_(row_stride_bytes) {}

    /** The first row, as a kernel's operand pointer reads it. */
    constexpr cref_type const &cref() const noexcept { return first_; }

    /** Number of rows. */
    constexpr size_type rows() const noexcept { return rows_; }

    /** Logical elements per row, a multiple of @c block_size. */
    constexpr size_type columns() const noexcept { return columns_; }

    /** Bytes of codes from one row to the next. */
    constexpr size_type row_stride_bytes() const noexcept { return row_stride_bytes_; }

    /** Bytes of scales from one row to the next. */
    constexpr size_type scale_stride_bytes() const noexcept { return row_stride_bytes_ / block_bytes; }

    /** True if empty. */
    constexpr bool empty() const noexcept { return rows_ == 0 || columns_ == 0; }

    /** Row @p i from @p first_dimension on, a block start, sharing the tensor scale. */
    constexpr cref_type row(size_type i, size_type first_dimension = 0) const noexcept {
        nk_assert_(first_dimension % block_size == 0);
        cref_type result = first_;
        result.elements += i * row_stride_bytes_ + first_dimension / block_size * block_bytes;
        result.scales += i * scale_stride_bytes() + first_dimension / block_size;
        return result;
    }
};

#pragma endregion Scaled Tensor

} // namespace ashvardanian::numkong

namespace ashvardanian::numkong {

#pragma region Enums and Result Types

/** Controls whether reduction collapses or preserves the reduced axis. */
enum keep_dims_t : bool { collapse_dims_k = false, keep_dims_k = true };

/** Result of moments(): Σxᵢ and Σxᵢ². */
template <typename sum_type_, typename sumsq_type_>
struct moments_output {
    sum_type_ sum {};
    sumsq_type_ sumsq {};
};

/** Result of minmax(): min/max values with their indices. */
template <typename minmax_value_type_>
struct minmax_output {
    minmax_value_type_ min_value {};
    std::size_t min_index = 0;
    minmax_value_type_ max_value {};
    std::size_t max_index = 0;
};

#pragma endregion Enums and Result Types

#pragma region Helpers

/** Compute output shape with one axis removed, or set to 1 if @p keep_dims. */
template <typename value_type_, std::size_t max_rank_>
shape_storage_<max_rank_> reduced_shape_(shape_storage_<max_rank_> const &in, std::size_t axis,
                                         keep_dims_t keep_dims) noexcept {
    std::size_t out_extents[max_rank_];
    std::size_t out_rank = 0;
    for (std::size_t i = 0; i < in.rank; ++i) {
        if (i == axis) {
            if (keep_dims) out_extents[out_rank++] = 1;
        }
        else { out_extents[out_rank++] = in.extents[i]; }
    }
    return make_contiguous_shape_<value_type_, max_rank_>(out_extents, out_rank);
}

/** Validate that two views have matching shapes. */
template <typename value_type_, std::size_t max_rank_>
bool shapes_match_(tensor_view<value_type_, max_rank_> a, tensor_view<value_type_, max_rank_> b) noexcept {
    if (a.rank() != b.rank()) return false;
    for (std::size_t i = 0; i < a.rank(); ++i)
        if (a.extent(i) != b.extent(i)) return false;
    return true;
}

/** Validate shape match between view and span. */
template <typename in_type_, typename out_type_, std::size_t in_max_rank_, std::size_t out_max_rank_>
bool shapes_match_out_(tensor_view<in_type_, in_max_rank_> a, tensor_span<out_type_, out_max_rank_> out) noexcept {
    if (a.rank() != out.rank()) return false;
    for (std::size_t i = 0; i < a.rank(); ++i)
        if (a.extent(i) != out.extent(i)) return false;
    return true;
}

template <typename value_type_, std::size_t max_rank_>
bool tensor_layout_supported_(tensor_view<value_type_, max_rank_> input) noexcept {
    return packed_tensor_layout_supported_<value_type_>(input.shape());
}

template <typename value_type_, std::size_t max_rank_>
bool tensor_layout_supported_(tensor_span<value_type_, max_rank_> input) noexcept {
    return packed_tensor_layout_supported_<value_type_>(input.shape());
}

template <typename value_type_, std::size_t max_rank_>
struct normalized_rank1_lane_ {
    value_type_ const *data = nullptr;
    std::size_t count = 0;
    std::size_t stride = sizeof(value_type_);
    bool reversed = false;
};

template <typename value_type_, std::size_t max_rank_>
bool can_reduce_rank1_with_kernel_(tensor_view<value_type_, max_rank_> input) noexcept {
    if (input.rank() != 1 || input.byte_data() == nullptr || !tensor_layout_supported_(input)) return false;
    if constexpr (dimensions_per_value<value_type_>() > 1) return input.is_contiguous();
    return input.stride_bytes(0) != 0;
}

template <typename value_type_, std::size_t max_rank_>
bool can_apply_rank1_data_kernel_(tensor_view<value_type_, max_rank_> input) noexcept {
    if (input.rank() != 1 || input.byte_data() == nullptr || !tensor_layout_supported_(input)) return false;
    return input.is_contiguous();
}

template <typename value_type_, std::size_t max_rank_>
bool can_apply_rank1_data_kernel_(tensor_span<value_type_, max_rank_> output) noexcept {
    if (output.rank() != 1 || output.byte_data() == nullptr || !tensor_layout_supported_(output)) return false;
    return output.is_contiguous();
}

template <typename value_type_, std::size_t max_rank_>
normalized_rank1_lane_<value_type_, max_rank_> normalize_rank1_lane_(
    tensor_view<value_type_, max_rank_> input) noexcept {
    normalized_rank1_lane_<value_type_, max_rank_> lane;
    if (input.rank() != 1 || input.byte_data() == nullptr) return lane;
    lane.count = input.extent(0);
    if (lane.count == 0) return lane;
    auto stride = input.stride_bytes(0);
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        if (!input.is_contiguous()) return {};
        lane.data = input.data();
        lane.stride = sizeof(value_type_);
        lane.reversed = false;
        return lane;
    }
    if (stride >= 0) {
        lane.data = input.data();
        lane.stride = static_cast<std::size_t>(stride);
        lane.reversed = false;
    }
    else {
        lane.data = reinterpret_cast<value_type_ const *>(input.byte_data() + (lane.count - 1) * stride);
        lane.stride = static_cast<std::size_t>(-stride);
        lane.reversed = true;
    }
    return lane;
}

template <typename value_type_, std::size_t max_rank_, typename lane_fn_>
status_t for_each_axis_lane_(tensor_view<value_type_, max_rank_> input, std::size_t axis, lane_fn_ &&lane_fn) noexcept {
    if (axis >= input.rank() || input.byte_data() == nullptr) return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(input)) return status_t::misaligned_k;

    shape_storage_<max_rank_> lane_shape;
    lane_shape.rank = 1;
    lane_shape.extents[0] = input.extent(axis);
    lane_shape.strides[0] = input.stride_bytes(axis);
    lane_shape.normalize_spare_();

    std::size_t remaining_dims[max_rank_] = {};
    std::size_t remaining_count = 0;
    for (std::size_t dim = 0; dim < input.rank(); ++dim) {
        if (dim != axis) remaining_dims[remaining_count++] = dim;
    }

    if (remaining_count == 0) return lane_fn(tensor_view<value_type_, max_rank_> {input.byte_data(), lane_shape}, 0);

    std::size_t total_lanes = 1;
    for (std::size_t i = 0; i < remaining_count; ++i) total_lanes *= input.extent(remaining_dims[i]);

    // When non-axis dims form a uniform-stride progression, iterate with a constant byte
    // increment instead of recomputing offsets from multi-dimensional coordinates.
    {
        std::size_t other_extents[max_rank_];
        std::ptrdiff_t other_strides[max_rank_];
        for (std::size_t i = 0; i < remaining_count; ++i) {
            other_extents[i] = input.extent(remaining_dims[i]);
            other_strides[i] = input.stride_bytes(remaining_dims[i]);
        }
        bool all_collapse = true;
        auto expected_stride = other_strides[remaining_count - 1];
        for (std::size_t i = remaining_count - 1; i > 0 && all_collapse; --i) {
            expected_stride *= static_cast<std::ptrdiff_t>(other_extents[i]);
            if (other_strides[i - 1] != expected_stride) all_collapse = false;
        }
        if (all_collapse) {
            auto lane_byte_increment = other_strides[remaining_count - 1];
            for (std::size_t lane_index = 0; lane_index < total_lanes; ++lane_index) {
                auto const *ptr = input.byte_data() + static_cast<std::ptrdiff_t>(lane_index) * lane_byte_increment;
                if (status_t status = lane_fn(tensor_view<value_type_, max_rank_> {ptr, lane_shape}, lane_index);
                    failed(status))
                    return status;
            }
            return status_t::success_k;
        }
    }

    std::size_t coords[max_rank_] = {};
    for (std::size_t lane_index = 0; lane_index < total_lanes; ++lane_index) {
        auto offset = std::ptrdiff_t {};
        for (std::size_t i = 0; i < remaining_count; ++i)
            offset += static_cast<std::ptrdiff_t>(coords[i]) * input.stride_bytes(remaining_dims[i]);
        if (status_t status = lane_fn(tensor_view<value_type_, max_rank_> {input.byte_data() + offset, lane_shape},
                                      lane_index);
            failed(status))
            return status;

        for (std::size_t i = remaining_count; i > 0; --i) {
            auto coord_index = i - 1;
            auto dim = remaining_dims[coord_index];
            if (++coords[coord_index] < input.extent(dim)) break;
            coords[coord_index] = 0;
        }
    }
    return status_t::success_k;
}

/** Count trailing dimensions that are contiguous across all stride arrays. Returns how many
 *  rightmost dims can be collapsed into a single contiguous slice. */
template <typename value_type_, std::size_t max_rank_>
std::size_t shared_contiguous_tail_dims_(std::size_t rank, std::size_t const *extents,
                                         std::initializer_list<std::ptrdiff_t const *> all_strides) noexcept {
    if constexpr (dimensions_per_value<value_type_>() > 1) return 0;
    std::size_t tail = 0;
    for (std::size_t i = rank; i > 0; --i) {
        auto dim = i - 1;
        auto expected = static_cast<std::ptrdiff_t>(sizeof(value_type_));
        for (std::size_t d = rank; d > dim + 1; --d) expected *= static_cast<std::ptrdiff_t>(extents[d - 1]);
        bool all_match = true;
        for (auto const *strides : all_strides) {
            if (strides[dim] != expected) {
                all_match = false;
                break;
            }
        }
        if (!all_match) break;
        ++tail;
    }
    return tail;
}

/** Collapse contiguous trailing dimensions of a tensor_view into one. */
template <typename value_type_, std::size_t max_rank_>
tensor_view<value_type_, max_rank_> collapse_contiguous_tail_(tensor_view<value_type_, max_rank_> input,
                                                              std::size_t tail_dims) noexcept {
    shape_storage_<max_rank_> s;
    s.rank = input.rank() - tail_dims + 1;
    for (std::size_t i = 0; i + tail_dims < input.rank(); ++i) {
        s.extents[i] = input.extent(i);
        s.strides[i] = input.stride_bytes(i);
    }
    std::size_t product = 1;
    for (std::size_t i = input.rank() - tail_dims; i < input.rank(); ++i) product *= input.extent(i);
    s.extents[s.rank - 1] = product;
    s.strides[s.rank - 1] = static_cast<std::ptrdiff_t>(sizeof(value_type_));
    s.normalize_spare_();
    return {input.byte_data(), s};
}

/** Collapse contiguous trailing dimensions of a tensor_span into one. */
template <typename value_type_, std::size_t max_rank_>
tensor_span<value_type_, max_rank_> collapse_contiguous_tail_(tensor_span<value_type_, max_rank_> input,
                                                              std::size_t tail_dims) noexcept {
    shape_storage_<max_rank_> s;
    s.rank = input.rank() - tail_dims + 1;
    for (std::size_t i = 0; i + tail_dims < input.rank(); ++i) {
        s.extents[i] = input.extent(i);
        s.strides[i] = input.stride_bytes(i);
    }
    std::size_t product = 1;
    for (std::size_t i = input.rank() - tail_dims; i < input.rank(); ++i) product *= input.extent(i);
    s.extents[s.rank - 1] = product;
    s.strides[s.rank - 1] = static_cast<std::ptrdiff_t>(sizeof(value_type_));
    s.normalize_spare_();
    return {input.byte_data(), s};
}

/** Unary elementwise traversal for a @p leaf that also takes strided rank-1 slices, as @c copy
 *  does: validates shapes, then recurses on rank ≥ 2 or invokes @p leaf on a rank-1 slice. */
template <typename value_type_, std::size_t max_rank_, typename leaf_fn_>
status_t elementwise_into_(tensor_view<value_type_, max_rank_> input, tensor_span<value_type_, max_rank_> output,
                           leaf_fn_ &&leaf) noexcept {
    if (!shapes_match_out_(input, output)) return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(input) || !tensor_layout_supported_(output)) return status_t::misaligned_k;
    if (input.empty()) return status_t::success_k;
    if (input.rank() >= 2) {
        auto tail = shared_contiguous_tail_dims_<value_type_, max_rank_>(
            input.rank(), input.shape().extents, {input.shape().strides, output.shape().strides});
        if (tail >= 2)
            return elementwise_into_<value_type_, max_rank_>(collapse_contiguous_tail_(input, tail),
                                                             collapse_contiguous_tail_(output, tail),
                                                             std::forward<leaf_fn_>(leaf));
        for (std::size_t i = 0; i < input.extent(0); ++i) {
            auto idx = static_cast<std::ptrdiff_t>(i);
            if (status_t status = elementwise_into_<value_type_, max_rank_>(input.slice_leading(idx),
                                                                            output.slice_leading(idx), leaf);
                failed(status))
                return status;
        }
        return status_t::success_k;
    }
    if (input.byte_data() == nullptr || output.byte_data() == nullptr) return status_t::misaligned_k;
    return leaf(input, output);
}

/** Unary elementwise traversal: validates shapes, then recurses on rank ≥ 2 or hands @p kernel
 *  each contiguous rank-1 slice, its length, @p scalars, the capabilities and the stream. */
template <typename value_type_, std::size_t max_rank_, typename kernel_type_, typename... scalar_types_>
status_t elementwise_into_(tensor_view<value_type_, max_rank_> input, tensor_span<value_type_, max_rank_> output,
                           kernel_type_ kernel, nk_capability_t capabilities, nk_stream_t stream,
                           scalar_types_ const *...scalars) noexcept {
    if (!shapes_match_out_(input, output)) return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(input) || !tensor_layout_supported_(output)) return status_t::misaligned_k;
    if (input.empty()) return status_t::success_k;
    if (input.rank() >= 2) {
        auto tail = shared_contiguous_tail_dims_<value_type_, max_rank_>(
            input.rank(), input.shape().extents, {input.shape().strides, output.shape().strides});
        if (tail >= 2)
            return elementwise_into_<value_type_, max_rank_>(collapse_contiguous_tail_(input, tail),
                                                             collapse_contiguous_tail_(output, tail), kernel,
                                                             capabilities, stream, scalars...);
        for (std::size_t i = 0; i < input.extent(0); ++i) {
            auto idx = static_cast<std::ptrdiff_t>(i);
            if (status_t status = elementwise_into_<value_type_, max_rank_>(
                    input.slice_leading(idx), output.slice_leading(idx), kernel, capabilities, stream, scalars...);
                failed(status))
                return status;
        }
        return status_t::success_k;
    }
    if (!can_apply_rank1_data_kernel_(input) || !can_apply_rank1_data_kernel_(output)) return status_t::misaligned_k;
    return static_cast<status_t>(
        kernel(&input.data()->raw_, input.extent(0), scalars..., &output.data()->raw_, capabilities, stream));
}

/** Binary elementwise traversal: validates shapes, then recurses on rank ≥ 2 or hands @p kernel
 *  each set of contiguous rank-1 slices, their length, @p scalars, capabilities and stream. */
template <typename value_type_, std::size_t max_rank_, typename kernel_type_, typename... scalar_types_>
status_t elementwise_into_(tensor_view<value_type_, max_rank_> lhs, tensor_view<value_type_, max_rank_> rhs,
                           tensor_span<value_type_, max_rank_> output, kernel_type_ kernel,
                           nk_capability_t capabilities, nk_stream_t stream, scalar_types_ const *...scalars) noexcept {
    if (!shapes_match_(lhs, rhs) || !shapes_match_out_(lhs, output)) return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(lhs) || !tensor_layout_supported_(rhs) || !tensor_layout_supported_(output))
        return status_t::misaligned_k;
    if (lhs.empty()) return status_t::success_k;
    if (lhs.rank() >= 2) {
        auto tail = shared_contiguous_tail_dims_<value_type_, max_rank_>(
            lhs.rank(), lhs.shape().extents, {lhs.shape().strides, rhs.shape().strides, output.shape().strides});
        if (tail >= 2)
            return elementwise_into_<value_type_, max_rank_>(
                collapse_contiguous_tail_(lhs, tail), collapse_contiguous_tail_(rhs, tail),
                collapse_contiguous_tail_(output, tail), kernel, capabilities, stream, scalars...);
        for (std::size_t i = 0; i < lhs.extent(0); ++i) {
            auto idx = static_cast<std::ptrdiff_t>(i);
            if (status_t status = elementwise_into_<value_type_, max_rank_>(
                    lhs.slice_leading(idx), rhs.slice_leading(idx), output.slice_leading(idx), kernel, capabilities,
                    stream, scalars...);
                failed(status))
                return status;
        }
        return status_t::success_k;
    }
    if (!can_apply_rank1_data_kernel_(lhs) || !can_apply_rank1_data_kernel_(rhs) ||
        !can_apply_rank1_data_kernel_(output))
        return status_t::misaligned_k;
    return static_cast<status_t>(kernel(&lhs.data()->raw_, &rhs.data()->raw_, lhs.extent(0), scalars...,
                                        &output.data()->raw_, capabilities, stream));
}

/** Ternary elementwise traversal: validates shapes, then recurses on rank ≥ 2 or hands @p kernel
 *  each set of contiguous rank-1 slices, their length, @p scalars, capabilities and stream. */
template <typename value_type_, std::size_t max_rank_, typename kernel_type_, typename... scalar_types_>
status_t elementwise_into_(tensor_view<value_type_, max_rank_> a, tensor_view<value_type_, max_rank_> b,
                           tensor_view<value_type_, max_rank_> c, tensor_span<value_type_, max_rank_> output,
                           kernel_type_ kernel, nk_capability_t capabilities, nk_stream_t stream,
                           scalar_types_ const *...scalars) noexcept {
    if (!shapes_match_(a, b) || !shapes_match_(a, c) || !shapes_match_out_(a, output))
        return status_t::unexpected_dimensions_k;
    if (!tensor_layout_supported_(a) || !tensor_layout_supported_(b) || !tensor_layout_supported_(c) ||
        !tensor_layout_supported_(output))
        return status_t::misaligned_k;
    if (a.empty()) return status_t::success_k;
    if (a.rank() >= 2) {
        auto tail = shared_contiguous_tail_dims_<value_type_, max_rank_>(
            a.rank(), a.shape().extents,
            {a.shape().strides, b.shape().strides, c.shape().strides, output.shape().strides});
        if (tail >= 2)
            return elementwise_into_<value_type_, max_rank_>(
                collapse_contiguous_tail_(a, tail), collapse_contiguous_tail_(b, tail),
                collapse_contiguous_tail_(c, tail), collapse_contiguous_tail_(output, tail), kernel, capabilities,
                stream, scalars...);
        for (std::size_t i = 0; i < a.extent(0); ++i) {
            auto idx = static_cast<std::ptrdiff_t>(i);
            if (status_t status = elementwise_into_<value_type_, max_rank_>(
                    a.slice_leading(idx), b.slice_leading(idx), c.slice_leading(idx), output.slice_leading(idx), kernel,
                    capabilities, stream, scalars...);
                failed(status))
                return status;
        }
        return status_t::success_k;
    }
    if (!can_apply_rank1_data_kernel_(a) || !can_apply_rank1_data_kernel_(b) || !can_apply_rank1_data_kernel_(c) ||
        !can_apply_rank1_data_kernel_(output))
        return status_t::misaligned_k;
    return static_cast<status_t>(kernel(&a.data()->raw_, &b.data()->raw_, &c.data()->raw_, a.extent(0), scalars...,
                                        &output.data()->raw_, capabilities, stream));
}

/** Output-only traversal: walks a span, collapses contiguous tail dims, and invokes
 *  <tt>leaf(byte_data, byte_count)</tt> on each maximal contiguous byte run. Strided rank-1 leaves invoke
 *  @p leaf once per element. Sub-byte dtypes require a fully contiguous span. */
template <typename value_type_, std::size_t max_rank_, typename leaf_function_>
status_t span_for_each_contiguous_run_(tensor_span<value_type_, max_rank_> output, leaf_function_ &&leaf) noexcept {
    if (!tensor_layout_supported_(output)) return status_t::misaligned_k;
    if (output.empty()) return status_t::success_k;
    if (output.rank() >= 2) {
        auto tail_dims = shared_contiguous_tail_dims_<value_type_, max_rank_>(output.rank(), output.shape().extents,
                                                                              {output.shape().strides});
        if (tail_dims >= 2)
            return span_for_each_contiguous_run_<value_type_, max_rank_>(collapse_contiguous_tail_(output, tail_dims),
                                                                         std::forward<leaf_function_>(leaf));
        for (std::size_t row_index = 0; row_index < output.extent(0); ++row_index) {
            auto signed_index = static_cast<std::ptrdiff_t>(row_index);
            if (status_t status = span_for_each_contiguous_run_<value_type_, max_rank_>(
                    output.slice_leading(signed_index), leaf);
                failed(status))
                return status;
        }
        return status_t::success_k;
    }
    if (output.byte_data() == nullptr) return status_t::unexpected_dimensions_k;
    auto element_count = output.extent(0);
    if (element_count == 0) return status_t::success_k;
    if constexpr (dimensions_per_value<value_type_>() > 1) {
        if (!output.is_contiguous()) return status_t::misaligned_k;
        auto byte_count = dimensions_to_values_<value_type_>(element_count) * sizeof(value_type_);
        leaf(output.byte_data(), byte_count);
        return status_t::success_k;
    }
    else {
        auto element_stride = output.stride_bytes(0);
        if (element_stride == static_cast<std::ptrdiff_t>(sizeof(value_type_))) {
            leaf(output.byte_data(), element_count * sizeof(value_type_));
            return status_t::success_k;
        }
        auto *base_byte_data = output.byte_data();
        for (std::size_t element_index = 0; element_index < element_count; ++element_index)
            leaf(base_byte_data + static_cast<std::ptrdiff_t>(element_index) * element_stride, sizeof(value_type_));
        return status_t::success_k;
    }
}

#pragma endregion Helpers

#pragma region Tensor Fill and Copy

/** Zero-fill every element of @p output with one memset per maximal contiguous run, valid for every
 *  dtype as @c is_memset_zero_safe_v holds for all of them; returns @c misaligned_k on a layout
 *  that no contiguous run can cover. */
template <typename value_type_, std::size_t max_rank_>
status_t fill_zeros(tensor_span<value_type_, max_rank_> output) noexcept {
    static_assert(is_memset_zero_safe_v<value_type_>,
                  "fill_zeros clears bytes with memset, so all-zero bytes must read back as the value zero");
    return span_for_each_contiguous_run_<value_type_, max_rank_>(
        output, [](byte_t *byte_data, std::size_t byte_count) noexcept {
            std::memset(static_cast<void *>(byte_data), 0, byte_count);
        });
}

/** Fill every element of @p output with @p value. Two-step strategy: first memsets the buffer to
 *  binary zero, avoiding NaN/inf propagation from uninitialised memory, then overlays the value via
 *  memset for 1-byte storage or a typed scalar broadcast loop for multi-byte storage. Returns
 *  @c misaligned_k on an unsupported layout. */
template <typename value_type_, std::size_t max_rank_>
status_t fill(tensor_span<value_type_, max_rank_> output, value_type_ value) noexcept {
    if (status_t status = fill_zeros<value_type_, max_rank_>(output); failed(status)) return status;
    // Skip the overlay when `value` is bitwise-equal to a default-constructed `value_type_`,
    // since the memset above has already produced exactly that pattern.
    value_type_ const default_value {};
    if (std::memcmp(&value, &default_value, sizeof(value_type_)) == 0) return status_t::success_k;
    if constexpr (sizeof(value_type_) == 1) {
        unsigned char byte_pattern;
        std::memcpy(&byte_pattern, &value, 1);
        return span_for_each_contiguous_run_<value_type_, max_rank_>(
            output, [byte_pattern](byte_t *byte_data, std::size_t byte_count) noexcept {
                std::memset(static_cast<void *>(byte_data), byte_pattern, byte_count);
            });
    }
    else {
        return span_for_each_contiguous_run_<value_type_, max_rank_>(
            output, [&value](byte_t *byte_data, std::size_t byte_count) noexcept {
                auto *typed_data = reinterpret_cast<value_type_ *>(byte_data);
                auto element_count = byte_count / sizeof(value_type_);
                for (std::size_t element_index = 0; element_index < element_count; ++element_index)
                    typed_data[element_index] = value;
            });
    }
}

/** Copy @p input element-by-element into @p output. Recursive traversal collapses contiguous tail
 *  dims into one memcpy per leaf, and a strided last dim, as in a transposed view, copies value by
 *  value. Returns @c unexpected_dimensions_k on a shape mismatch and @c misaligned_k on a layout
 *  it does not support. */
template <typename value_type_, std::size_t max_rank_>
status_t copy(tensor_view<value_type_, max_rank_> input, tensor_span<value_type_, max_rank_> output) noexcept {
    return elementwise_into_<value_type_, max_rank_>(
        input, output,
        [](tensor_view<value_type_, max_rank_> input_leaf, tensor_span<value_type_, max_rank_> output_leaf) {
            if (input_leaf.is_contiguous() && output_leaf.is_contiguous()) {
                auto byte_count = dimensions_to_values_<value_type_>(input_leaf.extent(0)) * sizeof(value_type_);
                std::memcpy(static_cast<void *>(output_leaf.byte_data()),
                            static_cast<void const *>(input_leaf.byte_data()), byte_count);
                return status_t::success_k;
            }
            for (std::ptrdiff_t index = 0; index != static_cast<std::ptrdiff_t>(input_leaf.extent(0)); ++index)
                *reinterpret_cast<value_type_ *>(output_leaf.byte_data() + index * output_leaf.stride_bytes(0)) =
                    *reinterpret_cast<value_type_ const *>(input_leaf.byte_data() + index * input_leaf.stride_bytes(0));
            return status_t::success_k;
        });
}

#pragma endregion Tensor Fill and Copy

#pragma region Tensor Span Member Sugar

template <typename value_type_, std::size_t max_rank_>
status_t tensor_span<value_type_, max_rank_>::fill_zeros() noexcept {
    return ashvardanian::numkong::fill_zeros<value_type_, max_rank_>(*this);
}

template <typename value_type_, std::size_t max_rank_>
status_t tensor_span<value_type_, max_rank_>::fill(value_type value) noexcept {
    return ashvardanian::numkong::fill<value_type_, max_rank_>(*this, value);
}

template <typename value_type_, std::size_t max_rank_>
status_t tensor_span<value_type_, max_rank_>::copy_from(tensor_view<value_type_, max_rank_> input) noexcept {
    return ashvardanian::numkong::copy<value_type_, max_rank_>(input, *this);
}

#pragma endregion Tensor Span Member Sugar

} // namespace ashvardanian::numkong

#endif // NUMKONG_TENSOR_HPP
