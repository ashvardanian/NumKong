/**
 *  @file include/numkong/vector.hpp
 *  @author Ash Vardanian
 *  @date January 7, 2026
 *  @brief NumKong vector types for C++23 and newer.
 *
 *  Provides owning and non-owning vector types with signed indexing, strided views, and sub-byte
 *  element support built in.
 *
 *  - <tt>nk::vector<T, A></tt>: Owning, resizable-within-capacity, SIMD-aligned
 *  - @c nk::vector_view<T>: Non-owning, const, strided
 *  - @c nk::vector_span<T>: Non-owning, mutable, strided
 *
 *  @section vector_terminology Terminology: Dimensions vs Values
 *
 *  The @c nk::vector<value_type_> container uses two distinct counts:
 *
 *  - <tt>size()</tt>: Number of logical dimensions — what kernels see. For @c vector<i4x2_t> with 100
 *    dimensions, you have 100 nibbles.
 *
 *  - <tt>size_values()</tt>: Number of C++ container elements — @c value_type_ instances. For
 *    @c vector<i4x2_t> with 100 dimensions, you have 50 values, at 2 dimensions per value.
 *
 *  @code{.cpp}
 *  auto [v, status] = nk::vector<float>::zeros(5);
 *  if (nk::failed(status)) return status;
 *  v.size();          // 5
 *  v[-1];             // last element (signed indexing)
 *  v[nk::range(0,3)]; // view of first 3 elements
 *  @endcode
 *
 *  See <tt>types.hpp</tt> for the full terminology reference.
 */

#ifndef NUMKONG_VECTOR_HPP
#define NUMKONG_VECTOR_HPP

#include <cstddef> // `std::byte`
#include <cstdint> // `std::uintptr_t`
#include <cstring> // `std::memset`

#include <concepts>    // `std::integral`
#include <iterator>    // `std::random_access_iterator_tag`
#include <ranges>      // `std::ranges::random_access_range`
#include <memory>      // `std::allocator_traits`
#include <span>        // `std::span`
#include <type_traits> // `std::conditional_t`, `std::remove_const_t`
#include <utility>     // `std::exchange`, `std::swap`

#include "numkong/memory.hpp" // `heap_allocator`, `a_host_accessible_allocator`
#include "numkong/types.hpp"  // `byte_t`, `i`

namespace ashvardanian::numkong {

#pragma region Slicing Infrastructure

/** Tag type for selecting all elements along a dimension. */
struct all_t {};

/** Global instance of @c all_t for use in slicing expressions. */
inline constexpr all_t all {};

/** Slicing descriptor: [start, stop) with optional step. @c step must be non-zero. Negative
 *  start/stop indices wrap from the end. */
struct range_t {
    std::ptrdiff_t start, stop, step;
    template <std::integral start_type_, std::integral stop_type_, std::integral step_type_ = int>
    constexpr range_t(start_type_ start, stop_type_ stop, step_type_ step = 1) noexcept
        : start(static_cast<std::ptrdiff_t>(start)), stop(static_cast<std::ptrdiff_t>(stop)),
          step(static_cast<std::ptrdiff_t>(step)) {}
};

/** Builds a @c range_t, so slices read <tt>v[nk::range(1, 4)]</tt>. */
template <std::integral start_type_, std::integral stop_type_, std::integral step_type_ = int>
constexpr range_t range(start_type_ start, stop_type_ stop, step_type_ step = 1) noexcept {
    return range_t(start, stop, step);
}

/** Resolve an integral index to an unsigned offset. Negative wraps from end, and @p extent itself
 *  resolves too, as ranges stop there; element access checks the tighter bound. */
template <std::integral index_type_>
constexpr std::size_t resolve_index_(index_type_ idx, std::size_t extent) noexcept {
    if constexpr (std::signed_integral<index_type_>) {
        nk_assert_(idx >= -static_cast<std::ptrdiff_t>(extent) && idx <= static_cast<std::ptrdiff_t>(extent));
        return static_cast<std::size_t>(idx >= 0 ? idx : static_cast<std::ptrdiff_t>(extent) + idx);
    }
    else {
        nk_assert_(static_cast<std::size_t>(idx) <= extent);
        return static_cast<std::size_t>(idx);
    }
}

/** Normalize any integral stride input to the signed internal representation. */
template <std::integral stride_type_>
constexpr std::ptrdiff_t resolve_stride_(stride_type_ stride) noexcept {
    return static_cast<std::ptrdiff_t>(stride);
}

/** Normalize any unsigned extent input to the internal representation. */
template <std::unsigned_integral extent_type_>
constexpr std::size_t resolve_extent_(extent_type_ extent) noexcept {
    return static_cast<std::size_t>(extent);
}

/** Resolve range_t start/stop against an extent (handles negatives). */
constexpr void resolve_range_(range_t const &r, std::size_t extent, //
                              std::size_t &out_start, std::size_t &out_stop) noexcept {
    out_start = resolve_index_(r.start, extent);
    out_stop = resolve_index_(r.stop, extent);
}

/** Number of elements in a resolved range_t with the given step. */
constexpr std::size_t range_extent_(std::size_t start, std::size_t stop, std::ptrdiff_t step) noexcept {
    nk_assert_(step != 0);
    if (step > 0) return start < stop ? divide_round_up(stop - start, static_cast<std::size_t>(step)) : 0;
    else return start > stop ? divide_round_up(start - stop, static_cast<std::size_t>(-step)) : 0;
}

#pragma endregion Slicing Infrastructure

#pragma region Forward Declarations

template <typename value_type_>
struct vector_view;
template <typename value_type_>
struct vector_span;

#pragma endregion Forward Declarations

#pragma region Dimension Iterator

template <typename value_type_, typename allocator_type_>
struct vector;

/**
 *  @brief Random-access iterator over logical dimensions.
 *
 *  For sub-byte types (i4x2_t, u1x8_t), dereference returns a proxy reference.
 *  For normal types, dereference returns a direct reference.
 */
template <typename container_type_>
class dimension_iterator {
    static constexpr bool is_const_ = std::is_const<container_type_>::value;
    using container_t = typename std::remove_reference<container_type_>::type;
    using container_ptr_t = std::conditional_t<is_const_, container_t const *, container_t *>;

    container_ptr_t container_;
    std::size_t index_;

  public:
    using container_type = container_type_;
    using iterator_category = std::random_access_iterator_tag;
    using value_type = dimension_copy<typename container_t::value_type>;
    using difference_type = std::ptrdiff_t;
    using size_type = std::size_t;

    constexpr dimension_iterator() noexcept : container_(nullptr), index_(0) {}
    constexpr dimension_iterator(container_type &c, size_type i) noexcept : container_(&c), index_(i) {}

    constexpr decltype(auto) operator*() const noexcept { return (*container_)[index_]; }

    constexpr decltype(auto) operator[](difference_type n) const noexcept {
        return (*container_)[static_cast<difference_type>(index_) + n];
    }

    constexpr dimension_iterator &operator++() noexcept {
        ++index_;
        return *this;
    }
    constexpr dimension_iterator operator++(int) noexcept {
        auto tmp = *this;
        ++index_;
        return tmp;
    }
    constexpr dimension_iterator &operator--() noexcept {
        --index_;
        return *this;
    }
    constexpr dimension_iterator operator--(int) noexcept {
        auto tmp = *this;
        --index_;
        return tmp;
    }

    constexpr dimension_iterator &operator+=(difference_type n) noexcept {
        index_ += n;
        return *this;
    }
    constexpr dimension_iterator &operator-=(difference_type n) noexcept {
        index_ -= n;
        return *this;
    }
    constexpr dimension_iterator operator+(difference_type n) const noexcept {
        return {*container_, index_ + static_cast<size_type>(n)};
    }
    constexpr dimension_iterator operator-(difference_type n) const noexcept {
        return {*container_, index_ - static_cast<size_type>(n)};
    }
    constexpr difference_type operator-(dimension_iterator const &other) const noexcept {
        return static_cast<difference_type>(index_) - static_cast<difference_type>(other.index_);
    }

    constexpr bool operator==(dimension_iterator const &other) const noexcept { return index_ == other.index_; }
    constexpr bool operator!=(dimension_iterator const &other) const noexcept { return index_ != other.index_; }
    constexpr bool operator<(dimension_iterator const &other) const noexcept { return index_ < other.index_; }
    constexpr bool operator<=(dimension_iterator const &other) const noexcept { return index_ <= other.index_; }
    constexpr bool operator>(dimension_iterator const &other) const noexcept { return index_ > other.index_; }
    constexpr bool operator>=(dimension_iterator const &other) const noexcept { return index_ >= other.index_; }

    constexpr size_type index() const noexcept { return index_; }

    friend constexpr dimension_iterator operator+(difference_type n, dimension_iterator const &it) noexcept {
        return it + n;
    }
};

/** Lightweight view yielding (index, value) pairs from a container's iterator. */
template <typename container_type_>
struct enumerate_view_ {
    container_type_ &container_;

    struct iterator_ {
        using inner_iterator = decltype(std::declval<container_type_ &>().begin());
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::input_iterator_tag;

        inner_iterator it_;
        std::size_t index_;

        constexpr auto operator*() const noexcept { return std::pair<std::size_t, decltype(*it_)> {index_, *it_}; }
        constexpr iterator_ &operator++() noexcept {
            ++it_;
            ++index_;
            return *this;
        }
        constexpr iterator_ operator++(int) noexcept {
            auto t = *this;
            ++*this;
            return t;
        }
        constexpr bool operator==(iterator_ const &o) const noexcept { return it_ == o.it_; }
        constexpr bool operator!=(iterator_ const &o) const noexcept { return it_ != o.it_; }
    };

    constexpr iterator_ begin() noexcept { return {container_.begin(), 0}; }
    constexpr iterator_ end() noexcept { return {container_.end(), container_.size()}; }
};

/** Returns a view yielding (index, value) pairs over a vector, view, or span. */
template <typename container_type_>
constexpr enumerate_view_<container_type_> enumerate(container_type_ &c) noexcept {
    return {c};
}

template <typename container_type_>
constexpr enumerate_view_<container_type_ const> enumerate(container_type_ const &c) noexcept {
    return {c};
}

#pragma endregion Dimension Iterator

#pragma region Vector View

/**
 *  @brief Non-owning, immutable, strided view into a vector.
 *  @tparam value_type_ Element type.
 *
 *  Supports signed indexing (<tt>v[-1]</tt> = last element) and strided access.
 *  For sub-byte types, only contiguous views are meaningful.
 */
template <typename value_type_>
struct vector_view {
    using value_type = value_type_;
    using raw_value_type = typename raw_pod_type<value_type>::type;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

    using const_iterator = dimension_iterator<vector_view const>;

  private:
    byte_t const *data_ = nullptr;
    size_type dimensions_ = 0;
    difference_type stride_ = 0;

  public:
    constexpr vector_view() noexcept = default;

    template <std::unsigned_integral dims_type_, std::integral stride_type_>
    constexpr vector_view(byte_t const *data, dims_type_ dims, stride_type_ stride) noexcept
        : data_(data), dimensions_(resolve_extent_(dims)), stride_(resolve_stride_(stride)) {}

    /** Construct from contiguous typed pointer. */
    template <std::unsigned_integral dims_type_>
    constexpr vector_view(value_type const *data, dims_type_ dims) noexcept
        : data_(reinterpret_cast<byte_t const *>(data)), dimensions_(resolve_extent_(dims)),
          stride_(static_cast<difference_type>(sizeof(value_type))) {}

    /** Views contiguous storage values as every logical dimension they hold, the inverse of
     *  @ref values. */
    template <typename span_value_type_, std::size_t span_extent_>
        requires std::is_same_v<std::remove_const_t<span_value_type_>, value_type>
    constexpr vector_view(std::span<span_value_type_, span_extent_> values) noexcept
        : data_(reinterpret_cast<byte_t const *>(values.data())),
          dimensions_(values.size() * dimensions_per_value<value_type>()),
          stride_(static_cast<difference_type>(sizeof(value_type))) {}

    /** Number of logical dimensions. */
    constexpr size_type size() const noexcept { return dimensions_; }

    /** Number of whole storage values. */
    constexpr size_type size_values() const noexcept { return dimensions_ / dimensions_per_value<value_type>(); }

    /** Bytes in those storage values. */
    constexpr size_type size_bytes() const noexcept { return size_values() * sizeof(value_type); }

    /** Check if empty. */
    constexpr bool empty() const noexcept { return dimensions_ == 0; }

    /** Contextual-bool: truthy when the handle is non-empty. Enables the <tt>if(!v)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Stride in bytes between consecutive elements. */
    constexpr difference_type stride_bytes() const noexcept { return stride_; }

    /** True if elements are stored contiguously. */
    constexpr bool is_contiguous() const noexcept {
        return stride_ == static_cast<difference_type>(sizeof(value_type));
    }

    /** Raw byte pointer to the first element. */
    constexpr byte_t const *byte_data() const noexcept { return data_; }

    /** Typed pointer (only valid if contiguous). */
    constexpr value_type const *data() const noexcept { return reinterpret_cast<value_type const *>(data_); }

    /** The storage as C kernels take it: @c raw_t for NumKong's types, else the type itself. */
    constexpr raw_value_type const *raw_values_data() const noexcept {
        return reinterpret_cast<raw_value_type const *>(data_);
    }

    /** Storage values as a contiguous span; @c unexpected_dimensions_k for a strided view or one
     *  ending mid-value. */
    constexpr expected<std::span<value_type const>> values() const noexcept {
        if (!is_contiguous() || !fills_whole_values_<value_type>(dimensions_))
            return {{}, status_t::unexpected_dimensions_k};
        return {{data(), dimensions_ / dimensions_per_value<value_type>()}, status_t::success_k};
    }

    /** The planar row of a block-scaled view from @p first_dimension on, as its kernels read it:
     *  the codes from there, the scales of its blocks from there, all scales sitting after all
     *  codes, and for NVFP4 a null tensor scale, reading as 1. The view must be contiguous and
     *  hold whole storage units, and @p first_dimension must start one. */
    template <a_block_scaled_dtype block_scaled_type_ = value_type>
    constexpr typename block_scaled_type_::cref_t cref(std::size_t first_dimension = 0) const noexcept {
        using elements_t = typename block_scaled_type_::element_t::raw_t;
        using scales_t = typename block_scaled_type_::scale_t::raw_t;
        constexpr std::size_t bits_k = block_scaled_type_::element_bits();
        nk_assert_(is_contiguous() && fills_whole_values_<block_scaled_type_>(dimensions_) &&
                   fills_whole_values_<block_scaled_type_>(first_dimension));
        typename block_scaled_type_::cref_t row {};
        row.elements = reinterpret_cast<elements_t const *>(data_ + first_dimension * bits_k / 8);
        row.scales = reinterpret_cast<scales_t const *>(data_ + dimensions_ * bits_k / 8) +
                     first_dimension / block_scaled_type_::dimensions_per_value();
        return row;
    }

    /** Integral indexing: signed negatives wrap from end. */
    template <std::integral index_type_>
    constexpr decltype(auto) operator[](index_type_ idx) const noexcept {
        auto i = resolve_index_(idx, dimensions_);
        nk_assert_(i < dimensions_);
        constexpr auto dims_per_value = dimensions_per_value<value_type>();
        return dimension_at_<value_type>(data_ + static_cast<difference_type>(i / dims_per_value) * stride_,
                                         i % dims_per_value);
    }

    /** Sub-slice via range. */
    constexpr vector_view operator[](range_t r) const noexcept {
        size_type start, stop;
        resolve_range_(r, dimensions_, start, stop);
        auto count = range_extent_(start, stop, r.step);
        return {data_ + static_cast<difference_type>(start) * stride_, count, stride_ * r.step};
    }

    /** Select all elements (identity). */
    constexpr vector_view operator[](all_t) const noexcept { return *this; }

    /** Create a reversed view by negating the stride and pointing to the last element. Iterating
     *  the returned view visits elements in reverse order. */
    constexpr vector_view rev() const noexcept {
        if (dimensions_ == 0) return *this;
        return {data_ + static_cast<difference_type>(dimensions_ - 1) * stride_, dimensions_, -stride_};
    }

    /** Dimension iterator to beginning. */
    constexpr const_iterator begin() const noexcept { return {*this, 0}; }
    constexpr const_iterator cbegin() const noexcept { return {*this, 0}; }

    /** Dimension iterator to end. */
    constexpr const_iterator end() const noexcept { return {*this, dimensions_}; }
    constexpr const_iterator cend() const noexcept { return {*this, dimensions_}; }
};

#pragma endregion Vector View

#pragma region Vector Span

/**
 *  @brief Non-owning, mutable, strided view into a vector.
 *  @tparam value_type_ Element type.
 *
 *  Same as @c vector_view but allows mutation. Implicitly converts to @c vector_view.
 */
template <typename value_type_>
struct vector_span {
    static_assert(!std::is_const_v<value_type_>,
                  "vector_span requires a non-const value_type_; use vector_view<value_type_> for read-only access");

    using value_type = value_type_;
    using raw_value_type = typename raw_pod_type<value_type>::type;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

    using iterator = dimension_iterator<vector_span>;
    using const_iterator = dimension_iterator<vector_span const>;

  private:
    byte_t *data_ = nullptr;
    size_type dimensions_ = 0;
    difference_type stride_ = 0;

  public:
    constexpr vector_span() noexcept = default;

    template <std::unsigned_integral dims_type_, std::integral stride_type_>
    constexpr vector_span(byte_t *data, dims_type_ dims, stride_type_ stride) noexcept
        : data_(data), dimensions_(resolve_extent_(dims)), stride_(resolve_stride_(stride)) {}

    /** Construct from contiguous typed pointer. */
    template <std::unsigned_integral dims_type_>
    constexpr vector_span(value_type *data, dims_type_ dims) noexcept
        : data_(reinterpret_cast<byte_t *>(data)), dimensions_(resolve_extent_(dims)),
          stride_(static_cast<difference_type>(sizeof(value_type))) {}

    /** Spans contiguous storage values as every logical dimension they hold, the inverse of
     *  @ref values. */
    template <std::size_t span_extent_>
    constexpr vector_span(std::span<value_type, span_extent_> values) noexcept
        : data_(reinterpret_cast<byte_t *>(values.data())),
          dimensions_(values.size() * dimensions_per_value<value_type>()),
          stride_(static_cast<difference_type>(sizeof(value_type))) {}

    /** Number of logical dimensions. */
    constexpr size_type size() const noexcept { return dimensions_; }

    /** Number of whole storage values. */
    constexpr size_type size_values() const noexcept { return dimensions_ / dimensions_per_value<value_type>(); }

    /** Bytes in those storage values. */
    constexpr size_type size_bytes() const noexcept { return size_values() * sizeof(value_type); }

    /** Check if empty. */
    constexpr bool empty() const noexcept { return dimensions_ == 0; }

    /** Contextual-bool: truthy when the handle is non-empty. Enables the <tt>if(!v)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Stride in bytes. */
    constexpr difference_type stride_bytes() const noexcept { return stride_; }

    /** True if contiguous. */
    constexpr bool is_contiguous() const noexcept {
        return stride_ == static_cast<difference_type>(sizeof(value_type));
    }

    /** Raw byte pointer. */
    constexpr byte_t *byte_data() const noexcept { return data_; }

    /** Typed pointer (only valid if contiguous). */
    constexpr value_type *data() const noexcept { return reinterpret_cast<value_type *>(data_); }

    /** The storage as C kernels take it: @c raw_t for NumKong's types, else the type itself. */
    constexpr raw_value_type *raw_values_data() const noexcept { return reinterpret_cast<raw_value_type *>(data_); }

    /** Storage values as a contiguous span; @c unexpected_dimensions_k for a strided span or one
     *  ending mid-value. */
    constexpr expected<std::span<value_type>> values() const noexcept {
        if (!is_contiguous() || !fills_whole_values_<value_type>(dimensions_))
            return {{}, status_t::unexpected_dimensions_k};
        return {{data(), dimensions_ / dimensions_per_value<value_type>()}, status_t::success_k};
    }

    /** Implicit conversion to const view. */
    constexpr operator vector_view<value_type>() const noexcept {
        return {static_cast<byte_t const *>(data_), dimensions_, stride_};
    }

    /** The planar row of a block-scaled span, as @ref vector_view::cref reads it. */
    template <a_block_scaled_dtype block_scaled_type_ = value_type>
    constexpr typename block_scaled_type_::cref_t cref(std::size_t first_dimension = 0) const noexcept {
        return vector_view<value_type>(*this).template cref<block_scaled_type_>(first_dimension);
    }

    /** The writable twin of @ref vector_view::cref. */
    template <a_block_scaled_dtype block_scaled_type_ = value_type>
    constexpr typename block_scaled_type_::ref_t ref(std::size_t first_dimension = 0) const noexcept {
        using elements_t = typename block_scaled_type_::element_t::raw_t;
        using scales_t = typename block_scaled_type_::scale_t::raw_t;
        constexpr std::size_t bits_k = block_scaled_type_::element_bits();
        nk_assert_(is_contiguous() && fills_whole_values_<block_scaled_type_>(dimensions_) &&
                   fills_whole_values_<block_scaled_type_>(first_dimension));
        typename block_scaled_type_::ref_t row {};
        row.elements = reinterpret_cast<elements_t *>(data_ + first_dimension * bits_k / 8);
        row.scales = reinterpret_cast<scales_t *>(data_ + dimensions_ * bits_k / 8) +
                     first_dimension / block_scaled_type_::dimensions_per_value();
        return row;
    }

    /** Mutable integral indexing. Signed negatives wrap from end. */
    template <std::integral index_type_>
    constexpr decltype(auto) operator[](index_type_ idx) const noexcept {
        auto i = resolve_index_(idx, dimensions_);
        nk_assert_(i < dimensions_);
        constexpr auto dims_per_value = dimensions_per_value<value_type>();
        return dimension_ref_at_<value_type>(data_ + static_cast<difference_type>(i / dims_per_value) * stride_,
                                             i % dims_per_value);
    }

    /** Sub-slice via range. */
    constexpr vector_span operator[](range_t r) const noexcept {
        size_type start, stop;
        resolve_range_(r, dimensions_, start, stop);
        auto count = range_extent_(start, stop, r.step);
        return {data_ + static_cast<difference_type>(start) * stride_, count, stride_ * r.step};
    }

    /** Select all elements. */
    constexpr vector_span operator[](all_t) const noexcept { return *this; }

    /** A reversed span, as @ref vector_view::rev. */
    constexpr vector_span rev() const noexcept {
        if (dimensions_ == 0) return *this;
        return {data_ + static_cast<difference_type>(dimensions_ - 1) * stride_, dimensions_, -stride_};
    }

    /** Dimension iterator to beginning. The handle is shallow-const, so iteration yields mutable
     *  refs. */
    constexpr iterator begin() const noexcept { return {const_cast<vector_span &>(*this), 0}; }
    constexpr const_iterator cbegin() const noexcept { return {*this, 0}; }

    /** Dimension iterator to end. */
    constexpr iterator end() const noexcept { return {const_cast<vector_span &>(*this), dimensions_}; }
    constexpr const_iterator cend() const noexcept { return {*this, dimensions_}; }

    /**
     *  @brief Zero-fill every element. memset on the contiguous fast path, one memset per element
     *      on the strided slow path.
     *
     *  @par Statuses:
     *  - @c misaligned_k A strided sub-byte span.
     */
    status_t fill_zeros() noexcept {
        static_assert(is_memset_zero_safe_v<value_type>,
                      "fill_zeros clears bytes with memset, so all-zero bytes must read back as the value zero");
        if (data_ == nullptr || dimensions_ == 0) return status_t::success_k;
        if constexpr (dimensions_per_value<value_type>() > 1) {
            if (!is_contiguous()) return status_t::misaligned_k;
            auto byte_count = dimensions_ / dimensions_per_value<value_type>() * sizeof(value_type);
            std::memset(static_cast<void *>(data_), 0, byte_count);
            return status_t::success_k;
        }
        else {
            if (is_contiguous()) {
                std::memset(static_cast<void *>(data_), 0, dimensions_ * sizeof(value_type));
                return status_t::success_k;
            }
            for (size_type element_index = 0; element_index < dimensions_; ++element_index)
                std::memset(static_cast<void *>(data_ + static_cast<difference_type>(element_index) * stride_), 0,
                            sizeof(value_type));
            return status_t::success_k;
        }
    }

    /**
     *  @brief Fill every element with @p value, mirroring the free @c fill on tensor_span: 1-byte
     *      storage uses a single byte_pattern memset, multi-byte storage a typed broadcast loop.
     *
     *  @par Statuses:
     *  - @c misaligned_k A strided sub-byte span.
     */
    status_t fill(value_type value) noexcept {
        if (status_t status = fill_zeros(); failed(status)) return status;
        value_type const default_value {};
        if (std::memcmp(&value, &default_value, sizeof(value_type)) == 0) return status_t::success_k;
        if constexpr (sizeof(value_type) == 1) {
            unsigned char byte_pattern;
            std::memcpy(&byte_pattern, &value, 1);
            if constexpr (dimensions_per_value<value_type>() > 1) {
                auto byte_count = dimensions_ / dimensions_per_value<value_type>() * sizeof(value_type);
                std::memset(static_cast<void *>(data_), byte_pattern, byte_count);
                return status_t::success_k;
            }
            else {
                if (is_contiguous()) {
                    std::memset(static_cast<void *>(data_), byte_pattern, dimensions_ * sizeof(value_type));
                    return status_t::success_k;
                }
                for (size_type element_index = 0; element_index < dimensions_; ++element_index)
                    std::memset(static_cast<void *>(data_ + static_cast<difference_type>(element_index) * stride_),
                                byte_pattern, sizeof(value_type));
                return status_t::success_k;
            }
        }
        else {
            if (is_contiguous()) {
                auto *typed_data = reinterpret_cast<value_type *>(data_);
                for (size_type element_index = 0; element_index < dimensions_; ++element_index)
                    typed_data[element_index] = value;
                return status_t::success_k;
            }
            for (size_type element_index = 0; element_index < dimensions_; ++element_index) {
                auto *target = reinterpret_cast<value_type *>(data_ +
                                                              static_cast<difference_type>(element_index) * stride_);
                *target = value;
            }
            return status_t::success_k;
        }
    }

    /**
     *  @brief Copy from a same-size view. memcpy on the contiguous fast path, per-element copy on
     *      the strided slow path.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k A size mismatch.
     *  - @c misaligned_k Strided sub-byte operands.
     */
    status_t copy_from(vector_view<value_type> input) noexcept {
        if (input.size() != dimensions_) return status_t::unexpected_dimensions_k;
        if (dimensions_ == 0) return status_t::success_k;
        if constexpr (dimensions_per_value<value_type>() > 1) {
            if (!is_contiguous() || !input.is_contiguous()) return status_t::misaligned_k;
            auto byte_count = dimensions_ / dimensions_per_value<value_type>() * sizeof(value_type);
            std::memcpy(static_cast<void *>(data_), static_cast<void const *>(input.byte_data()), byte_count);
            return status_t::success_k;
        }
        else {
            if (is_contiguous() && input.is_contiguous()) {
                std::memcpy(static_cast<void *>(data_), static_cast<void const *>(input.byte_data()),
                            dimensions_ * sizeof(value_type));
                return status_t::success_k;
            }
            auto input_stride = input.stride_bytes();
            for (size_type element_index = 0; element_index < dimensions_; ++element_index) {
                auto *target = reinterpret_cast<value_type *>(data_ +
                                                              static_cast<difference_type>(element_index) * stride_);
                auto const *source = reinterpret_cast<value_type const *>(
                    input.byte_data() + static_cast<difference_type>(element_index) * input_stride);
                *target = *source;
            }
            return status_t::success_k;
        }
    }
};

#pragma endregion Vector Span

#pragma region Byte Views

/** The bytes a contiguous typed @p view spans, one byte apart, as @c std::as_bytes takes a span;
 *  empty when the view is strided, ends mid-value, or spans more bytes than the largest
 *  @c std::ptrdiff_t can count. */
template <typename value_type_>
constexpr vector_view<std::byte> as_bytes(vector_view<value_type_> view) noexcept {
    if (!view.is_contiguous() || !fills_whole_values_<value_type_>(view.size())) return {};
    std::size_t const values = view.size() / dimensions_per_value<value_type_>();
    if (values > static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)()) / sizeof(value_type_))
        return {};
    return {view.byte_data(), values * sizeof(value_type_), 1};
}

/** The read-only bytes a contiguous typed @p span spans, as @ref as_bytes of its view. */
template <typename value_type_>
constexpr vector_view<std::byte> as_bytes(vector_span<value_type_> span) noexcept {
    return as_bytes(vector_view<value_type_>(span));
}

/** The writable bytes a contiguous typed @p span spans, as @c std::as_writable_bytes takes a
 *  span. */
template <typename value_type_>
constexpr vector_span<std::byte> as_writable_bytes(vector_span<value_type_> span) noexcept {
    vector_view<std::byte> const bytes = as_bytes(vector_view<value_type_>(span));
    return {bytes.byte_data() ? span.byte_data() : nullptr, bytes.size(), 1};
}

/** The @p value_type_ values contiguous @p bytes hold, the reverse of @ref as_bytes ; empty when
 *  the bytes are strided, end mid-value or start misaligned for @p value_type_ . */
template <typename value_type_>
constexpr vector_view<value_type_> as_values(vector_view<std::byte> bytes) noexcept {
    if (!bytes.is_contiguous() || bytes.size() % sizeof(value_type_) != 0) return {};
    if (reinterpret_cast<std::uintptr_t>(bytes.byte_data()) % alignof(value_type_) != 0) return {};
    return {bytes.byte_data(), bytes.size() / sizeof(value_type_) * dimensions_per_value<value_type_>(),
            sizeof(value_type_)};
}

/** The read-only @p value_type_ values a contiguous byte @p span holds, as @ref as_values of its
 *  view. */
template <typename value_type_>
constexpr vector_view<value_type_> as_values(vector_span<std::byte> bytes) noexcept {
    return as_values<value_type_>(vector_view<std::byte>(bytes));
}

/** The writable @p value_type_ values contiguous @p bytes hold, as @ref as_values reads them. */
template <typename value_type_>
constexpr vector_span<value_type_> as_writable_values(vector_span<std::byte> bytes) noexcept {
    vector_view<value_type_> const values = as_values<value_type_>(vector_view<std::byte>(bytes));
    return {values.byte_data() ? bytes.byte_data() : nullptr, values.size(), sizeof(value_type_)};
}

#pragma endregion Byte Views

#pragma region Vector

/**
 *  @brief Owning, resizable-within-capacity, SIMD-aligned vector.
 *
 *  Use the <tt>zeros()</tt>/<tt>uninitialized()</tt> factories for non-throwing construction, which return the
 *  vector with the @c status_t explaining a failure, or <tt>from_raw()</tt> to adopt existing memory.
 *  <tt>resize()</tt> changes the size within the allocated <tt>capacity()</tt> without moving <tt>values_data()</tt>;
 *  <tt>reserve()</tt> is the explicit opt-in that may reallocate to grow capacity.
 *
 *  Supports signed indexing (<tt>v[-1]</tt>), sub-byte types via proxy references, and slicing via
 *  <tt>operator[](range_t)</tt>.
 *
 *  @tparam value_type_ Element type.
 *  @tparam allocator_type_ Allocator (default: heap_allocator).
 */
template <typename value_type_, typename allocator_type_ = heap_allocator<value_type_>>
struct vector {
    using value_type = value_type_;
    using raw_value_type = typename raw_pod_type<value_type>::type;

    using allocator_type = allocator_type_;
    using alloc_traits = std::allocator_traits<allocator_type_>;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using pointer = value_type_ *;
    using const_pointer = value_type_ const *;

    using iterator = dimension_iterator<vector>;
    using const_iterator = dimension_iterator<vector const>;

  private:
    pointer data_ = nullptr;
    size_type dimensions_ = 0;
    size_type capacity_values_ = 0; // Allocated storage values; the size may cover any prefix of them.
    [[no_unique_address]] allocator_type_ alloc_;

    /** Convert dimension count to value count. */
    static constexpr size_type dimensions_to_values(size_type dimensions) noexcept {
        return dimensions / dimensions_per_value<value_type>();
    }

  public:
    /** Default constructor — empty vector with default allocator. */
    vector() noexcept = default;

    /** Construct with custom allocator. */
    constexpr explicit vector(allocator_type_ const &alloc) noexcept : alloc_(alloc) {}

    /** Destructor — deallocates memory. */
    ~vector() noexcept {
        if (data_) alloc_traits::deallocate(alloc_, data_, capacity_values_);
    }

    /** Move constructor. */
    constexpr vector(vector &&other) noexcept
        : data_(std::exchange(other.data_, nullptr)), dimensions_(std::exchange(other.dimensions_, 0)),
          capacity_values_(std::exchange(other.capacity_values_, 0)), alloc_(std::move(other.alloc_)) {}

    /** Move assignment with allocator propagation. */
    vector &operator=(vector &&other) noexcept {
        if (this != &other) {
            if (data_) alloc_traits::deallocate(alloc_, data_, capacity_values_);
            if constexpr (alloc_traits::propagate_on_container_move_assignment::value) alloc_ = std::move(other.alloc_);
            data_ = std::exchange(other.data_, nullptr);
            dimensions_ = std::exchange(other.dimensions_, 0);
            capacity_values_ = std::exchange(other.capacity_values_, 0);
        }
        return *this;
    }

    vector(vector const &) = delete;
    vector &operator=(vector const &) = delete;

    /**
     *  @brief Factory: allocate a zero-initialized vector with @p dims dimensions.
     *  @return The vector, empty for zero @p dims.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p dims is not a whole number of storage values.
     */
    static expected<vector> zeros(size_type dims, allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        auto result = uninitialized(dims, alloc);
        if (!result) return result;
        pointer ptr = result.value.data_;
        size_type values = result.value.capacity_values_;
        if constexpr (is_memset_zero_safe_v<value_type_>) {
            if (values) std::memset(static_cast<void *>(ptr), 0, values * sizeof(value_type_));
        }
        else
            for (size_type i = 0; i < values; ++i) ptr[i] = value_type_ {};
        return result;
    }

    /**
     *  @brief Factory: allocate a vector filled with @p val.
     *  @return The vector, empty for zero @p dims.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p dims is not a whole number of storage values.
     */
    static expected<vector> full(size_type dims, value_type_ val, allocator_type_ alloc = {}) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        auto result = uninitialized(dims, alloc);
        if (!result) return result;
        for (size_type i = 0; i < result.value.capacity_values_; ++i) result.value.data_[i] = val;
        return result;
    }

    /**
     *  @brief Factory: allocate an uninitialized vector.
     *  @return The vector, empty for zero @p dims.
     *  @warning Contents are uninitialized. Caller must fill before reading.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k @p dims is not a whole number of storage values.
     */
    static expected<vector> uninitialized(size_type dims, allocator_type_ alloc = {}) noexcept {
        vector v(alloc);
        if (!fills_whole_values_<value_type>(dims)) return {std::move(v), status_t::unexpected_dimensions_k};
        size_type values = dimensions_to_values(dims);
        if (values == 0) return {std::move(v), status_t::success_k};
        pointer ptr = alloc_traits::allocate(v.alloc_, values);
        if (!ptr) return {std::move(v), status_t::bad_alloc_k};
        v.data_ = ptr;
        v.dimensions_ = dims;
        v.capacity_values_ = values;
        return {std::move(v), status_t::success_k};
    }

    /**
     *  @brief Factory: adopt raw memory. Caller transfers ownership.
     *  @param[in] ptr Pointer to data (must have been allocated by @p alloc).
     *  @param[in] dims Number of logical dimensions, a whole number of storage values.
     *  @param[in] alloc Allocator instance.
     */
    [[nodiscard]] static vector from_raw(pointer ptr, size_type dims, allocator_type_ alloc = {}) noexcept {
        nk_assert_(fills_whole_values_<value_type>(dims));
        vector v(alloc);
        v.data_ = ptr;
        v.dimensions_ = dims;
        v.capacity_values_ = dimensions_to_values(dims);
        return v;
    }

    /** Swap with another vector. */
    constexpr void swap(vector &other) noexcept {
        using std::swap;
        swap(data_, other.data_);
        swap(dimensions_, other.dimensions_);
        swap(capacity_values_, other.capacity_values_);
        if constexpr (alloc_traits::propagate_on_container_swap::value) swap(alloc_, other.alloc_);
    }

    /** Allocated storage-value capacity — the ceiling <tt>resize()</tt> honors. */
    constexpr size_type capacity() const noexcept { return capacity_values_; }

    /**
     *  @brief Resize in place to @p dims dimensions without reallocating: succeeds iff @p dims is a
     *      whole number of storage values that fits <tt>capacity()</tt>, so <tt>values_data()</tt> never moves.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k Leaving the size untouched.
     */
    constexpr status_t resize(size_type dims) noexcept {
        if (!fills_whole_values_<value_type>(dims) || dimensions_to_values(dims) > capacity_values_)
            return status_t::unexpected_dimensions_k;
        dimensions_ = dims;
        return status_t::success_k;
    }

    /**
     *  @brief Grow the allocated <tt>capacity()</tt> to at least @p values storage values. Unlike
     *      <tt>resize()</tt>, this may reallocate and move <tt>values_data()</tt>; the live elements are
     *      preserved. No-op when already large enough.
     *
     *  A failed growth leaves the state unchanged.
     */
    status_t reserve(size_type values) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        if (values <= capacity_values_) return status_t::success_k;
        pointer fresh = alloc_traits::allocate(alloc_, values);
        if (!fresh) return status_t::bad_alloc_k;
        if (data_) {
            size_type const live = dimensions_to_values(dimensions_);
            if (live)
                std::memcpy(static_cast<void *>(fresh), static_cast<void const *>(data_), live * sizeof(value_type_));
            alloc_traits::deallocate(alloc_, data_, capacity_values_);
        }
        data_ = fresh;
        capacity_values_ = values;
        return status_t::success_k;
    }

    /** Size to @p dims dimensions for work queued on @p stream next, dropping the elements when
     *  that takes a larger block. Memory the host can't copy grows only this way, and as it follows
     *  its allocator's stream, any other one is @c device_memory_mismatch_k. A failure leaves the
     *  vector and its elements unchanged. */
    status_t resize_uninitialized(size_type dims, nk_stream_t stream) noexcept {
        if constexpr (!a_host_accessible_allocator<allocator_type_>)
            if (stream != alloc_.handle) return status_t::device_memory_mismatch_k;
        if (succeeded(resize(dims))) return status_t::success_k;
        auto [fresh, status] = uninitialized(dims, alloc_);
        if (succeeded(status)) *this = std::move(fresh);
        return status;
    }

    /** Reset to an empty size while keeping <tt>capacity()</tt>; storage frees on destruction. */
    constexpr void clear() noexcept { dimensions_ = 0; }

    /** Number of logical dimensions. */
    constexpr size_type size() const noexcept { return dimensions_; }

    /** Check if empty. */
    constexpr bool empty() const noexcept { return dimensions_ == 0; }

    /** Contextual-bool: truthy when the vector owns storage. Enables the <tt>if(!v)</tt> empty-check
     *  idiom. */
    constexpr explicit operator bool() const noexcept { return !empty(); }

    /** Number of storage values. */
    constexpr size_type size_values() const noexcept { return dimensions_to_values(dimensions_); }

    /** Size in bytes. */
    constexpr size_type size_bytes() const noexcept { return dimensions_to_values(dimensions_) * sizeof(value_type_); }

    /** Pointer to underlying data. */
    constexpr value_type *values_data() noexcept nk_lifetime_bound_ { return data_; }
    constexpr value_type const *values_data() const noexcept nk_lifetime_bound_ { return data_; }

    /** Pointer to the storage, by which @c a_readable_vector_of reads the vector. */
    constexpr value_type *data() noexcept nk_lifetime_bound_ { return data_; }
    constexpr value_type const *data() const noexcept nk_lifetime_bound_ { return data_; }

    constexpr raw_value_type *raw_values_data() noexcept nk_lifetime_bound_ {
        return reinterpret_cast<raw_value_type *>(data_);
    }
    constexpr raw_value_type const *raw_values_data() const noexcept nk_lifetime_bound_ {
        return reinterpret_cast<raw_value_type const *>(data_);
    }

    /** Stride in bytes between consecutive elements. */
    constexpr difference_type stride_bytes() const noexcept { return view().stride_bytes(); }

    /** True if elements are stored contiguously, which an owned vector always is. */
    constexpr bool is_contiguous() const noexcept { return view().is_contiguous(); }

    /** Storage values as a contiguous span; @c unexpected_dimensions_k when ending mid-value. */
    constexpr expected<std::span<value_type const>> values() const noexcept nk_lifetime_bound_ {
        return view().values();
    }
    constexpr expected<std::span<value_type>> values() noexcept nk_lifetime_bound_ { return span().values(); }

    /** The storage values as one contiguous span, with sub-byte types as packed tuples. */
    constexpr operator std::span<value_type>() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {data_, dimensions_to_values(dimensions_)};
    }
    constexpr operator std::span<value_type const>() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {data_, dimensions_to_values(dimensions_)};
    }

    /** The planar row of a block-scaled vector from @p first_dimension on, as kernels read it. */
    template <a_block_scaled_dtype block_scaled_type_ = value_type>
    constexpr typename block_scaled_type_::cref_t cref(std::size_t first_dimension = 0) const noexcept
        nk_lifetime_bound_ {
        return view().template cref<block_scaled_type_>(first_dimension);
    }

    /** The writable twin of @ref cref. */
    template <a_block_scaled_dtype block_scaled_type_ = value_type>
    constexpr typename block_scaled_type_::ref_t ref(std::size_t first_dimension = 0) noexcept nk_lifetime_bound_ {
        return span().template ref<block_scaled_type_>(first_dimension);
    }

    /** A reversed view or span. */
    constexpr vector_view<value_type> rev() const noexcept nk_lifetime_bound_ { return view().rev(); }
    constexpr vector_span<value_type> rev() noexcept nk_lifetime_bound_ { return span().rev(); }

    /** Get a copy of the allocator. */
    constexpr allocator_type get_allocator() const noexcept { return alloc_; }

    /**
     *  @brief Signed dimension access. Negative indices wrap from end.
     *  @return A proxy reference for sub-byte types, or a direct reference for normal types.
     */
    template <std::integral index_type_>
        requires(a_host_accessible_allocator<allocator_type_>)
    constexpr dimension_ref<value_type> operator[](index_type_ idx) noexcept nk_lifetime_bound_ {
        auto i = resolve_index_(idx, dimensions_);
        nk_assert_(i < dimensions_);
        constexpr auto dims_per_value = dimensions_per_value<value_type>();
        return dimension_ref_at_<value_type>(data_ + i / dims_per_value, i % dims_per_value);
    }

    template <std::integral index_type_>
        requires(a_host_accessible_allocator<allocator_type_>)
    constexpr decltype(auto) operator[](index_type_ idx) const noexcept {
        auto i = resolve_index_(idx, dimensions_);
        nk_assert_(i < dimensions_);
        constexpr auto dims_per_value = dimensions_per_value<value_type>();
        return dimension_at_<value_type>(data_ + i / dims_per_value, i % dims_per_value);
    }

    /** Slice via range_t, returns a vector_span. */
    constexpr vector_span<value_type> operator[](range_t r) noexcept nk_lifetime_bound_ {
        size_type start, stop;
        resolve_range_(r, dimensions_, start, stop);
        auto count = range_extent_(start, stop, r.step);
        auto stride = static_cast<difference_type>(sizeof(value_type)) * r.step;
        return {reinterpret_cast<byte_t *>(data_) +
                    static_cast<difference_type>(start) * static_cast<difference_type>(sizeof(value_type)),
                count, stride};
    }

    /** Slice via range_t (const), returns a vector_view. */
    constexpr vector_view<value_type> operator[](range_t r) const noexcept nk_lifetime_bound_ {
        size_type start, stop;
        resolve_range_(r, dimensions_, start, stop);
        auto count = range_extent_(start, stop, r.step);
        auto stride = static_cast<difference_type>(sizeof(value_type)) * r.step;
        return {reinterpret_cast<byte_t const *>(data_) +
                    static_cast<difference_type>(start) * static_cast<difference_type>(sizeof(value_type)),
                count, stride};
    }

    /** Select all elements as a span. */
    constexpr vector_span<value_type> operator[](all_t) noexcept nk_lifetime_bound_ { return span(); }

    /** Select all elements as a view. */
    constexpr vector_view<value_type> operator[](all_t) const noexcept nk_lifetime_bound_ { return view(); }

    /** Create an immutable view. */
    constexpr vector_view<value_type> view() const noexcept nk_lifetime_bound_ { return {data_, dimensions_}; }

    /** Create a mutable span. */
    constexpr vector_span<value_type> span() noexcept nk_lifetime_bound_ { return {data_, dimensions_}; }

    /** Dimension iterator to beginning. */
    constexpr iterator begin() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {*this, 0};
    }
    constexpr const_iterator begin() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {*this, 0};
    }
    constexpr const_iterator cbegin() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {*this, 0};
    }

    /** Dimension iterator to end. */
    constexpr iterator end() noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {*this, dimensions_};
    }
    constexpr const_iterator end() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {*this, dimensions_};
    }
    constexpr const_iterator cend() const noexcept nk_lifetime_bound_
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return {*this, dimensions_};
    }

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

    /** Copy from a same-size view. */
    status_t copy_from(vector_view<value_type> input) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return span().copy_from(input);
    }
};

/** Non-member swap. */
template <typename value_type_, typename allocator_type_>
constexpr void swap(vector<value_type_, allocator_type_> &a, vector<value_type_, allocator_type_> &b) noexcept {
    a.swap(b);
}

/**
 *  @brief The move-only owner behind every pack in one buffer, like @c dots_packed_matrix.
 *  @tparam kind_ An incomplete tag of the verb that packs it, so packs of two kinds never mix.
 *  @tparam value_type_ The input type of the packed operand.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for the buffer.
 */
template <typename kind_, a_dtype value_type_, typename allocator_type_>
class packed_matrix_ {
    using byte_allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<byte_t>;
    vector<byte_t, byte_allocator_t> storage_;

  public:
    using value_type = value_type_;
    using allocator_type = allocator_type_;
    packed_matrix_() noexcept = default;
    explicit packed_matrix_(allocator_type_ alloc) noexcept : storage_(byte_allocator_t(alloc)) {}
    packed_matrix_(packed_matrix_ &&) noexcept = default;
    packed_matrix_ &operator=(packed_matrix_ &&) noexcept
        requires(std::allocator_traits<byte_allocator_t>::is_always_equal::value ||
                 std::allocator_traits<byte_allocator_t>::propagate_on_container_move_assignment::value)
    = default;

    /** True before the first pack, after a failed one and after moving the storage out. */
    bool empty() const noexcept { return storage_.empty(); }

    /** Borrows the buffer in the allocator's address space for a raw kernel call. */
    void const *data() const noexcept nk_lifetime_bound_ { return storage_.data(); }

    /** The allocator, whose stream decides the device of the pack. */
    allocator_type get_allocator() const noexcept { return allocator_type(storage_.get_allocator()); }

    /** Bytes occupied by the packed data, including headers and alignment padding. */
    std::size_t size_bytes() const noexcept { return storage_.size_bytes(); }

    /** Bytes the next pack can take without moving the buffer. */
    std::size_t capacity_bytes() const noexcept { return storage_.capacity(); }

    /** Grows the buffer to at least @p bytes while preserving the current pack, which the host
     *  copies once all prior reads and writes finish. A failed allocation leaves it untouched. */
    status_t reserve(std::size_t bytes) noexcept
        requires(a_host_accessible_allocator<allocator_type_>)
    {
        return storage_.reserve(bytes);
    }

    /** Sizes the buffer for work queued on @p stream next and has @p pack write it. A failed
     *  allocation keeps the previous pack, and a failed @p pack leaves none. */
    status_t repack_(std::size_t bytes, nk_stream_t stream, auto &&pack) noexcept {
        if (status_t const status = storage_.resize_uninitialized(bytes, stream); failed(status)) return status;
        status_t const status = static_cast<status_t>(pack(storage_.data()));
        if (failed(status)) storage_.clear();
        return status;
    }
};

static_assert(std::ranges::random_access_range<vector<f32_t>>, "Owning vectors feed std::ranges algorithms and views");
static_assert(std::ranges::random_access_range<vector_span<i4x2_t>>,
              "Mutable spans of sub-byte values feed std::ranges algorithms and views");
static_assert(std::ranges::random_access_range<vector_view<u1x8_t> const>,
              "Read-only views of sub-byte values feed std::ranges algorithms and views");
static_assert(std::convertible_to<vector<i4x2_t> &, std::span<i4x2_t>>,
              "Owning vectors pass to span-taking APIs over their packed storage values");
static_assert(std::convertible_to<vector<e2m1x2_t> const &, std::span<e2m1x2_t const>>,
              "Const owning vectors pass to span-taking APIs over their packed storage values");

#pragma endregion Vector

#pragma region Vector Concepts

/** Read members every vector handle offers, views, spans and owners alike, so callers reach any
 *  of them without converting first. */
template <typename vector_type_>
concept a_vector_handle_ = requires(vector_type_ const &vector) {
    vector.size();
    vector.size_values();
    vector.size_bytes();
    vector.empty();
    vector.stride_bytes();
    vector.is_contiguous();
    vector.data();
    vector.raw_values_data();
    vector.values();
    vector.rev();
} && (a_plain_dtype<typename vector_type_::value_type> || requires(vector_type_ const &vector) { vector.cref(); });

/** Write members every mutable vector handle offers, spans and owners alike. */
template <typename vector_type_>
concept a_writable_vector_handle_ = a_vector_handle_<vector_type_> &&
                                    requires(vector_type_ &vector, typename vector_type_::value_type value,
                                             vector_view<typename vector_type_::value_type> input) {
                                        vector.fill_zeros();
                                        vector.fill(value);
                                        vector.copy_from(input);
                                    } &&
                                    (a_plain_dtype<typename vector_type_::value_type> ||
                                     requires(vector_type_ &vector) { vector.ref(); });

static_assert(a_vector_handle_<vector_view<f32_t>> && a_writable_vector_handle_<vector_span<f32_t>> &&
                  a_writable_vector_handle_<vector<f32_t>> && a_vector_handle_<vector_view<u4x2_t>> &&
                  a_writable_vector_handle_<vector_span<u4x2_t>> && a_writable_vector_handle_<vector<u4x2_t>> &&
                  a_vector_handle_<vector_view<nvfp4_t>> && a_writable_vector_handle_<vector_span<nvfp4_t>> &&
                  a_writable_vector_handle_<vector<nvfp4_t>>,
              "every vector handle offers the same members, so callers never convert one to reach a member");

#pragma endregion Vector Concepts

} // namespace ashvardanian::numkong

#endif // NUMKONG_VECTOR_HPP
