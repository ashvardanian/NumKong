/**
 *  @file cpp/numkong/attention.hpp
 *  @author Ash Vardanian
 *  @date July 7, 2026
 *  @brief C++ bindings for multi-target ragged scaled-dot-product attention kernels.
 *
 *  Heads, depth and token strides come from [tokens,heads,depth] tensors. Query offsets
 *  describe the current batch independently of the slots reserved in the key-value pack.
 *
 *  Segment @c s holds <tt>lengths[s]</tt> keys starting at <tt>offsets[s]</tt>. Rows up to
 *  <tt>offsets[s + 1]</tt> beyond those keys stay zero until an append fills them.
 *  @code{.cpp}
 *  auto [packed, written] = nk::attention_packed_matrix<nk::bf16_t>::make(keys, values, offsets, lengths);
 *  if (nk::failed(written)) return written;
 *  std::size_t const all_keys = (std::numeric_limits<std::size_t>::max)(), causal = 0;
 *  return nk::attention_packed(queries, packed, query_offsets, output, log_sum_exp, kv_heads, scale, all_keys, causal,
 *                              workspace);
 *  @endcode
 */
#ifndef NUMKONG_ATTENTION_HPP
#define NUMKONG_ATTENTION_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <limits>      // `std::numeric_limits`
#include <type_traits> // `std::is_same_v`
#include <utility>     // `std::move`

#include "numkong/attention.h" // `nk_attention_pack_size_bf16_best`
#include "numkong/devices.hpp" // `stream`
#include "numkong/tensor.hpp"  // `matrix_view`

namespace ashvardanian::numkong {

/**
 *  @brief Bounds the packed KV-cache of a ragged batch of segments, however its tokens split.
 *  @param[in] key_value_head_count Number of K/V heads, a nonzero divisor of the query head count.
 *  @param[in] depth Head dimension; any value ≥ 1.
 *  @param[in] token_count Key rows across all segments' slots, which every pack reserves.
 *  @param[in] segment_count Number of segments packed together.
 *  @param[in] stream The stream of the pack's allocator, the CPU's by default.
 *  @return The size in bytes.
 *
 *  @tparam value_type_ One of @c bf16_t, @c f16_t, @c e4m3_t, @c i8_t or a block-scaled format.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<std::size_t> attention_pack_size(std::size_t key_value_head_count, std::size_t depth, std::size_t token_count,
                                          std::size_t segment_count, stream<vendor_> const &stream = {}) noexcept {
    auto const call = [key_value_head_count, depth, token_count, segment_count, &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(
            kernel(key_value_head_count, depth, token_count, segment_count, &workspace, stream.capabilities()));
        return expected<std::size_t> {static_cast<std::size_t>(workspace.device.fastest_bytes), status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_pack_size_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_attention_pack_size_f16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_attention_pack_size_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_attention_pack_size_i8_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_attention_pack_size_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_attention_pack_size_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_attention_pack_size_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_attention_pack_size_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_attention_pack_size_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_attention_pack_size_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_pack_size has no kernel for this dtype");
}

/** Whether @p tokens is a non-empty @b [tokens,heads,depth] view or span with contiguous heads, the
 *  one layout the attention kernels stride over. */
template <typename tokens_type_>
constexpr bool attention_rows_supported_(tokens_type_ const &tokens) noexcept {
    constexpr std::size_t bytes = sizeof(typename tokens_type_::value_type);
    return tokens.rank() == 3 && tokens.extent(1) != 0 && tokens.extent(2) != 0 && tokens.stride_bytes(2) == bytes &&
           tokens.stride_bytes(1) > 0 && tokens.extent(2) <= (std::numeric_limits<std::size_t>::max)() / bytes &&
           static_cast<std::size_t>(tokens.stride_bytes(1)) == tokens.extent(2) * bytes &&
           tokens.stride_bytes(0) >= 0 &&
           (tokens.extent(0) < 2 ||
            static_cast<std::size_t>(tokens.stride_bytes(0) / tokens.stride_bytes(1)) >= tokens.extent(1));
}

/** Block-scaled tokens may have padding between rows, but their heads are back to back. */
template <a_block_scaled_dtype format_, std::size_t max_rank_>
constexpr bool attention_rows_supported_(block_scaled_tensor_view<format_, max_rank_> const &tokens) noexcept {
    return tokens.rank() == 3 && tokens.is_packed() && attention_rows_supported_(tokens.block_scales());
}

struct attention_packed_shape_t {
    nk_size_t heads, depth, segments;
    nk_u32_t const *key_offsets, *key_lengths;
};

/** Selects the kernel of @c attention_packed_matrix::assign for the dtype and has it fill
 *  @p packed. */
template <a_dtype value_type_, typename allocator_type_, a_readable_tensor_of<value_type_> keys_type_,
          a_readable_tensor_of<value_type_> values_type_>
status_t attention_pack_(packed_matrix_<allocator_type_> &packed, keys_type_ const &keys, values_type_ const &values,
                         vector_view<std::uint32_t> key_offsets, vector_view<std::uint32_t> key_lengths) noexcept {
    auto const [keys_view, keys_status] = view_of<value_type_, 3>(keys);
    if (failed(keys_status)) return keys_status;
    auto const [values_view, values_status] = view_of<value_type_, 3>(values);
    if (failed(values_status)) return values_status;
    auto const stream = allocator_stream_(packed.get_allocator());
    if (!attention_rows_supported_(keys_view) || !attention_rows_supported_(values_view) || key_offsets.empty() ||
        !key_offsets.data() || !key_offsets.is_contiguous())
        return status_t::unexpected_dimensions_k;
    std::size_t const segments = key_offsets.size() - 1;
    if (!key_lengths.empty() && (key_lengths.size() != segments || !key_lengths.is_contiguous()))
        return status_t::unexpected_dimensions_k;
    for (std::size_t axis = 0; axis != 3; ++axis)
        if (keys_view.extent(axis) != values_view.extent(axis)) return status_t::unexpected_dimensions_k;
    // Not the kernels' ordering check: the span sizes the reservation before any kernel runs
    if (key_offsets[0] > key_offsets[segments] || key_offsets[segments] > keys_view.extent(0))
        return status_t::unexpected_dimensions_k;
    std::size_t const heads = keys_view.extent(1), depth = keys_view.extent(2);
    std::size_t const tokens = key_offsets[segments] - key_offsets[0];
    auto const [bytes, size_status] = attention_pack_size<value_type_>(heads, depth, tokens, segments, stream);
    if (failed(size_status)) return size_status;
    auto const call = [&, bytes](auto kernel) {
        return packed.repack_(bytes, stream.get(), [&](byte_t *target) {
            return kernel(heads, depth, key_offsets.data(), key_lengths.empty() ? nullptr : key_lengths.data(),
                          segments, keys_view.raw_values_data(), keys_view.stride_bytes(0),
                          values_view.raw_values_data(), values_view.stride_bytes(0), target, 0,
                          (std::numeric_limits<std::size_t>::max)(), stream.capabilities(), stream.get());
        });
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_pack_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_attention_pack_f16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_attention_pack_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_attention_pack_i8_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_attention_pack_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_attention_pack_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_attention_pack_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_attention_pack_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_attention_pack_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_attention_pack_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_pack has no kernel for this dtype");
}

/**
 *  @brief Move-only key-value cache for ragged scaled dot product attention.
 *  @tparam value_type_ The input type shared by the keys, values and queries.
 *  @tparam allocator_type_ Allocator rebound to @c byte_t for one aligned buffer.
 *
 *  The header, segment directory and packed keys and values occupy one allocation. The
 *  directory holds both the slot boundaries and the live lengths. Read them through
 *  @c shape() after packing completes. Directory pointers borrow that allocation in its
 *  original address space, so a device pointer cannot be dereferenced on the host.
 *
 *  The allocator's stream packs, and streams on its device attend. Keep the pack alive until all
 *  consumers finish, including queued GPU work and any reads of the borrowed directory.
 */
template <a_dtype value_type_, typename allocator_type_ = heap_allocator<byte_t>>
class attention_packed_matrix {
    packed_matrix_<allocator_type_> packed_;
    std::size_t segments_ = 0;

  public:
    using value_type = value_type_;
    using allocator_type = allocator_type_;

    attention_packed_matrix() noexcept = default;
    explicit attention_packed_matrix(allocator_type_ allocator) noexcept : packed_(allocator) {}

    /** @copydoc packed_matrix_::empty */
    bool empty() const noexcept { return packed_.empty(); }
    /** @copydoc packed_matrix_::data */
    void const *data() const noexcept nk_lifetime_bound_ { return packed_.data(); }
    /** @copydoc packed_matrix_::get_allocator */
    allocator_type get_allocator() const noexcept { return packed_.get_allocator(); }

    /** Segments of the last pack, known on the host for a device pack too. */
    std::size_t segments() const noexcept { return segments_; }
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

    /** Packs a ragged batch of K and V tokens into a new pack over @p allocator, as @c assign
     *  packs them. */
    static expected<attention_packed_matrix> make(a_readable_tensor_of<value_type_> auto const &keys,
                                                  a_readable_tensor_of<value_type_> auto const &values,
                                                  vector_view<std::uint32_t> key_offsets,
                                                  vector_view<std::uint32_t> key_lengths,
                                                  allocator_type_ allocator = {}) noexcept {
        attention_packed_matrix made(allocator);
        status_t const status = made.assign(keys, values, key_offsets, key_lengths);
        return {std::move(made), status};
    }

    /**
     *  @brief Packs a ragged batch of K and V tokens on the stream of the allocator and laid out
     *      for it, reusing the buffer when it is large enough.
     *  @param[in] keys @b [tokens,key_value_heads,depth] view, its heads back to back along depth.
     *      Element (token, head, d) sits at token × row stride + (head × depth + d) elements.
     *      Packing fuses no transposition, so depth-major K is transposed in a separate pass first.
     *  @param[in] values @b [tokens,key_value_heads,depth] view laid out like @p keys. Depth-major
     *      V is likewise transposed in a separate pass first.
     *  @param[in] key_offsets Nondecreasing slot boundaries, one more than the segment count.
     *  @param[in] key_lengths Live keys in each slot, at most its width. Zero marks a padding
     *      slot. Pass an empty view to use the full width of every slot.
     *  @return The first shape, capacity or packing error, or success.
     *
     *  Segment @c s holds <tt>key_lengths[s]</tt> keys starting at <tt>key_offsets[s]</tt>.
     *  The caller supplies contiguous host-readable directories. A GPU pack also needs access to
     *  them from the device. Keep the directories, keys and values alive until it finishes. The
     *  keys and values span every slot's rows, spare ones included, as the last offset counts them.
     *
     *  @par Statuses:
     *  - @c unexpected_dimensions_k The views or directories disagree, or the offsets decrease
     *    overall or run past the rows of @p keys.
     *  - A failed allocation returns its status and preserves the previous cache.
     *  - A pack kernel failure empties the owner while retaining its storage.
     */
    status_t assign(a_readable_tensor_of<value_type_> auto const &keys,
                    a_readable_tensor_of<value_type_> auto const &values, vector_view<std::uint32_t> key_offsets,
                    vector_view<std::uint32_t> key_lengths) noexcept {
        status_t const status = attention_pack_<value_type_>(packed_, keys, values, key_offsets, key_lengths);
        if (succeeded(status)) segments_ = key_offsets.size() - 1;
        return status;
    }
};

/**
 *  @brief Reads the KV shape and reports failures recorded by appends since the last pack.
 *  @param[in] key_value_packed The owner whose header to read, on the stream of its allocator.
 *  @return Head count, depth and segment count, with pointers into the pack to the
 *      @c segments + 1 slot boundaries and @c segments live key counts.
 *
 *  An empty owner returns @c unexpected_dimensions_k. Appends that clip rows, or leave out rows
 *  under other tensor scales, report it too until the next pack. A GPU reader refuses capture.
 */
template <a_dtype value_type_, a_host_accessible_allocator allocator_type_>
expected<attention_packed_shape_t> attention_packed_shape(
    attention_packed_matrix<value_type_, allocator_type_> const &key_value_packed) noexcept {
    if (key_value_packed.empty()) return {{}, status_t::unexpected_dimensions_k};
    auto const stream = allocator_stream_(key_value_packed.get_allocator());
    auto const call = [&key_value_packed, &stream](auto kernel) {
        attention_packed_shape_t shape {};
        status_t const status = static_cast<status_t>(kernel(key_value_packed.data(), &shape.heads, &shape.depth,
                                                             &shape.segments, &shape.key_offsets, &shape.key_lengths,
                                                             stream.capabilities(), stream.get()));
        return expected<attention_packed_shape_t> {shape, status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_packed_shape_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_attention_packed_shape_f16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_attention_packed_shape_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_attention_packed_shape_i8_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_attention_packed_shape_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_attention_packed_shape_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_attention_packed_shape_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_attention_packed_shape_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_attention_packed_shape_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_attention_packed_shape_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_packed_shape has no kernel for this dtype");
}

/**
 *  @brief Ragged scaled-dot-product attention against a pre-packed KV-cache, under a band of keys.
 *  @param[in] queries A @b [tokens,heads,depth] view with contiguous heads and channels, one row of
 *      heads × depth elements per token.
 *  @param[in] key_value_packed An @c attention_packed_matrix filled for the device of @p stream,
 *      of the same depth and segment count as the query batch.
 *  @param[in] query_offsets Contiguous first query row of each segment, as segment count + 1 prefix
 *      sums. The last offset must equal the number of query rows.
 *  @param[out] output The shape of @p queries in the attention result type.
 *  @param[out] log_sum_exp Contiguous [tokens,heads] natural log-sum-exp per query token and head,
 *      for training. Pass an empty span to skip it.
 *  @param[in] key_value_head_count Packed K/V heads, a nonzero divisor of the query head count.
 *  @param[in] scale Score multiplier applied before the softmax, typically 1 / √depth.
 *  @param[in] keys_before Visible keys to the left of a query, unlimited at the size maximum.
 *  @param[in] keys_after Visible keys to the right, zero for causal attention.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k on the device of @p stream,
 *      of a size the @c attention_packed_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *
 *  Queries align to the end of each segment's keys: causal sets @p keys_after to 0, and a sliding
 *  window of @c w keys sets @p keys_before to w − 1. The caller supplies valid offsets and a
 *  cache matching the query dimensions. Keep every tensor, offset, scratch buffer and the cache
 *  alive until the stream finishes.
 */
template <a_dtype value_type_, std::size_t max_rank_, typename allocator_type_,
          a_readable_tensor_of<value_type_> queries_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<allocator_type_>())
status_t attention_packed(queries_type_ const &queries,
                          attention_packed_matrix<value_type_, allocator_type_> const &key_value_packed,
                          vector_view<std::uint32_t> query_offsets,
                          tensor_span<typename value_type_::attention_output_t, max_rank_> output,
                          matrix_span<f32_t> log_sum_exp, std::size_t key_value_head_count, f32_t scale,
                          std::size_t keys_before, std::size_t keys_after, std::span<byte_t> workspace,
                          stream<vendor_> const &stream = {}) noexcept {
    auto const [queries_view, queries_status] = view_of<value_type_, 3>(queries);
    if (failed(queries_status)) return queries_status;
    if (key_value_packed.empty() || !attention_rows_supported_(queries_view) || !attention_rows_supported_(output) ||
        !key_value_head_count || queries_view.extent(1) % key_value_head_count ||
        query_offsets.size() != key_value_packed.segments() + 1 || !query_offsets.data() ||
        !query_offsets.is_contiguous())
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(key_value_packed.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    for (std::size_t axis = 0; axis < 3; ++axis)
        if (output.extent(axis) != queries_view.extent(axis)) return status_t::unexpected_dimensions_k;
    if (log_sum_exp.rank() &&
        (log_sum_exp.rank() != 2 || !log_sum_exp.is_contiguous() || log_sum_exp.extent(0) != queries_view.extent(0) ||
         log_sum_exp.extent(1) != queries_view.extent(1)))
        return status_t::unexpected_dimensions_k;
    auto const call = [&queries_view, key_value_head_count, &query_offsets, &scale, keys_before, keys_after,
                       &key_value_packed, &output, &log_sum_exp, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(
            kernel(queries_view.extent(1), key_value_head_count, queries_view.extent(2), query_offsets.data(),
                   queries_view.extent(0), scale.raw_, keys_before, keys_after, queries_view.raw_values_data(),
                   queries_view.stride_bytes(0), key_value_packed.data(), reinterpret_cast<nk_f32_t *>(output.data()),
                   static_cast<std::size_t>(output.stride_bytes(0)), reinterpret_cast<nk_f32_t *>(log_sum_exp.data()),
                   0, (std::numeric_limits<std::size_t>::max)(), workspace.data(), workspace.size(),
                   stream.capabilities(), stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_packed_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_attention_packed_f16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_attention_packed_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_attention_packed_i8_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_attention_packed_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_attention_packed_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>) return call(nk_attention_packed_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>) return call(nk_attention_packed_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>) return call(nk_attention_packed_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>) return call(nk_attention_packed_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_packed has no kernel for this dtype");
}

/**
 *  @brief Reports the scratch @c attention_packed accepts for these shapes.
 *  @param[in] head_count Query heads.
 *  @param[in] key_value_head_count K/V heads, at most @p head_count.
 *  @param[in] depth Head dimension.
 *  @param[in] query_token_count Query rows the call addresses.
 *  @param[in] keys_before Keys visible before each query's position, all of them for @c max.
 *  @param[in] keys_after Keys visible after each query's position, all of them for @c max.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> attention_packed_workspace(std::size_t head_count, std::size_t key_value_head_count,
                                                    std::size_t depth, std::size_t query_token_count,
                                                    std::size_t keys_before, std::size_t keys_after,
                                                    stream<vendor_> const &stream = {}) noexcept {
    auto const call = [head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                       &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(head_count, key_value_head_count, depth, query_token_count,
                                                             keys_before, keys_after, &workspace, stream.capabilities(),
                                                             stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_packed_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, f16_t>) return call(nk_attention_packed_workspace_f16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_attention_packed_workspace_e4m3_best);
    else if constexpr (std::is_same_v<value_type_, i8_t>) return call(nk_attention_packed_workspace_i8_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_attention_packed_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_attention_packed_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_attention_packed_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_attention_packed_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_attention_packed_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_attention_packed_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_packed_workspace has no kernel for this dtype");
}

/**
 *  @brief Gradients of @c attention_packed with respect to its queries, keys and values.
 *  @param[in] queries The forward's queries, a @b [tokens,heads,depth] view.
 *  @param[in] key_value_packed The pack the forward pass read.
 *  @param[in] query_offsets First query row of each segment, as in the forward pass.
 *  @param[in] output The forward's output for these queries and pack.
 *  @param[in] output_gradient Gradient of the loss with respect to @p output, laid out like it,
 *      with the same row stride.
 *  @param[in] log_sum_exp The forward's log-sum-exp for these queries and pack.
 *  @param[out] query_gradient Gradient for @p queries, one row of heads × depth per query token.
 *  @param[out] key_gradient Gradient with respect to the packed keys, one row of
 *      @p key_value_head_count × depth per key token, spanning the live key rows at the original
 *      offsets; rows past a segment's live keys are left unwritten by the kernel.
 *  @param[out] value_gradient Gradient of the packed values, shaped like @p key_gradient.
 *  @param[in] key_value_head_count K/V heads, a nonzero divisor of the query head count.
 *  @param[in] scale Score multiplier of the forward pass.
 *  @param[in] keys_before Keys before each query that it saw in the forward pass.
 *  @param[in] keys_after Keys after each query that it saw in the forward pass.
 *  @param[in] workspace Scratch aligned to @c nk_default_alignment_k on the device of @p stream,
 *      of a size the @c attention_packed_gradients_workspace record accepts.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *
 *  Recomputes the forward weights from @p log_sum_exp. The band must be the forward's. The caller
 *  covers the key rows without a header readback, as the kernel never reads one on a GPU. A pack
 *  of other capabilities is @c missing_kernel_k, since each tier's backward reads its own layout.
 */
template <a_dtype value_type_, std::size_t max_rank_, typename allocator_type_,
          a_readable_tensor_of<value_type_> queries_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
    requires(vendor_ == allocator_vendor_<allocator_type_>())
status_t attention_packed_gradients(
    queries_type_ const &queries, attention_packed_matrix<value_type_, allocator_type_> const &key_value_packed,
    vector_view<std::uint32_t> query_offsets, tensor_view<typename value_type_::attention_output_t, max_rank_> output,
    tensor_view<typename value_type_::gradient_t, max_rank_> output_gradient, matrix_view<f32_t> log_sum_exp,
    tensor_span<typename value_type_::gradient_t, max_rank_> query_gradient,
    tensor_span<typename value_type_::gradient_t, max_rank_> key_gradient,
    tensor_span<typename value_type_::gradient_t, max_rank_> value_gradient, std::size_t key_value_head_count,
    f32_t scale, std::size_t keys_before, std::size_t keys_after, std::span<byte_t> workspace,
    stream<vendor_> const &stream = {}) noexcept {
    auto const [queries_view, queries_status] = view_of<value_type_, 3>(queries);
    if (failed(queries_status)) return queries_status;
    if (key_value_packed.empty() || !attention_rows_supported_(queries_view) || !key_value_head_count ||
        queries_view.extent(1) % key_value_head_count || query_offsets.size() != key_value_packed.segments() + 1 ||
        !query_offsets.data() || !query_offsets.is_contiguous() || log_sum_exp.rank() != 2 ||
        !log_sum_exp.is_contiguous() || log_sum_exp.extent(0) != queries_view.extent(0) ||
        log_sum_exp.extent(1) != queries_view.extent(1))
        return status_t::unexpected_dimensions_k;
    if (stream.capabilities() != allocator_stream_(key_value_packed.get_allocator()).capabilities())
        return status_t::missing_kernel_k;
    auto const matches = [&queries_view](auto const &tensor, std::size_t tokens, std::size_t heads) {
        return attention_rows_supported_(tensor) && tensor.extent(0) == tokens && tensor.extent(1) == heads &&
               tensor.extent(2) == queries_view.extent(2);
    };
    if (!matches(output, queries_view.extent(0), queries_view.extent(1)) ||
        !matches(output_gradient, queries_view.extent(0), queries_view.extent(1)) ||
        !matches(query_gradient, queries_view.extent(0), queries_view.extent(1)) ||
        output.stride_bytes(0) != output_gradient.stride_bytes(0) || !attention_rows_supported_(key_gradient) ||
        key_gradient.extent(1) != key_value_head_count || key_gradient.extent(2) != queries_view.extent(2) ||
        !matches(value_gradient, key_gradient.extent(0), key_value_head_count) ||
        key_gradient.stride_bytes(0) != value_gradient.stride_bytes(0))
        return status_t::unexpected_dimensions_k;
    auto const call = [&queries_view, key_value_head_count, &query_offsets, &scale, keys_before, keys_after,
                       &key_value_packed, &output, &output_gradient, &log_sum_exp, &query_gradient, &key_gradient,
                       &value_gradient, &workspace, &stream](auto kernel) {
        return static_cast<status_t>(kernel(
            queries_view.extent(1), key_value_head_count, queries_view.extent(2), query_offsets.data(),
            queries_view.extent(0), scale.raw_, keys_before, keys_after, queries_view.raw_values_data(),
            queries_view.stride_bytes(0), key_value_packed.data(), reinterpret_cast<nk_f32_t const *>(output.data()),
            reinterpret_cast<nk_f32_t const *>(output_gradient.data()),
            static_cast<std::size_t>(output.stride_bytes(0)), reinterpret_cast<nk_f32_t const *>(log_sum_exp.data()),
            reinterpret_cast<nk_f32_t *>(query_gradient.data()),
            static_cast<std::size_t>(query_gradient.stride_bytes(0)), reinterpret_cast<nk_f32_t *>(key_gradient.data()),
            reinterpret_cast<nk_f32_t *>(value_gradient.data()), static_cast<std::size_t>(key_gradient.stride_bytes(0)),
            0, (std::numeric_limits<std::size_t>::max)(), workspace.data(), workspace.size(), stream.capabilities(),
            stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_packed_gradients_bf16_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>) return call(nk_attention_packed_gradients_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>) return call(nk_attention_packed_gradients_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_attention_packed_gradients_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_attention_packed_gradients_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_attention_packed_gradients_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_attention_packed_gradients_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_packed_gradients has no kernel for this dtype");
}

/**
 *  @brief Reports the scratch @c attention_packed_gradients accepts for these shapes: a panel of
 *      keys and a block of query rows on SIMD CPU tiers, the single pass on GPUs that have one,
 *      and all zero on serial and on the other GPUs.
 *  @param[in] head_count Query heads.
 *  @param[in] key_value_head_count K/V heads, at most @p head_count.
 *  @param[in] depth Head dimension.
 *  @param[in] query_token_count Query rows the call addresses.
 *  @param[in] keys_before Keys before each query that it saw in the forward pass.
 *  @param[in] keys_after Keys after each query that it saw in the forward pass.
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
expected<nk_workspace_t> attention_packed_gradients_workspace(std::size_t head_count, std::size_t key_value_head_count,
                                                              std::size_t depth, std::size_t query_token_count,
                                                              std::size_t keys_before, std::size_t keys_after,
                                                              stream<vendor_> const &stream = {}) noexcept {
    auto const call = [head_count, key_value_head_count, depth, query_token_count, keys_before, keys_after,
                       &stream](auto kernel) {
        nk_workspace_t workspace {};
        status_t const status = static_cast<status_t>(kernel(head_count, key_value_head_count, depth, query_token_count,
                                                             keys_before, keys_after, &workspace, stream.capabilities(),
                                                             stream.get()));
        return expected<nk_workspace_t> {workspace, status};
    };
    if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_packed_gradients_workspace_bf16_best);
    else if constexpr (std::is_same_v<value_type_, nvfp4_t>)
        return call(nk_attention_packed_gradients_workspace_nvfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp4_t>)
        return call(nk_attention_packed_gradients_workspace_mxfp4_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e2m3_t>)
        return call(nk_attention_packed_gradients_workspace_mxfp6e2m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp6e3m2_t>)
        return call(nk_attention_packed_gradients_workspace_mxfp6e3m2_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e4m3_t>)
        return call(nk_attention_packed_gradients_workspace_mxfp8e4m3_best);
    else if constexpr (std::is_same_v<value_type_, mxfp8e5m2_t>)
        return call(nk_attention_packed_gradients_workspace_mxfp8e5m2_best);
    else static_assert(false, "nk_attention_packed_gradients_workspace has no kernel for this dtype");
}

/**
 *  @brief NeoX split-half RoPE: rotates channel pairs of every head by per-token angles.
 *
 *  Rotates each pair <tt>(i, i + @p depth / 2)</tt> of every head by the <tt>[rows, @p depth / 2]</tt> grids.
 *
 *  @param[in] x Row-major matrix of shape @b [rows,channels]; channels = @p head_count · @p depth
 *  @param[in] cos <tt>[rows, @p depth / 2]</tt> per-token cosine grid, shared across heads
 *  @param[in] sin <tt>[rows, @p depth / 2]</tt> per-token sine grid, shared across heads
 *  @param[out] y Output, same shape and dtype as x; may alias x for in-place rotation
 *  @param[in] head_count Heads per token
 *  @param[in] depth Even channel count per head; channel @c i pairs with <tt>i + depth / 2</tt>
 *  @param[in] stream The CPU by default, or the stream of the GPU to run on.
 *  @return @c unexpected_dimensions_k when the shapes or the tables are too small.
 */
template <a_dtype value_type_, nk_capability_t vendor_ = nk_cap_cpus_k>
status_t attention_rope(matrix_view<value_type_> x, vector_view<f32_t> cos, vector_view<f32_t> sin,
                        matrix_span<value_type_> y, std::size_t head_count, std::size_t depth,
                        stream<vendor_> const &stream = {}) noexcept {
    if (x.rank() != 2 || !is_row_major(y) || x.extent(0) != y.extent(0) || x.extent(1) != y.extent(1))
        return status_t::unexpected_dimensions_k;
    if (x.stride_bytes(1) != sizeof(value_type_) || x.stride_bytes(0) < 0 || !cos.is_contiguous() ||
        !sin.is_contiguous())
        return status_t::unexpected_dimensions_k;
    if (!depth || depth % 2 || !head_count || x.extent(1) % depth || head_count != x.extent(1) / depth ||
        x.extent(0) > cos.size() / (depth / 2) || x.extent(0) > sin.size() / (depth / 2))
        return status_t::unexpected_dimensions_k;
    auto const call = [&x, &cos, &sin, &y, head_count, depth, &stream](auto kernel) {
        return static_cast<status_t>(kernel(&x.data()->raw_, &cos.data()->raw_, &sin.data()->raw_, &y.data()->raw_,
                                            x.extent(0), head_count, depth, static_cast<std::size_t>(x.stride_bytes(0)),
                                            static_cast<std::size_t>(y.stride_bytes(0)), stream.capabilities(),
                                            stream.get()));
    };
    if constexpr (std::is_same_v<value_type_, f32_t>) return call(nk_attention_rope_f32_best);
    else if constexpr (std::is_same_v<value_type_, bf16_t>) return call(nk_attention_rope_bf16_best);
    else if constexpr (std::is_same_v<value_type_, e4m3_t>) return call(nk_attention_rope_e4m3_best);
    else static_assert(false, "nk_attention_rope has no kernel for this dtype");
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_ATTENTION_HPP
